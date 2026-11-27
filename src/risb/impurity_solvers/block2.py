# Copyright (c) 2026 H. L. Nourse
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You may obtain a copy of the License at
#     https:#www.gnu.org/licenses/gpl-3.0.txt
#
# Authors: H. L. Nourse

"""Impurity solvers using DMRG from block2."""

import logging
import math
import shutil
import tempfile
import warnings
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations, product
from pathlib import Path
from typing import Any, override

import numpy as np
from fockit.algebra import OpSum, c, cdag, commutator, nc, normal_order, zero
from numpy.typing import NDArray
from pyblock2.driver.core import DMRGDriver, SymmetryTypes

from risb.diagnostics.block2 import (
    Block2Observer,
    capture_block2,
    diagnostic_stage,
)
from risb.helpers import get_rayleigh_ritz_impurity_charge
from risb.helpers_fockit import Op_to_tensors
from risb.helpers_mpi import Comm, SerialComm, gather_tasks, round_robin
from risb.types import (
    BlockMatrix,
    BlockMatrixLike,
    Checkpoint,
    GfStruct,
    ImpurityChargePredictor,
    ThermalImpuritySolver,
    ZeroTemperatureImpuritySolver,
)

logger = logging.getLogger(__name__)

# Energy by which a sector must be lower than the previous one to replace it
_SECTOR_TOL = 1e-8

# Largest difference between the spin-up and spin-down one-body terms of a
# spin-rotation invariant impurity Hamiltonian
_SU2_TOL = 1e-6

# Largest weight of the found states outside the window of the lowest states
# without a warning. It changes the density matrices by up to twice as much
_EXCLUDED_WEIGHT_TOL = 1e-4

# Largest discarded weight without a warning, as a fraction of n (1 - n) of
# the bath orbital coupled to the physical orbitals with occupation n closest
# to 0 or 1
_DISCARDED_FRACTION = 1e-2

# Bath orbitals coupled to the physical orbitals more weakly than this, relative
# to the most strongly coupled one, are left out of that warning
_WARNING_COUPLING_TOL = 1e-3

# Davidson threshold of the first sweep of DMRG after the symmetry-mixing sweeps
# and of the refinement of each state. block2's own, a tenth of the noise, can
# fail in BLAS in state-averaged DMRG of a small impurity
_FIRST_DAVIDSON_TOL = 1e-15

# Imaginary time and order of the Taylor series of the first step without a
# conserved spin
_SEED_TIME = 0.01
_SEED_ORDER = 6
# Eigenvalue of the inner products of the kept states of ChargePredictor,
# relative to the largest, below which a combination of them is dropped.
# Above the noise of the overlaps of matrix product states
_LINEAR_DEPENDENCE_TOL = 1e-8

# block2's matrix product states and operators, which it gives no types for
type _MPS = Any
type _MPO = Any

# A sector: two times the total spin and two times its projection, None where
# it is not fixed
type _Sector = tuple[int | None, int | None]

# The energies, <c_p^dag c_q> of the spin orbitals and tags of the lowest
# states of a sector, the discarded weight, and the directory with the states
type _Run = tuple[
    list[float],
    list[NDArray[np.float64]],
    list[str],
    float,
    tempfile.TemporaryDirectory[str],
]

# A pure state of a thermal state: its weight, directory, tag, sector (None
# for a purified state) and particle number
type _ThermalState = tuple[float, str, str, _Sector | None, int]

# Density matrix, energy, log of the partition function, directories, and pure
# states of a thermal state
type _ThermalResult = tuple[
    NDArray[np.float64],
    float,
    float,
    list[tempfile.TemporaryDirectory[str]],
    list[_ThermalState],
]


@dataclass(frozen=True, kw_only=True)
class Block2Settings:
    """
    Settings of block2.

    Parameters
    ----------
    cutoff : float, optional
        Smallest eigenvalue of the reduced density matrix of a bond that is
        kept, so that a bond keeps fewer than ``bond_dim`` states where they
        suffice. Default is ``1e-10``.
    discarded_weight_tol : float, optional
        Largest weight DMRG may discard in a solve before the solver warns.
        Default is ``1e-8``.
    mix_schedule : tuple of tuple, optional
        The symmetry-mixing sweeps that start each solve, as ``(strength,
        sweeps, noise)`` of each stage: random hoppings of ``strength`` times
        the largest one-body coupling, for ``sweeps`` sweeps at the full bond
        dimension with ``noise``. ``()`` turns them off.
    reuse_states : bool, optional
        Whether each solve starts from the states of the previous solve
        instead of from random states. :class:`Block2ImpuritySolver` starts
        from the ground state of each sector. ``"lowest"`` and
        ``"lowest-scan"`` of :class:`Block2ThermalImpuritySolver` start from
        the lowest state of each sector, and find at least as many states in
        each sector as the previous solve. Default is False.
    warm_mix_schedule : tuple of tuple, optional
        As ``mix_schedule``, for a solve that starts from a state of the
        previous solve. Default is ``((0.1, 2, 1e-5), (0.01, 2, 1e-5),
        (0.001, 2, 1e-5), (1e-4, 2, 1e-5))``.
    noise_schedule : tuple of float, optional
        Noise of each sweep of DMRG after the symmetry-mixing sweeps, and of
        the refinement of each state of state-averaged DMRG. The last noise
        is kept for the remaining sweeps, and DMRG stops at ``tol`` only from
        the first sweep with it. Without symmetry-mixing sweeps DMRG instead
        grows the bond dimension to ``bond_dim`` with its own noise. Default
        is ``(1e-6, 1e-6, 0.0)``.
    mix_davidson_tol : float, optional
        Convergence threshold (squared residual) of the Davidson eigensolver
        in the first sweep of each stage of the symmetry-mixing sweeps. The
        other sweeps of a stage use a tenth of its noise. Default is
        ``1e-12``.
    tol : float, optional
        Change of the energy between sweeps at which DMRG of one state stops.
        The Davidson eigensolver of each sweep without noise converges to a
        tenth of it. Default is ``1e-7``.
    roots_tol : float, optional
        As ``tol``, for state-averaged DMRG of several states, which converges
        slowly in its highest states. Default is ``1e-8``.
    max_sweeps : int, optional
        Most sweeps of DMRG after the symmetry-mixing sweeps. Default is 40.
    refine_sweeps : int, optional
        Most sweeps of the refinement of each state of state-averaged DMRG.
        Default is 20.
    sub_sweeps : int, optional
        Sweeps of each imaginary time step of ``"purification"``. Default
        is 4.
    response_sweeps : int, optional
        Most sweeps of the linear solver of the charge response of
        :meth:`Block2ImpuritySolver.charge_response`. Default is 20.
    response_tol : float, optional
        Convergence threshold of the linear solver of the charge response,
        on the change of half the charge susceptibility between sweeps.
        Default is ``1e-5``.
    stack_mem : int, optional
        Bytes of working memory of block2. Default is ``1 << 30`` (1 GiB),
        block2's default.
    n_threads : int, optional
        Threads of block2. Default is None, block2's default of all OpenMP
        threads.
    scratch_dir : str, optional
        Directory in which each solve makes a temporary directory for the
        files of block2. Default is None, the default of :mod:`tempfile`.

    """

    cutoff: float = 1e-10
    discarded_weight_tol: float = 1e-8
    mix_schedule: tuple[tuple[float, int, float], ...] = (
        (0.1, 6, 1e-5),
        (0.01, 6, 1e-5),
        (0.001, 6, 1e-5),
        (1e-4, 6, 1e-5),
    )
    reuse_states: bool = False
    warm_mix_schedule: tuple[tuple[float, int, float], ...] = (
        (0.1, 2, 1e-5),
        (0.01, 2, 1e-5),
        (0.001, 2, 1e-5),
        (1e-4, 2, 1e-5),
    )
    noise_schedule: tuple[float, ...] = (1e-6, 1e-6, 0.0)
    mix_davidson_tol: float = 1e-12
    tol: float = 1e-7
    roots_tol: float = 1e-8
    max_sweeps: int = 40
    refine_sweeps: int = 20
    sub_sweeps: int = 4
    response_sweeps: int = 20
    response_tol: float = 1e-5
    stack_mem: int = 1 << 30
    n_threads: int | None = None
    scratch_dir: str | None = None


class _Block2Base:
    # The chain of spatial orbitals, the impurity Hamiltonian as tensors, and
    # the density matrices, shared by the solvers

    #: Conserved quantities besides the particle number.
    symmetries: Collection[str]

    def __init__(
        self,
        gf_struct: GfStruct,
        bond_dim: int,
        settings: Block2Settings,
        spin_blocks: Sequence[tuple[str, str]],
        bath_size: Mapping[str, int] | None,
        comm: Comm | None,
        calculate_variance: bool,
        diagnostics: Block2Observer | None,
    ) -> None:
        #: risb.types.GfStruct : Block matrix structure of the physical orbitals
        #: (c-electrons).
        self.gf_struct = gf_struct

        #: risb.helpers_mpi.Comm : Communicator of the ranks the sectors are
        #: split over.
        self.comm: Comm = SerialComm() if comm is None else comm

        #: Optional observer of solver events and native output.
        self.diagnostics = diagnostics

        #: Block2Settings : Settings of block2.
        self.settings = settings

        #: bool : Whether :meth:`solve` calculates the energy variance of the
        #: states.
        self.calculate_variance = calculate_variance

        #: int : Largest bond dimension of the matrix product states.
        self.bond_dim = bond_dim

        # Warnings already given, each only once per solver
        self._warned: set[str] = set()

        sizes = dict(gf_struct)
        bath_sizes = {bl: (bath_size or {}).get(bl, n) for bl, n in gf_struct}
        if sorted(bl for pair in spin_blocks for bl in pair) != sorted(sizes):
            msg = "spin_blocks must pair every block of gf_struct once."
            raise ValueError(msg)

        # The spatial orbitals on the DMRG chain, as their spin-up and
        # spin-down modes: each physical orbital, then its bath orbitals
        # a = k * n + alpha
        self._sites: list[tuple[tuple[str, int], tuple[str, int]]] = []
        self._physical: list[int] = []
        for up, dn in spin_blocks:
            n, n_bath = sizes[up], bath_sizes[up]
            if (sizes[dn], bath_sizes[dn]) != (n, n_bath):
                msg = f"Blocks {up!r} and {dn!r} have different sizes."
                raise ValueError(msg)
            for alpha in range(n):
                self._physical.append(len(self._sites))
                self._sites.append(((up, alpha), (dn, alpha)))
                for a in range(alpha, n_bath, n):
                    self._sites.append(((_bath(up), a), (_bath(dn), a)))
        # The spin orbitals (site j, spin s) are 2 * j + s
        self._index = {
            mode: 2 * j + s
            for j, modes in enumerate(self._sites)
            for s, mode in enumerate(modes)
        }
        self._bath_sizes = bath_sizes
        self._h0_loc: BlockMatrixLike = {bl: np.zeros((n, n)) for bl, n in gf_struct}

        #: risb.types.BlockMatrix : f-electron density matrix, set by
        #: :meth:`solve`.
        self.rho_f: BlockMatrix = {}

        #: risb.types.BlockMatrix : Bath-electron density matrix
        #: ``<f_a^dag f_b>``, 1 - :attr:`rho_f`, set by :meth:`solve`.
        self.hole_rho_f: BlockMatrix = {}

        #: risb.types.BlockMatrix : c-electron density matrix, set by
        #: :meth:`solve`.
        self.rho_c: BlockMatrix = {}

        #: risb.types.BlockMatrix : Density matrix of hybridization terms
        #: (c- and f-electrons), set by :meth:`solve`.
        self.rho_cf: BlockMatrix = {}

    def set_h_int(self, h_int: OpSum) -> None:
        """
        Set the interaction terms of the physical orbitals in the impurity Hamiltonian.

        Parameters
        ----------
        h_int : fockit.algebra.OpSum
            Interaction Hamiltonian of the physical orbitals.

        Raises
        ------
        ValueError
            If ``h_int`` does not conserve the quantities in
            :attr:`symmetries`, has an imaginary constant term, or is
            complex.

        """
        if self.symmetries:
            S_plus, Sz = zero(), zero()
            for j in self._physical:
                up_mode, dn_mode = self._sites[j]
                S_plus += cdag(*up_mode) * c(*dn_mode)
                Sz += 0.5 * (nc(*up_mode) - nc(*dn_mode))
            Q = S_plus if "s" in self.symmetries else Sz
            terms = normal_order(commutator(h_int, Q)).terms.values()
            if any(abs(complex(coeff)) > 1e-10 for coeff in terms):
                msg = "h_int does not conserve the symmetries."
                raise ValueError(msg)
        #: fockit.algebra.OpSum : Interaction Hamiltonian.
        self.h_int = h_int
        const, h1, V = Op_to_tensors(h_int, self._index)
        if abs(np.imag(const)) > 1e-10:
            msg = "h_int is not Hermitian."
            raise ValueError(msg)
        self._const_int, self._h1_int, self._V = (
            float(np.real(const)),
            _real(h1),
            _real(V),
        )
        self._const, self._h1 = self._const_int, self._h1_int

    def set_h_imp(
        self,
        Lambda_c: BlockMatrixLike,
        D: BlockMatrixLike,
        h0_loc_matrix: BlockMatrixLike | None = None,
        mu: float | None = None,
    ) -> None:
        """
        Set the terms of the impurity Hamiltonian.

        Parameters
        ----------
        Lambda_c : risb.types.BlockMatrixLike
            Bath coupling. Each key in dictionary must follow
            :attr:`gf_struct`.
        D : risb.types.BlockMatrixLike
            Hybridization coupling, indexed as ``D[bl][a, alpha]`` with ``a`` a
            bath orbital and ``alpha`` a physical orbital. Each key in
            dictionary must follow :attr:`gf_struct`.
        h0_loc_matrix : risb.types.BlockMatrixLike, optional
            Single-particle quadratic couplings of the c-electrons. Each key
            in dictionary must follow :attr:`gf_struct`.
        mu : float, optional
            Chemical potential, subtracted as ``mu * n`` on the physical and
            bath orbitals.

        Raises
        ------
        ValueError
            If a term is complex.

        """
        if h0_loc_matrix is not None:
            self._h0_loc = h0_loc_matrix
        h1 = np.array(self._h1_int, dtype=complex)
        const = complex(self._const_int)
        for bl, n in self.gf_struct:
            fl = _bath(bl)
            cs = [self._index[bl, i] for i in range(n)]
            fs = [self._index[fl, a] for a in range(self._bath_sizes[bl])]
            Lambda_c_bl = np.asarray(Lambda_c[bl])
            D_bl = np.asarray(D[bl])
            h1[np.ix_(cs, cs)] += np.asarray(self._h0_loc[bl])
            # sum Lambda_c[a, b] f_a f_b^dag = tr Lambda_c - sum Lambda_c[a, b] f_b^dag f_a
            h1[np.ix_(fs, fs)] -= Lambda_c_bl.T
            const += np.trace(Lambda_c_bl)
            h1[np.ix_(cs, fs)] += D_bl.T
            h1[np.ix_(fs, cs)] += D_bl.conj()
        if mu is not None:
            h1 -= mu * np.eye(len(h1))
        self._const, self._h1 = _real(np.array(const)).item(), _real(h1)

    def get_rho_f(self, bl: str) -> NDArray[np.inexact]:
        return self.rho_f[bl]

    def get_rho_cf(self, bl: str) -> NDArray[np.inexact]:
        return self.rho_cf[bl]

    def get_rho_c(self, bl: str) -> NDArray[np.inexact]:
        return self.rho_c[bl]

    @property
    def _iprint(self) -> int:
        return 0 if self.diagnostics is None else self.diagnostics.iprint

    def _emit(self, event: str, **fields: object) -> None:
        if self.diagnostics is not None:
            self.diagnostics.emit(
                event, rank=self.comm.rank, size=self.comm.size, **fields
            )

    def _warn_once(self, kind: str, msg: str, stacklevel: int) -> None:
        # stacklevel counts from the caller of this method
        if kind not in self._warned:
            self._warned.add(kind)
            warnings.warn(msg, RuntimeWarning, stacklevel=stacklevel + 1)

    def _check_h_imp(self) -> None:
        h1, V = self._h1, self._V
        if (
            np.abs(h1 - h1.T).max() > 1e-10
            or np.abs(V - V.transpose(3, 2, 1, 0)).max(initial=0) > 1e-10
        ):
            msg = "h_imp is not Hermitian."
            raise ValueError(msg)
        if "s" in self.symmetries:
            diff = np.abs(h1[0::2, 0::2] - h1[1::2, 1::2]).max()
            if diff > _SU2_TOL:
                msg = f"The spin-up and spin-down terms of h_imp differ by {diff:.1e}."
                raise ValueError(msg)

    def _set_rho(self, G: NDArray[np.float64]) -> None:
        # The density matrices from <c_p^dag c_q> of the spin orbitals
        for bl, n in self.gf_struct:
            cs = [self._index[bl, i] for i in range(n)]
            fs = [self._index[_bath(bl), a] for a in range(self._bath_sizes[bl])]
            self.hole_rho_f[bl] = G[np.ix_(fs, fs)]
            self.rho_f[bl] = np.eye(len(fs)) - self.hole_rho_f[bl]
            self.rho_cf[bl] = G[np.ix_(cs, fs)]
            self.rho_c[bl] = G[np.ix_(cs, cs)]

    def _new_driver(self, scratch: str, symm_type: SymmetryTypes) -> DMRGDriver:
        return DMRGDriver(
            stack_mem=self.settings.stack_mem,
            scratch=scratch,
            n_threads=self.settings.n_threads,
            symm_type=symm_type,
        )

    def _driver(
        self, scratch: str, sector: _Sector, n_elec: int
    ) -> tuple[DMRGDriver, SymmetryTypes]:
        # A driver of the sector with n_elec electrons, and its symmetry type
        twos, twosz = sector
        L = len(self._sites)
        if twos is not None:
            symm_type, n_sites, spin = SymmetryTypes.SU2, L, twos
        elif twosz is not None:
            symm_type, n_sites, spin = SymmetryTypes.SZ, L, twosz
        else:
            symm_type, n_sites, spin = SymmetryTypes.SGF, 2 * L, 0
        driver = self._new_driver(scratch, symm_type)
        driver.initialize_system(n_sites=n_sites, n_elec=n_elec, spin=spin)
        return driver, symm_type

    @diagnostic_stage
    @capture_block2
    def _run(
        self, sector: _Sector, n_elec: int, nroots: int, start: str | None = None
    ) -> _Run:
        # The lowest nroots states in sector with n_elec electrons, starting
        # from the state "KET" in the directory start if given. Each step
        # below creates its own driver, which is freed when the step returns:
        # creating a driver replaces block2's working memory, which has to
        # outlive the states and operators in it
        self._emit("sector.started", sector=sector, particles=n_elec, roots=nroots)
        scratch = tempfile.TemporaryDirectory(dir=self.settings.scratch_dir)
        energies, tags, discarded_weight = self._solve_states(
            scratch.name, sector, n_elec, nroots, start
        )
        twos, twosz = sector
        if twos is None or twosz is None:
            Gs = self._density_matrices(scratch.name, sector, n_elec, tags)
        else:
            # Of the states of the spin projection
            sz_tags = self._to_sz_states(scratch.name, sector, n_elec, tags, twosz)
            Gs = self._density_matrices(scratch.name, (None, twosz), n_elec, sz_tags)
            for tag in sz_tags:
                _remove_mps(scratch.name, tag)
        self._emit(
            "sector.finished",
            sector=sector,
            particles=n_elec,
            energies=energies,
            discarded_weight=discarded_weight,
        )
        return energies, Gs, tags, discarded_weight, scratch

    def _solve_states(
        self,
        scratch: str,
        sector: _Sector,
        n_elec: int,
        nroots: int,
        start: str | None = None,
    ) -> tuple[list[float], list[str], float]:
        # The energies and tags of the lowest nroots states in sector with
        # n_elec electrons, saved in scratch, by state-averaged DMRG (block
        # Davidson) and a refinement of each for more than one, and the
        # largest weight discarded in the last sweeps
        driver, symm_type = self._driver(scratch, sector, n_elec)
        tol = self.settings.tol if nroots == 1 else self.settings.roots_tol
        ket, mpo = self._optimize(driver, symm_type, nroots, self.bond_dim, tol, start)
        bond_dims, discarded_weights, sweep_energies = driver.get_dmrg_results()
        discarded_weight = float(discarded_weights[-1])
        self._emit(
            "dmrg.summary",
            sweeps=len(bond_dims),
            bond_dim=bond_dims[-1],
            discarded_weight=discarded_weight,
            sweep_energies=sweep_energies[-1],
        )
        kets = [ket]
        if nroots > 1:
            kets, discarded_weight = self._refine(
                driver,
                mpo,
                [driver.split_mps(ket, i, f"KET{i}") for i in range(nroots)],
                scratch,
            )
        # The energies of the stored states, of which the density matrices
        # are. block2's are of the two-site states before their truncation
        energies = [
            float(driver.expectation(k, mpo, k, iprint=self._iprint)) for k in kets
        ]
        return energies, [k.info.tag for k in kets], discarded_weight

    @diagnostic_stage
    def _density_matrices(
        self, scratch: str, sector: _Sector, n_elec: int, tags: Sequence[str]
    ) -> list[NDArray[np.float64]]:
        # <c_p^dag c_q> of the spin orbitals in the states tags of sector with
        # n_elec electrons
        driver, symm_type = self._driver(scratch, sector, n_elec)
        return [self._density_matrix(driver, symm_type, tag) for tag in tags]

    def _to_sz_states(
        self,
        scratch: str,
        sector: _Sector,
        n_elec: int,
        tags: Sequence[str],
        twosz: int,
    ) -> list[str]:
        # Save the states of spin projection twosz / 2 of the spin multiplets
        # tags in sector with n_elec electrons, and return their tags
        driver, _ = self._driver(scratch, sector, n_elec)
        return [self._to_sz(driver, tag, twosz, f"Z{tag}") for tag in tags]

    @diagnostic_stage
    def _refine(
        self, driver: DMRGDriver, mpo: _MPO, kets: Sequence[_MPS], scratch: str
    ) -> tuple[list[_MPS], float]:
        # Each state of block Davidson, refined by DMRG of that state alone
        # from it, orthogonal to the refined lower ones, and the largest weight
        # discarded in the last sweeps. The states of block Davidson share one
        # basis and are much less accurate than a single state at the same bond
        # dimension. The penalty of the lower states exceeds every energy
        # difference between the states
        energies = [
            float(driver.expectation(k, mpo, k, iprint=self._iprint)) for k in kets
        ]
        weight = 1 + 2 * (max(energies) - min(energies))
        refined: list[_MPS] = []
        discarded_weight = 0.0
        for ket in kets:
            self._emit("refinement.started", tag=ket.info.tag)
            driver.dmrg(
                mpo,
                ket,
                n_sweeps=self.settings.refine_sweeps,
                bond_dims=[self.bond_dim],
                noises=list(self.settings.noise_schedule),
                thrds=[_FIRST_DAVIDSON_TOL],
                tol=self.settings.tol,
                cutoff=self.settings.cutoff,
                iprint=self._iprint,
                proj_mpss=refined,
                proj_weights=[weight] * len(refined),
            )
            ket.save_data()
            ket.info.save_data(f"{scratch}/{ket.info.tag}-mps_info.bin")
            refined.append(ket)
            discarded_weight = max(
                discarded_weight, float(driver.get_dmrg_results()[1][-1])
            )
        return refined, discarded_weight

    @diagnostic_stage
    def _optimize(
        self,
        driver: DMRGDriver,
        symm_type: SymmetryTypes,
        nroots: int,
        M: int,
        tol: float,
        start: str | None = None,
    ) -> tuple[_MPS, _MPO]:
        # The lowest nroots states of the sector of driver at bond dimension
        # M, converged to tol, starting from the state "KET" in the directory
        # start if given, and the MPO of the impurity Hamiltonian
        m1, m2 = max(M // 4, min(M, 25)), max(M // 2, min(M, 50))
        settings = self.settings
        if start is None:
            mix_schedule = settings.mix_schedule
            ket = driver.get_random_mps(
                tag="KET", bond_dim=M if mix_schedule else m1, nroots=nroots
            )
        else:
            mix_schedule = settings.warm_mix_schedule
            _copy_mps(start, driver.scratch, "KET")
            ket = driver.load_mps("KET")
        if mix_schedule:
            mixing = self._mixing(symm_type)
            for strength, sweeps, noise in mix_schedule:
                self._emit(
                    "mixing.started", strength=strength, sweeps=sweeps, noise=noise
                )
                mpo = self._mpo(
                    driver,
                    symm_type,
                    self._const,
                    self._h1 + strength * mixing,
                    self._V,
                )
                driver.dmrg(
                    mpo,
                    ket,
                    n_sweeps=sweeps,
                    bond_dims=[M],
                    noises=[noise],
                    thrds=[settings.mix_davidson_tol],
                    tol=0.0,
                    cutoff=settings.cutoff,
                    iprint=self._iprint,
                )
        if mix_schedule or start is not None:
            schedule: dict[str, Any] = {
                "bond_dims": [M],
                "noises": list(settings.noise_schedule),
            }
        else:
            schedule = {
                "bond_dims": [m1] * 2 + [m2] * 2 + [M],
                "noises": [1e-4] * 2 + [1e-5] * 2 + [1e-6] * 2 + [0.0],
            }
        mpo = self._mpo(driver, symm_type, self._const, self._h1, self._V)
        self._emit(
            "optimization.started",
            roots=nroots,
            bond_dim=M,
            tol=tol,
            max_sweeps=settings.max_sweeps,
        )
        driver.dmrg(
            mpo,
            ket,
            n_sweeps=settings.max_sweeps,
            thrds=[_FIRST_DAVIDSON_TOL],
            tol=tol,
            cutoff=settings.cutoff,
            iprint=self._iprint,
            **schedule,
        )
        return ket, mpo

    def _to_sz(self, driver: DMRGDriver, tag: str, twosz: int, sz_tag: str) -> str:
        # Save the state of spin projection twosz / 2 of the spin multiplet tag
        # as sz_tag, with driver of a conserved total spin
        ket = driver.load_mps(tag)
        driver.align_mps_center(ket, ref=0)
        zket = driver.mps_change_to_sz(ket, sz_tag, sz=twosz)
        zket.save_data()
        zket.info.save_data(f"{driver.scratch}/{sz_tag}-mps_info.bin")
        return sz_tag

    def _density_matrix(
        self, driver: DMRGDriver, symm_type: SymmetryTypes, tag: str
    ) -> NDArray[np.float64]:
        # <c_p^dag c_q> of the spin orbitals in the state tag, averaged over
        # the spin multiplet with a conserved total spin
        L = len(self._sites)
        ket = driver.load_mps(tag)
        norm = float(
            driver.expectation(ket, driver.get_identity_mpo(), ket, iprint=self._iprint)
        )
        G = np.zeros((2 * L, 2 * L))
        if symm_type == SymmetryTypes.SGF:
            G[:] = driver.get_1pdm(ket, iprint=self._iprint)
        elif symm_type == SymmetryTypes.SZ:
            G[0::2, 0::2], G[1::2, 1::2] = driver.get_1pdm(ket, iprint=self._iprint)
        else:
            # Spin summed: the average over the multiplet has half in each spin
            G[0::2, 0::2] = G[1::2, 1::2] = (
                np.asarray(driver.get_1pdm(ket, iprint=self._iprint)) / 2
            )
        return G / norm

    @diagnostic_stage
    @capture_block2
    def _variance(
        self, scratch: str, sector: _Sector, n_elec: int, tag: str
    ) -> tuple[float, str]:
        # <H^2> - <H>^2 in the state tag of sector with n_elec electrons, and
        # the tag of the state (H - <H>) psi, to remove. The variance is the
        # squared norm of that state, fitted at the bond dimension of psi,
        # which underestimates it slightly (by less than ten percent in the
        # tests of a d shell)
        driver, symm_type = self._driver(scratch, sector, n_elec)
        ket = driver.load_mps(tag)
        identity = driver.get_identity_mpo()
        norm = float(driver.expectation(ket, identity, ket, iprint=self._iprint))
        mpo = self._mpo(driver, symm_type, self._const, self._h1, self._V)
        energy = float(driver.expectation(ket, mpo, ket, iprint=self._iprint)) / norm
        mpo = self._mpo(driver, symm_type, self._const - energy, self._h1, self._V)
        bond_dim = ket.info.bond_dim
        h_ket = driver.get_random_mps(
            tag=f"H{tag}", bond_dim=bond_dim, center=ket.center, dot=ket.dot
        )
        driver.multiply(
            h_ket,
            mpo,
            ket,
            n_sweeps=20,
            tol=1e-12,
            bra_bond_dims=[bond_dim],
            iprint=self._iprint,
        )
        variance = (
            float(driver.expectation(h_ket, identity, h_ket, iprint=self._iprint))
            / norm
        )
        return variance, h_ket.info.tag

    def _expectation_value(
        self,
        scratch: str,
        sector: _Sector,
        n_elec: int,
        tag: str,
        const: float,
        h1: NDArray[np.float64],
        V: NDArray[np.float64],
    ) -> float:
        # <const + sum h1 c^dag c + sum V c^dag c^dag c c> in the state tag of
        # sector with n_elec electrons, without a conserved total spin
        driver, symm_type = self._driver(scratch, sector, n_elec)
        ket = driver.load_mps(tag)
        mpo = self._mpo(driver, symm_type, const, h1, V)
        norm = float(
            driver.expectation(ket, driver.get_identity_mpo(), ket, iprint=self._iprint)
        )
        return float(driver.expectation(ket, mpo, ket, iprint=self._iprint)) / norm

    @capture_block2
    def _state_expectation(
        self,
        scratch: str,
        tag: str,
        sector: _Sector,
        n_elec: int,
        const: float,
        h1: NDArray[np.float64],
        V: NDArray[np.float64],
    ) -> float:
        # <const + sum h1 c^dag c + sum V c^dag c^dag c c> in the state tag of
        # sector with n_elec electrons, averaged over the spin multiplet with a
        # conserved total spin and no spin projection
        twos, twosz = sector
        if twos is None:
            return self._expectation_value(scratch, sector, n_elec, tag, const, h1, V)
        twoszs = [twosz] if twosz is not None else list(range(-twos, twos + 1, 2))
        total = 0.0
        for m in twoszs:
            (sz_tag,) = self._to_sz_states(scratch, sector, n_elec, [tag], m)
            total += self._expectation_value(
                scratch, (None, m), n_elec, sz_tag, const, h1, V
            )
            _remove_mps(scratch, sz_tag)
        return total / len(twoszs)

    def _mixing(self, symm_type: SymmetryTypes) -> NDArray[np.float64]:
        # Random hoppings between every pair of physical orbitals, which can
        # be far apart on the chain, and between neighbours on the chain, as a
        # one-body matrix of the spin orbitals. Spin flips without a conserved
        # spin, the same in both spins with a conserved total spin
        off = self._h1.copy()
        np.fill_diagonal(off, 0)
        scale = np.abs(off).max()
        L = len(self._sites)
        pairs = set(combinations(self._physical, 2)) | {
            (j, j + 1) for j in range(L - 1)
        }
        rng = np.random.default_rng(0)
        mixing = np.zeros((2 * L, 2 * L))
        for i, j in sorted(pairs):
            r = rng.uniform(-1, 1, size=(2, 2))
            if symm_type == SymmetryTypes.SU2:
                r[1, 1] = r[0, 0]
            if symm_type != SymmetryTypes.SGF:
                r[0, 1] = r[1, 0] = 0
            mixing[2 * i : 2 * i + 2, 2 * j : 2 * j + 2] = scale * r
        if symm_type == SymmetryTypes.SGF:
            for j in range(L):
                mixing[2 * j, 2 * j + 1] = scale * rng.uniform(-1, 1)
        return mixing + mixing.T

    @diagnostic_stage
    def _mpo(
        self,
        driver: DMRGDriver,
        symm_type: SymmetryTypes,
        const: float,
        h1: NDArray[np.float64],
        V: NDArray[np.float64],
        ancilla: bool = False,
    ) -> _MPO:
        # The MPO of const + sum h1 c^dag c + sum V c^dag c^dag c c, with an
        # identity on an ancilla next to each site if ancilla. (ij|kl) is the
        # coefficient of c_i^dag c_k^dag c_l c_j / 2, summed over every i, j,
        # k, l (and spins with a conserved spin). With a conserved spin
        # projection the terms that change it are dropped, which have no
        # expectation value in its sectors
        if symm_type == SymmetryTypes.SGF:
            return driver.get_qc_mpo(
                h1e=h1,
                g2e=2 * V.transpose(0, 3, 1, 2),
                ecore=const,
                ancilla=ancilla,
                iprint=self._iprint,
            )
        up, dn = slice(0, None, 2), slice(1, None, 2)
        g_ud = 4 * V[up, dn, dn, up].transpose(0, 3, 1, 2)
        if symm_type == SymmetryTypes.SU2:
            h1e = (h1[up, up] + h1[dn, dn]) / 2
            return driver.get_qc_mpo(
                h1e=h1e, g2e=g_ud, ecore=const, ancilla=ancilla, iprint=self._iprint
            )
        g_uu = 2 * V[up, up, up, up].transpose(0, 3, 1, 2)
        g_dd = 2 * V[dn, dn, dn, dn].transpose(0, 3, 1, 2)
        return driver.get_qc_mpo(
            h1e=(h1[up, up], h1[dn, dn]),
            g2e=(g_uu, g_ud, g_dd),
            ecore=const,
            ancilla=ancilla,
            iprint=self._iprint,
        )


class Block2ImpuritySolver(_Block2Base, ZeroTemperatureImpuritySolver):
    """
    Impurity solver using the density matrix renormalization group (DMRG) from block2.

    It finds the ground state of the impurity problem at half filling as a
    matrix product state, for a collinear (spin-diagonal) impurity problem
    with real terms. It needs the optional dependency
    `block2 <https://block2.readthedocs.io>`__.

    Each physical orbital is on the DMRG chain next to its bath orbitals. Each
    solve starts with the sweeps of Appendix A1 of F. A. Wolf, A. Go, I. P.
    McCulloch, A. J. Millis, and U. Schollwoeck, Phys. Rev. X 5, 041032 (2015)
    (`arXiv:1507.08650 <https://arxiv.org/abs/1507.08650>`__), with extra
    random hoppings that fall in the stages of ``settings.mix_schedule``, at the full
    bond dimension. DMRG otherwise does not leave the sectors of quantities
    that the Hamiltonian conserves and the solver does not, e.g. the total
    spin and the parity of each orbital with its bath orbitals in a Kanamori
    impurity, and can end in an excited state. The hoppings keep the
    symmetries in ``symmetries``. At a smaller bond dimension the order of
    nearly degenerate states can differ from that at the full one, and the
    state can end in the sector of a higher one. With
    ``settings.reuse_states``, a solve instead starts from the ground
    state of the previous solve, with the stages of
    ``settings.warm_mix_schedule``.

    Parameters
    ----------
    h_int : fockit.algebra.OpSum
        Interaction Hamiltonian of the physical orbitals. Its modes are
        ``(block, index)``, e.g. ``nc("up", 0) * nc("dn", 0)``.
    gf_struct : risb.types.GfStruct
        Structure of the matrices. It must be a
        list of pairs, each containing the name of the
        matrix block as a string and the size of that block.
        For example: ``[ ('up', 3), ('dn', 3) ]``.
    bond_dim : int, optional
        Largest bond dimension of the matrix product state.
    settings : Block2Settings, optional
        Settings of block2, by default ``Block2Settings()``.
    symmetries : mapping, optional
        Conserved quantities besides the particle number, ``"sz"`` (total
        spin projection) and ``"s"`` (total spin), and the sector of each. A
        number, e.g. ``{"sz": 0}``, is the sector of the ground state. With
        ``None``, e.g. ``{"s": None}``, every sector is solved and the lowest
        is kept. With ``"s"``, ``"sz"`` picks the state of the spin multiplet,
        and without it the density matrices average over the multiplet. The
        default ``{}`` conserves only the particle number. A spin-rotation
        invariant impurity problem has its ground state in ``{"sz": 0}`` (or
        ``1/2``), and is fastest with ``{"s": 0}`` when its ground state is a
        singlet.
    spin_blocks : sequence of tuple, optional
        The names of the spin-up and spin-down block of each pair of blocks
        in ``gf_struct`` with the same orbitals. Default is
        ``[("up", "dn")]``.
    calculate_variance : bool, optional
        Whether :meth:`solve` calculates the energy variance ``<H^2> -
        <H>^2`` of the ground state, which is zero for an eigenstate. It
        costs about half a solve without the symmetry-mixing sweeps. Default
        is False.
    full_empty_tol : float, optional
        A block with a bath orbital whose ``n (1 - n)``, with ``n`` an
        eigenvalue of :attr:`rho_f`, is below this gets its energy matrices
        from the states ``f^dag psi`` and ``f psi``, fitted at the bond
        dimension of the ground state. The other blocks get them from the
        density matrices, which costs nothing but loses digits for an
        orbital close to full or empty. Default is ``1e-4``.
    bath_size : mapping, optional
        Number of bath orbitals of each block, ``B`` times its size for ghost
        RISB with ``B`` quasiparticle orbitals per orbital, e.g.,
        ``{"up": 3, "dn": 3}`` for ``B = 3`` and one orbital per spin. Blocks
        that are not given have as many bath orbitals as physical orbitals
        (``B = 1``).
    comm : risb.helpers_mpi.Comm, optional
        MPI communicator, e.g. ``mpi4py.MPI.COMM_WORLD``, whose ranks solve
        the sectors in ``symmetries`` in parallel. Every rank must call
        :meth:`solve` and :meth:`overlap`. Default is a single process.
    diagnostics : risb.diagnostics.Block2Observer, optional
        Observer of solver events and native output. None disables the
        additional diagnostics. Use
        :class:`~risb.diagnostics.Block2Diagnostics` for files or streams.

    Raises
    ------
    ValueError
        If ``spin_blocks`` does not pair every block of ``gf_struct`` with one
        of the same size, if ``symmetries`` has an unknown key or a sector
        with the wrong half-integer, or if ``h_int`` does not conserve them.

    """

    def __init__(
        self,
        h_int: OpSum,
        gf_struct: GfStruct,
        bond_dim: int = 500,
        symmetries: Mapping[str, float | None] | None = None,
        spin_blocks: Sequence[tuple[str, str]] = (("up", "dn"),),
        *,
        settings: Block2Settings | None = None,
        calculate_variance: bool = False,
        full_empty_tol: float = 1e-4,
        bath_size: Mapping[str, int] | None = None,
        comm: Comm | None = None,
        diagnostics: Block2Observer | None = None,
    ) -> None:
        super().__init__(
            gf_struct,
            bond_dim,
            Block2Settings() if settings is None else settings,
            spin_blocks,
            bath_size,
            comm,
            calculate_variance,
            diagnostics,
        )

        #: dict : Conserved quantities and their sectors.
        self.symmetries = dict(symmetries or {})

        #: float : Value of ``n (1 - n)`` of a bath orbital below which its
        #: block gets the energy matrices from fitted states.
        self.full_empty_tol = full_empty_tol

        L = len(self._sites)
        unknown = set(self.symmetries) - {"s", "sz"}
        if unknown:
            msg = f"Unknown symmetries {sorted(unknown)}."
            raise ValueError(msg)
        twice = {
            key: None if v is None else round(2 * v)
            for key, v in self.symmetries.items()
        }
        if any(v is not None and (v - L) % 2 for v in twice.values()):
            msg = f"The sectors of {L} electrons have {'half-' if L % 2 else ''}integer spin."
            raise ValueError(msg)
        twos, twosz = twice.get("s"), twice.get("sz")
        if "s" in twice:
            S_values = [twos] if twos is not None else list(range(L % 2, L + 1, 2))
            Sz_values = [twosz]
            self._sectors: list[_Sector] = [
                (s, sz)
                for s, sz in product(S_values, Sz_values)
                if sz is None or abs(sz) <= s
            ]
        elif "sz" in twice:
            Sz_values = [twosz] if twosz is not None else list(range(-L, L + 1, 2))
            self._sectors = [(None, sz) for sz in Sz_values]
        else:
            self._sectors = [(None, None)]
        if not self._sectors:
            msg = "No sector has the spin projection in symmetries."
            raise ValueError(msg)

        self._previous: _Sector | None = None
        # The directory with the matrix product state of the ground state, and
        # its sector
        self._state: tuple[tempfile.TemporaryDirectory[str], _Sector] | None = None
        self._charge_response: str | None = None
        # With settings.reuse_states, a copy of the ground state of each
        # sector this rank solved last. Each solve makes a new dict, so a
        # checkpoint keeps the old states
        self._kept: dict[_Sector, tempfile.TemporaryDirectory[str]] = {}
        self.set_h_int(h_int)

        #: float : Lowest energy of the impurity problem, set by :meth:`solve`.
        self.gs_energy: float

        #: float : Largest weight discarded in the last sweep, set by
        #: :meth:`solve`.
        self.discarded_weight: float

        #: float or None : Energy variance ``<H^2> - <H>^2`` of the ground
        #: state, set by :meth:`solve` with :attr:`calculate_variance`.
        self.variance: float | None = None

        #: dict : Sector of the ground state, with ``"s"`` and ``"sz"`` where
        #: they are conserved, set by :meth:`solve`.
        self.sector: dict[str, float] = {}

        #: float : Entropy of the ground state, zero.
        self.entropy = 0.0

        #: risb.types.BlockMatrix : ``<f_a (E - H) f_b^dag>`` of each block in
        #: the ground state, set by :meth:`solve`.
        self.particle_energy_f: BlockMatrix = {}

        #: risb.types.BlockMatrix : ``<f_b^dag (H - E) f_a>`` of each block in
        #: the ground state, set by :meth:`solve`.
        self.hole_energy_f: BlockMatrix = {}

    @override
    def get_hole_rho_f(self, bl: str) -> NDArray[np.inexact]:
        return self.hole_rho_f[bl]

    @override
    def get_particle_energy_f(self, bl: str) -> NDArray[np.inexact]:
        return self.particle_energy_f[bl]

    @override
    def get_hole_energy_f(self, bl: str) -> NDArray[np.inexact]:
        return self.hole_energy_f[bl]

    @override
    def checkpoint(self) -> Checkpoint:
        """Save the sector of the ground state, and the states the next solve starts from."""
        previous, kept = self._previous, self._kept

        def restore() -> None:
            self._previous, self._kept = previous, kept

        return Checkpoint(restore)

    def charge_response(self) -> str:
        r"""
        Return the tag of the charge response of the ground state of the last solve.

        It is the matrix product state :math:`(H - E_0)^{-1} Q N_c |0\rangle`,
        with :math:`Q = 1 - |0\rangle\langle 0|`, the first-order change of
        the ground state :math:`|0\rangle` when :math:`-\delta\mu N_c` is added
        to the impurity Hamiltonian :math:`H`. It is found once after each
        :meth:`solve`, by block2's linear solver at the bond dimension of the
        solver, with ``response_sweeps`` and ``response_tol`` of
        :attr:`settings`, and kept with the ground state.

        Returns
        -------
        str
            Tag of the state in the directory of the ground state.

        Raises
        ------
        ValueError
            If the impurity problem is not solved, or on a rank without the
            ground state.

        """
        if self._state is None:
            msg = "The charge response needs a solved impurity problem."
            raise ValueError(msg)
        if self._charge_response is None:
            scratch, sector = self._state
            L = len(self._sites)
            driver, symm_type = self._driver(scratch.name, sector, L)
            ket = driver.load_mps("KET")
            ground = driver.copy_mps(ket, tag="GROUND")
            shifted = self._mpo(
                driver, symm_type, self._const - self.gs_energy, self._h1, self._V
            )
            response = driver.copy_mps(ket, tag="RESPONSE")
            bond_dims = [self.bond_dim]
            sweeps, tol = self.settings.response_sweeps, self.settings.response_tol
            driver.multiply(
                response,
                _n_c_mpo(self, driver, symm_type),
                ket,
                left_mpo=shifted,
                proj_mpss=[ground],
                proj_weights=[1.0],
                bond_dims=bond_dims,
                bra_bond_dims=bond_dims,
                n_sweeps=sweeps,
                tol=tol,
                thrds=[tol] * sweeps,
                iprint=self._iprint,
            )
            _remove_mps(scratch.name, "GROUND")
            self._charge_response = "RESPONSE"
        return self._charge_response

    @override
    @diagnostic_stage
    def solve(self) -> None:
        """
        Solve for the ground state in the half-filled particle sector of the impurity problem.

        Sets the density matrices :attr:`rho_f`, :attr:`rho_cf`, and
        :attr:`rho_c` of every block.

        Warns
        -----
        RuntimeWarning
            The first time DMRG discards a weight above
            ``settings.discarded_weight_tol``, and the first time it discards
            more than 1 % of ``n (1 - n)`` of a bath orbital coupled to the
            physical orbitals, with ``n`` the occupation of that orbital.

        Raises
        ------
        ValueError
            If the impurity Hamiltonian is not Hermitian, or if ``symmetries``
            has ``"s"`` and its spin-up and spin-down terms differ.

        """
        self._check_h_imp()
        L = len(self._sites)
        self._emit(
            "configuration",
            sites=L,
            bond_dim=self.bond_dim,
            settings=self.settings,
            symmetries=self.symmetries,
            sectors=len(self._sectors),
            calculate_variance=self.calculate_variance,
        )
        runs = {}
        for i in round_robin(self.comm, len(self._sectors)):
            start = self._kept.get(self._sectors[i])
            runs[i] = self._run(
                self._sectors[i], L, 1, None if start is None else start.name
            )
        if self.settings.reuse_states:
            self._kept = {}
            for i, run in runs.items():
                kept = tempfile.TemporaryDirectory(dir=self.settings.scratch_dir)
                _copy_mps(run[4].name, kept.name, "KET")
                self._kept[self._sectors[i]] = kept
        gathered = gather_tasks(self.comm, {i: run[0][0] for i, run in runs.items()})
        energies = {self._sectors[i]: e for i, e in gathered.items()}
        lowest = min(energies, key=energies.__getitem__)
        candidate = lowest
        if (
            self._previous in energies
            and energies[self._previous] < energies[lowest] + _SECTOR_TOL
        ):
            lowest = self._previous
        self._previous = lowest
        if self.comm.rank == 0:
            self._emit(
                "sector.selected",
                sector=lowest,
                energy=energies[lowest],
                retained_previous=lowest != candidate,
                tolerance=_SECTOR_TOL,
            )
        if len(energies) > 1:
            logger.info(
                "Lowest energies by sector: %s",
                ", ".join(
                    f"{s}: {e:.10f}"
                    for s, e in sorted(energies.items(), key=lambda x: x[1])
                ),
            )
        if self._state is not None:
            self._state[0].cleanup()
        self._state = None
        self._charge_response = None
        # The rank of the lowest sector has its state
        G, discarded_weight, variance = np.zeros((2 * L, 2 * L)), 0.0, 0.0
        for i, run in runs.items():
            if self._sectors[i] == lowest:
                _, (G,), (tag,), discarded_weight, scratch = run
                self._state = (scratch, lowest)
                if self.calculate_variance:
                    variance, h_tag = self._variance(scratch.name, lowest, L, tag)
                    _remove_mps(scratch.name, h_tag)
            else:
                run[4].cleanup()
        self.gs_energy = energies[lowest]
        self.discarded_weight = self.comm.allreduce(discarded_weight)
        if self.calculate_variance:
            self.variance = self.comm.allreduce(variance)
        G = self.comm.allreduce(G)
        # The energy matrices from the density matrices, except in blocks with
        # a bath orbital close to full or empty, where those lose digits
        particle, hole = _energy_matrices_from_densities(self._h1, G)
        nearly_full_or_empty = [
            bl for bl, _ in self.gf_struct if self._nearly_full_or_empty(G, bl)
        ]
        if nearly_full_or_empty:
            fitted = np.zeros((2, 2 * L, 2 * L))
            if self._state is not None:
                fitted[:] = self._energy_matrices(*self._state, nearly_full_or_empty)
            fitted = self.comm.allreduce(fitted)
            for bl in nearly_full_or_empty:
                fs = [self._index[_bath(bl), a] for a in range(self._bath_sizes[bl])]
                particle[np.ix_(fs, fs)] = fitted[0][np.ix_(fs, fs)]
                hole[np.ix_(fs, fs)] = fitted[1][np.ix_(fs, fs)]
        twos, twosz = lowest
        self.sector = {}
        if twos is not None:
            self.sector["s"] = twos / 2
        if twosz is not None:
            self.sector["sz"] = twosz / 2
        self._set_rho(G)
        for bl, _ in self.gf_struct:
            fs = [self._index[_bath(bl), a] for a in range(self._bath_sizes[bl])]
            self.particle_energy_f[bl] = particle[np.ix_(fs, fs)]
            self.hole_energy_f[bl] = hole[np.ix_(fs, fs)]
        if self.comm.rank == 0:
            self._emit(
                "ground_state.summary",
                energy=self.gs_energy,
                discarded_weight=self.discarded_weight,
                variance=self.variance,
            )
            tol = self.settings.discarded_weight_tol
            if self.discarded_weight > tol:
                msg = (
                    f"DMRG discarded a weight of {self.discarded_weight:.0e}, "
                    f"above discarded_weight_tol = {tol:.0e}."
                )
                self._warn_once("discarded_weight", msg, stacklevel=3)
            smallest = self._smallest_coupled_weight(G)
            if (
                smallest is not None
                and self.discarded_weight > _DISCARDED_FRACTION * smallest[0]
            ):
                msg = (
                    f"DMRG discarded a weight of {self.discarded_weight:.0e}, "
                    f"more than {100 * _DISCARDED_FRACTION:g} % of n(1 - n) = "
                    f"{smallest[0]:.0e} of a coupled bath orbital of block "
                    f"{smallest[1]!r}."
                )
                self._warn_once("full_empty", msg, stacklevel=3)

    def _nearly_full_or_empty(self, G: NDArray[np.float64], bl: str) -> bool:
        # Whether a bath orbital of block bl has n (1 - n) below
        # full_empty_tol, from <f^dag f> of G
        fs = [self._index[_bath(bl), a] for a in range(self._bath_sizes[bl])]
        s = np.linalg.eigvalsh(G[np.ix_(fs, fs)])
        return bool(np.min(s * (1 - s)) < self.full_empty_tol)

    def _smallest_coupled_weight(
        self, G: NDArray[np.float64]
    ) -> tuple[float, str] | None:
        # The smallest n (1 - n) of the bath orbitals coupled to the physical
        # orbitals, and its block. The bath orbitals are the eigenvectors of
        # <f^dag f>, with occupations n, and the coupling of each is its row
        # of D
        smallest = None
        for bl, n in self.gf_struct:
            fs = [self._index[_bath(bl), a] for a in range(self._bath_sizes[bl])]
            cs = [self._index[bl, i] for i in range(n)]
            s, V = np.linalg.eigh(G[np.ix_(fs, fs)])
            coupling = np.linalg.norm(V.T @ self._h1[np.ix_(fs, cs)], axis=1)
            coupled = coupling > _WARNING_COUPLING_TOL * np.max(coupling, initial=0)
            for weight in (s * (1 - s))[coupled]:
                if smallest is None or weight < smallest[0]:
                    smallest = (float(weight), bl)
        return smallest

    @diagnostic_stage
    def _energy_matrices(
        self,
        scratch: tempfile.TemporaryDirectory[str],
        sector: _Sector,
        blocks: Sequence[str],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # <f_p (E - H) f_q^dag> and <f_q^dag (H - E) f_p> of the bath spin
        # orbitals p, q of each of blocks in the ground state, from fitted
        # states, averaged over the spin multiplet with a conserved total spin
        # and no spin projection
        twos, twosz = sector
        L = len(self._sites)
        if twos is None:
            return self._fixed_spin_energy_matrices(scratch.name, sector, "KET", blocks)
        twoszs = [twosz] if twosz is not None else list(range(-twos, twos + 1, 2))
        particle, hole = np.zeros((2 * L, 2 * L)), np.zeros((2 * L, 2 * L))
        for m in twoszs:
            (sz_tag,) = self._to_sz_states(scratch.name, sector, L, ["KET"], m)
            p, h = self._fixed_spin_energy_matrices(
                scratch.name, (None, m), sz_tag, blocks
            )
            particle += p / len(twoszs)
            hole += h / len(twoszs)
            _remove_mps(scratch.name, sz_tag)
        return particle, hole

    @capture_block2
    def _fixed_spin_energy_matrices(
        self, scratch: str, sector: _Sector, tag: str, blocks: Sequence[str]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        # The matrices of _energy_matrices in the state tag of a sector without
        # a conserved total spin. The states f^dag psi and f psi are fitted at
        # the bond dimension of psi, which one creator or annihilator does not
        # raise, so two sweeps suffice. H - E is taken between them, so that a
        # small weight is not found as a difference of large numbers
        L = len(self._sites)
        driver, symm_type = self._driver(scratch, sector, L)
        ket = driver.load_mps(tag)
        identity = driver.get_identity_mpo()
        norm = float(driver.expectation(ket, identity, ket, iprint=self._iprint))
        H = self._mpo(driver, symm_type, self._const, self._h1, self._V)
        energy = float(driver.expectation(ket, H, ket, iprint=self._iprint)) / norm
        bond_dim = ket.info.bond_dim

        def fitted(p: int, create: bool) -> _MPS:
            # f_p^dag psi or f_p psi; the fit keeps its norm
            j, s = divmod(p, 2)
            if symm_type == SymmetryTypes.SGF:
                site_op = driver.get_site_mpo("C" if create else "D", p, iprint=0)
            else:
                name = ("c" if create else "d") if s == 0 else ("C" if create else "D")
                site_op = driver.get_site_mpo(name, j, iprint=0)
            state = driver.get_random_mps(
                tag=f"{'P' if create else 'R'}{p}{tag}",
                bond_dim=bond_dim,
                center=ket.center,
                dot=ket.dot,
                target=site_op.op.q_label + ket.info.target,
            )
            driver.multiply(
                state,
                site_op,
                ket,
                n_sweeps=2,
                tol=1e-12,
                bra_bond_dims=[bond_dim],
                iprint=self._iprint,
            )
            return state

        particle, hole = np.zeros((2 * L, 2 * L)), np.zeros((2 * L, 2 * L))
        for bl in blocks:
            fs = [self._index[_bath(bl), a] for a in range(self._bath_sizes[bl])]
            added = [fitted(p, create=True) for p in fs]
            removed = [fitted(p, create=False) for p in fs]
            # Both matrices are real symmetric
            for a, p in enumerate(fs):
                for b, q in enumerate(fs[a:], start=a):
                    particle[p, q] = particle[q, p] = (
                        energy * driver.expectation(added[a], identity, added[b])
                        - driver.expectation(added[a], H, added[b])
                    ) / norm
                    hole[p, q] = hole[q, p] = (
                        driver.expectation(removed[b], H, removed[a])
                        - energy * driver.expectation(removed[b], identity, removed[a])
                    ) / norm
            for state in [*added, *removed]:
                _remove_mps(scratch, state.info.tag)
        return particle, hole

    @diagnostic_stage
    def overlap(self, Op: OpSum, force_real: bool = True) -> float | complex:
        """
        Calculate the expectation value of an operator in the ground state of the impurity problem.

        With ``"s"`` in :attr:`symmetries` and no ``"sz"``, it is the average
        over the states of the spin multiplet, as the density matrices are.

        Parameters
        ----------
        Op : fockit.algebra.OpSum
            Operator to take expectation of, with at most two-body terms. The
            bath modes are ``("bath_" + block, index)``.
        force_real : bool, optional
            Whether the result should be real or complex.

        Returns
        -------
        float or complex
            Expectation value.

        """
        const, h1, V = Op_to_tensors(Op, self._index)
        res = complex(self._expectation(np.real(const), h1.real, V.real))
        if np.iscomplexobj(h1):
            res += 1j * self._expectation(np.imag(const), h1.imag, V.imag)
        if force_real:
            return res.real
        return res

    def _expectation(
        self, const: float, h1: NDArray[np.float64], V: NDArray[np.float64]
    ) -> float:
        # <const + sum h1 c^dag c + sum V c^dag c^dag c c> in the ground state,
        # averaged over the spin multiplet with a conserved total spin and no
        # spin projection, from the rank with the state
        total = 0.0
        if self._state is not None:
            scratch, sector = self._state
            total = self._state_expectation(
                scratch.name, "KET", sector, len(self._sites), const, h1, V
            )
        return float(self.comm.allreduce(total))


class Block2ThermalImpuritySolver(_Block2Base, ThermalImpuritySolver):
    """
    Grand-canonical impurity solver at finite temperature using DMRG from block2.

    The density matrices are thermal averages over every particle number of
    the impurity problem, with the chemical potential of :meth:`set_h_imp`, as
    :class:`risb.ThermalLatticeSolver` needs. It is for a collinear
    (spin-diagonal) impurity problem with real terms, and needs the optional
    dependency `block2 <https://block2.readthedocs.io>`__.

    With ``method="purification"``, the thermal state is a matrix product
    state of the orbitals and an ancilla next to each, evolved in imaginary
    time from infinite temperature, as in A. E. Feiguin and S. R. White, Phys.
    Rev. B 72, 220401(R) (2005)
    (`arXiv:cond-mat/0510124 <https://arxiv.org/abs/cond-mat/0510124>`__),
    with time-step targeting fourth-order Runge-Kutta steps.

    With ``method="lowest"``, the thermal average is over the lowest states of
    each sector within ``delta`` particles of half filling, found together by
    state-averaged DMRG and then each refined alone, and keeps the states with
    ``beta * (E - E0) <= eta`` above the lowest energy ``E0``, as in L.
    Giordano, Y. Tan, Z.-H. Cui, and C. Sun,
    `arXiv:2601.01641 <https://arxiv.org/abs/2601.01641>`__. It is for low
    temperatures, where few states have a weight. ``method="lowest-scan"``
    takes the particle numbers from half filling outwards instead, until the
    lowest state of each of the two at the ends has ``beta * (E - E0) >
    eta``.

    Parameters
    ----------
    h_int : fockit.algebra.OpSum
        Interaction Hamiltonian of the physical orbitals. Its modes are
        ``(block, index)``, e.g. ``nc("up", 0) * nc("dn", 0)``.
    gf_struct : risb.types.GfStruct
        Structure of the matrices. It must be a
        list of pairs, each containing the name of the
        matrix block as a string and the size of that block.
        For example: ``[ ('up', 3), ('dn', 3) ]``.
    beta : float
        Inverse temperature of the impurity problem.
    bond_dim : int, optional
        Largest bond dimension of the matrix product states.
    time_step : float, optional
        Largest step in imaginary time of ``"purification"``. The state
        evolves to ``beta / 2`` in equal steps.
    symmetries : sequence of str, optional
        Conserved quantity besides the particle number, ``"sz"``
        (:math:`S_z`) or ``"s"`` (:math:`S`), or empty for the particle
        number only. Every sector is in the average. Default is ``["sz"]``.
    spin_blocks : sequence of tuple, optional
        The names of the spin-up and spin-down block of each pair of blocks
        in ``gf_struct`` with the same orbitals. Default is
        ``[("up", "dn")]``.
    method : str, optional
        ``"lowest"`` (the default), ``"lowest-scan"`` or ``"purification"``.
    eta : float, optional
        Largest ``beta * (E - E0)`` of a state in ``"lowest"`` and
        ``"lowest-scan"``. Default is 8.
    delta : int, optional
        Largest difference of the particle number from half filling of a
        sector in ``"lowest"``. Default is 2.
    settings : Block2Settings, optional
        Settings of block2, by default ``Block2Settings()``.
        The symmetry-mixing sweeps start each solve of ``"lowest"`` and
        ``"lowest-scan"``. With ``settings.reuse_states``, the lowest state
        of each sector starts instead from that of the previous solve, with
        the stages of ``settings.warm_mix_schedule``.
    calculate_variance : bool, optional
        Whether :meth:`solve` calculates the energy variance ``<H^2> -
        <H>^2`` of each state in the thermal average of ``"lowest"`` and
        ``"lowest-scan"``, which is zero for an eigenstate, as in
        :class:`Block2ImpuritySolver`. Default is False.
    bath_size : mapping, optional
        Number of bath orbitals of each block, ``B`` times its size for ghost
        RISB with ``B`` quasiparticle orbitals per orbital, e.g.,
        ``{"up": 3, "dn": 3}`` for ``B = 3`` and one orbital per spin. Blocks
        that are not given have as many bath orbitals as physical orbitals
        (``B = 1``).
    comm : risb.helpers_mpi.Comm, optional
        MPI communicator, e.g. ``mpi4py.MPI.COMM_WORLD``, whose ranks solve
        the sectors of ``"lowest"`` and ``"lowest-scan"`` in parallel.
        ``"purification"`` runs on
        rank 0. Every rank must call :meth:`solve` and :meth:`overlap`.
        Default is a single process.
    diagnostics : risb.diagnostics.Block2Observer, optional
        Use :class:`~risb.diagnostics.Block2ThermalDiagnostics` for reports
        and native output.

    Raises
    ------
    ValueError
        If ``spin_blocks`` does not pair every block of ``gf_struct`` with one
        of the same size, if ``symmetries`` is not empty, ``"sz"`` or ``"s"``,
        if ``method`` is unknown, if ``calculate_variance`` is True with
        ``"purification"``, or if ``h_int`` does not conserve the symmetries.

    """

    def __init__(
        self,
        h_int: OpSum,
        gf_struct: GfStruct,
        beta: float,
        bond_dim: int = 500,
        time_step: float = 0.1,
        symmetries: Sequence[str] = ("sz",),
        spin_blocks: Sequence[tuple[str, str]] = (("up", "dn"),),
        method: str = "lowest",
        eta: float = 8.0,
        delta: int = 2,
        *,
        settings: Block2Settings | None = None,
        calculate_variance: bool = False,
        bath_size: Mapping[str, int] | None = None,
        comm: Comm | None = None,
        diagnostics: Block2Observer | None = None,
    ) -> None:
        super().__init__(
            gf_struct,
            bond_dim,
            Block2Settings() if settings is None else settings,
            spin_blocks,
            bath_size,
            comm,
            calculate_variance,
            diagnostics,
        )

        #: float : Inverse temperature of the impurity problem.
        self.beta = beta

        #: float : Largest step in imaginary time.
        self.time_step = time_step

        #: list : Conserved quantities besides the particle number.
        self.symmetries = list(symmetries)

        if self.symmetries not in ([], ["sz"], ["s"]):
            msg = 'symmetries must be [], ["sz"] or ["s"].'
            raise ValueError(msg)

        #: str : How the thermal state is found.
        self.method = method

        #: float : Largest ``beta * (E - E0)`` of a state in ``"lowest"``.
        self.eta = eta

        #: int : Largest difference of the particle number from half filling
        #: of a sector in ``"lowest"``.
        self.delta = delta

        if method not in ("lowest", "lowest-scan", "purification"):
            msg = 'method must be "lowest", "lowest-scan" or "purification".'
            raise ValueError(msg)
        if calculate_variance and method == "purification":
            msg = 'calculate_variance needs method "lowest" or "lowest-scan".'
            raise ValueError(msg)

        # The directories of the thermal state, and its pure states with their
        # weights: the purified state, without a sector, or the lowest states
        self._dirs: list[tempfile.TemporaryDirectory[str]] = []
        self._states: list[_ThermalState] = []
        # With settings.reuse_states, the lowest state of each sector this
        # rank solved last, and the number of states found in it. Each solve
        # replaces them, so a checkpoint keeps the old ones
        self._kept: dict[tuple[int, _Sector], tempfile.TemporaryDirectory[str]] = {}
        self._counts: dict[tuple[int, _Sector], int] = {}
        self.set_h_int(h_int)

        #: float : Thermal average of the impurity Hamiltonian, set by
        #: :meth:`solve`.
        self.energy: float

        #: float : ``-log(Z) / beta`` with ``Z`` the partition function, set by
        #: :meth:`solve`.
        self.grand_potential: float

        #: float : Entropy ``beta * (energy - grand_potential)`` of the impurity
        #: problem, set by :meth:`solve`.
        self.entropy: float

        #: float or None : Largest energy variance ``<H^2> - <H>^2`` of the
        #: states in the thermal average, set by :meth:`solve` with
        #: :attr:`calculate_variance`.
        self.variance: float | None = None

    @override
    @diagnostic_stage
    def solve(self) -> None:
        """
        Solve for the thermal state of the impurity problem.

        Sets the density matrices :attr:`rho_f`, :attr:`rho_cf`, and
        :attr:`rho_c` of every block, :attr:`energy`, :attr:`grand_potential`,
        and :attr:`entropy`.

        Warns
        -----
        RuntimeWarning
            With ``"lowest"``, if the sectors ``delta`` particles from half
            filling have states with ``beta * (E - E0) <= eta``, and with
            ``"lowest"`` or ``"lowest-scan"``, if the states found with ``beta
            * (E - E0) > eta`` have a weight above ``1e-4``, and the first
            time DMRG discards a weight above ``settings.discarded_weight_tol``
            in a sector of the thermal average.

        Raises
        ------
        ValueError
            If the impurity Hamiltonian is not Hermitian, or if ``symmetries``
            has ``"s"`` and its spin-up and spin-down terms differ.

        """
        self._check_h_imp()
        self._emit(
            "configuration",
            sites=len(self._sites),
            method=self.method,
            beta=self.beta,
            bond_dim=self.bond_dim,
            settings=self.settings,
            symmetries=self.symmetries,
            eta=self.eta,
            delta=self.delta,
            calculate_variance=self.calculate_variance,
        )
        for d in self._dirs:
            d.cleanup()
        solve = self._purify if self.method == "purification" else self._lowest
        G, self.energy, log_Z, self._dirs, self._states = solve()
        self.grand_potential = -log_Z / self.beta
        self.entropy = self.beta * (self.energy - self.grand_potential)
        self._set_rho(G)
        if self.comm.rank == 0:
            self._emit(
                "thermal.summary",
                energy=self.energy,
                grand_potential=self.grand_potential,
                entropy=self.entropy,
            )

    @override
    def checkpoint(self) -> Checkpoint:
        """Save the states the next solve starts from."""
        kept, counts = self._kept, self._counts

        def restore() -> None:
            self._kept, self._counts = kept, counts

        return Checkpoint(restore)

    @diagnostic_stage
    def overlap(self, Op: OpSum, force_real: bool = True) -> float | complex:
        """
        Calculate the thermal average of an operator in the impurity problem.

        Parameters
        ----------
        Op : fockit.algebra.OpSum
            Operator to take expectation of, with at most two-body terms. The
            bath modes are ``("bath_" + block, index)``.
        force_real : bool, optional
            Whether the result should be real or complex.

        Returns
        -------
        float or complex
            Expectation value.

        """
        const, h1, V = Op_to_tensors(Op, self._index)
        res = complex(self._expectation(np.real(const), h1.real, V.real))
        if np.iscomplexobj(h1):
            res += 1j * self._expectation(np.imag(const), h1.imag, V.imag)
        if force_real:
            return res.real
        return res

    def _expectation(
        self, const: float, h1: NDArray[np.float64], V: NDArray[np.float64]
    ) -> float:
        # <const + sum h1 c^dag c + sum V c^dag c^dag c c> in the thermal state,
        # summed over the states of every rank
        total = 0.0
        for weight, scratch, tag, sector, n_elec in self._states:
            if sector is None:
                total += weight * self._purified_expectation(scratch, tag, const, h1, V)
            else:
                total += weight * self._state_expectation(
                    scratch, tag, sector, n_elec, const, h1, V
                )
        return float(self.comm.allreduce(total))

    def _purify(self) -> _ThermalResult:
        # The thermal state by purification, on rank 0
        L = len(self._sites)
        G, energy, log_Z = np.zeros((2 * L, 2 * L)), 0.0, 0.0
        dirs: list[tempfile.TemporaryDirectory[str]] = []
        states: list[_ThermalState] = []
        if self.comm.rank == 0:
            G, energy, log_Z, dirs, states = self._purified_state()
        return (
            self.comm.allreduce(G),
            self.comm.allreduce(energy),
            self.comm.allreduce(log_Z),
            dirs,
            states,
        )

    @diagnostic_stage
    @capture_block2
    def _purified_state(self) -> _ThermalResult:
        # The thermal state by purification
        L = len(self._sites)
        scratch = tempfile.TemporaryDirectory(dir=self.settings.scratch_dir)
        symm_type = SymmetryTypes.SU2 if "s" in self.symmetries else SymmetryTypes.SZ
        if self.symmetries:
            driver = self._new_driver(scratch.name, symm_type)
            driver.initialize_system(n_sites=L, n_elec=L, spin=0)
            mpo = self._mpo(
                driver, symm_type, self._const, self._h1, self._V, ancilla=True
            )
            ket, t0, log_norm = driver.get_ancilla_mps("KET0"), 0.0, 0.0
        else:
            # block2's infinite-temperature state has one particle number at
            # each bond between two pairs of a spin orbital and its ancilla,
            # and td_dmrg keeps no state without weight, so particles never
            # move between pairs that no two neighbouring sites connect. A
            # first step exp(-t0 H) by a Taylor series of MPO applications
            # gives weight to every particle number
            n = 2 * L
            driver = self._new_driver(scratch.name, SymmetryTypes.SGF)
            driver.initialize_system(n_sites=n, n_elec=n, spin=0)
            driver.get_ancilla_mps("KET0", target=driver.bw.SX(n, 0, 0))
            driver.initialize_system(n_sites=2 * n, n_elec=n, spin=0)
            ket0 = ket = driver.load_mps("KET0")
            identity = driver.get_identity_mpo()
            t0 = min(_SEED_TIME, self.beta / 2)
            for k in range(_SEED_ORDER, 0, -1):
                # ket0 - t0 / k H ket
                s = -t0 / k
                bra = driver.get_random_mps(f"SEED{k}", bond_dim=self.bond_dim)
                driver.addition(
                    bra,
                    ket0,
                    ket,
                    mpo_a=identity,
                    mpo_b=self._doubled_mpo(
                        driver, s * self._const, s * self._h1, s * self._V
                    ),
                    bra_bond_dims=[self.bond_dim],
                    n_sweeps=20,
                    tol=1e-12,
                    cutoff=self.settings.cutoff,
                    iprint=self._iprint,
                )
                ket = bra
            log_norm = float(
                np.log(driver.expectation(ket, identity, ket, iprint=self._iprint))
            )
            mpo = self._doubled_mpo(driver, self._const, self._h1, self._V)
        # exp(-beta H / 2) on the infinite-temperature state, normalized
        # after each step
        self._emit(
            "purification.started",
            target_time=self.beta / 2,
            steps=max(1, math.ceil((self.beta / 2 - t0) / self.time_step)),
            sub_sweeps=self.settings.sub_sweeps,
        )
        ket = driver.td_dmrg(
            mpo,
            ket,
            target_t=self.beta / 2 - t0,
            n_steps=max(1, math.ceil((self.beta / 2 - t0) / self.time_step)),
            bond_dims=[self.bond_dim],
            te_type="rk4",
            n_sub_sweeps=self.settings.sub_sweeps,
            normalize_mps=True,
            hermitian=True,
            final_mps_tag="KET",
            cutoff=self.settings.cutoff,
            iprint=self._iprint,
        )
        # Z is 4^L times the product of the squared norms before each
        # normalization
        log_Z = (
            L * np.log(4)
            + log_norm
            + float(np.sum(np.log(np.real(driver._te.normsqs))))
        )
        energy = float(driver.expectation(ket, mpo, ket, iprint=self._iprint))

        # The thermal state as a state of the orbitals and the ancillas, with
        # at most a conserved spin projection, and its 1-RDM of the orbitals
        if self.symmetries:
            driver.initialize_system(n_sites=2 * L, n_elec=2 * L, spin=0)
            if symm_type == SymmetryTypes.SU2:
                driver.align_mps_center(ket, ref=0)
                ket = driver.mps_change_to_sz(ket, "ZKET", sz=0)
                driver.symm_type = SymmetryTypes.SZ
                driver.initialize_system(n_sites=2 * L, n_elec=2 * L, spin=0)
        ket.save_data()
        ket.info.save_data(f"{scratch.name}/{ket.info.tag}-mps_info.bin")
        if self.symmetries:
            dm_up, dm_dn = driver.get_1pdm(ket, iprint=self._iprint)
            G = np.zeros((2 * L, 2 * L))
            G[0::2, 0::2], G[1::2, 1::2] = dm_up[0::2, 0::2], dm_dn[0::2, 0::2]
        else:
            G = np.asarray(driver.get_1pdm(ket, iprint=self._iprint))[0::2, 0::2]
        return G, energy, log_Z, [scratch], [(1.0, scratch.name, ket.info.tag, None, L)]

    @capture_block2
    def _purified_expectation(
        self,
        scratch: str,
        tag: str,
        const: float,
        h1: NDArray[np.float64],
        V: NDArray[np.float64],
    ) -> float:
        # <const + sum h1 c^dag c + sum V c^dag c^dag c c> in the purified
        # state tag
        L = len(self._sites)
        if self.symmetries:
            driver = self._new_driver(scratch, SymmetryTypes.SZ)
            driver.initialize_system(n_sites=L, n_elec=L, spin=0)
            mpo = self._mpo(driver, SymmetryTypes.SZ, const, h1, V, ancilla=True)
        else:
            driver = self._new_driver(scratch, SymmetryTypes.SGF)
            driver.initialize_system(n_sites=4 * L, n_elec=2 * L, spin=0)
            mpo = self._doubled_mpo(driver, const, h1, V)
        ket = driver.load_mps(tag)
        return float(driver.expectation(ket, mpo, ket, iprint=self._iprint))

    def _lowest(self) -> _ThermalResult:
        # The thermal average over the lowest states with beta (E - E0) <= eta
        # of the sectors within delta particles of half filling, or with
        # "lowest-scan" of the particle numbers from half filling outwards
        # until the lowest state at both ends is outside the window. Each
        # sector solves for its lowest state, and for twice as many states
        # until the highest is above the window or every state of the sector
        # is found, or with settings.reuse_states at least as many as the
        # previous solve found. The ranks split the sectors
        L = len(self._sites)
        window = self.eta / self.beta
        if self.method == "lowest":
            numbers = list(
                range(max(0, L - self.delta), min(2 * L, L + self.delta) + 1)
            )
        else:
            numbers = [L - 1, L, L + 1]
        tasks: list[tuple[int, _Sector]] = []
        runs: dict[int, _Run] = {}
        lowest: dict[int, float] = {}
        next_kept: dict[tuple[int, _Sector], tempfile.TemporaryDirectory[str]] = {}
        next_counts: dict[tuple[int, _Sector], int] = {}
        while numbers:
            self._emit("scan.extended", particle_numbers=numbers, energy_window=window)
            start = len(tasks)
            tasks += [
                (n_elec, sector)
                for n_elec in numbers
                for sector in self._spin_sectors(min(n_elec, 2 * L - n_elec))
            ]
            new = range(start + self.comm.rank, len(tasks), self.comm.size)
            for i in new:
                previous = self._kept.get(tasks[i])
                runs[i] = self._run(
                    tasks[i][1],
                    tasks[i][0],
                    1,
                    None if previous is None else previous.name,
                )
                if self.settings.reuse_states:
                    next_kept[tasks[i]] = tempfile.TemporaryDirectory(
                        dir=self.settings.scratch_dir
                    )
                    _copy_mps(runs[i][4].name, next_kept[tasks[i]].name, "KET")
            lowest |= gather_tasks(self.comm, {i: runs[i][0][0] for i in new})
            lowest_n: dict[int, float] = {}
            for i, e in lowest.items():
                lowest_n[tasks[i][0]] = min(lowest_n.get(tasks[i][0], np.inf), e)
            numbers = []
            if self.method == "lowest-scan":
                # The next particle number past each end with a state in the
                # window
                E0 = min(lowest_n.values())
                numbers = [
                    n + step
                    for n, step in ((min(lowest_n), -1), (max(lowest_n), 1))
                    if 0 <= n + step <= 2 * L and lowest_n[n] - E0 <= window
                ]
                self._emit(
                    "scan.decision",
                    lowest_by_particles=lowest_n,
                    lowest_energy=E0,
                    energy_window=window,
                    next_particles=numbers,
                )
        E0 = min(lowest.values())
        for i in runs:
            n_elec, sector = tasks[i]
            size = _sector_size(L, n_elec, sector)
            while max(runs[i][0]) - E0 <= window and len(runs[i][0]) < size:
                nroots = min(
                    max(2 * len(runs[i][0]), self._counts.get(tasks[i], 0)), size
                )
                self._emit(
                    "roots.increased",
                    particles=n_elec,
                    sector=sector,
                    old=len(runs[i][0]),
                    new=nroots,
                    energy_window=window,
                )
                runs[i][4].cleanup()
                runs[i] = self._run(sector, n_elec, nroots)
            if self.settings.reuse_states:
                next_counts[tasks[i]] = len(runs[i][0])
            logger.debug(
                "Sector %d, %s: energies above the lowest %s",
                n_elec,
                sector,
                np.round(np.array(runs[i][0]) - E0, 6),
            )
        self._kept, self._counts = next_kept, next_counts
        energies = gather_tasks(self.comm, {i: run[0] for i, run in runs.items()})

        weights: dict[tuple[int, int], float] = {}
        n_states, excluded = 0, 0.0
        for i, es in energies.items():
            # Every state of a spin multiplet has the same weight
            twos = tasks[i][1][0]
            multiplicity = 1 if twos is None else twos + 1
            for k, e in enumerate(es):
                weight = multiplicity * np.exp(-self.beta * (e - E0))
                if e - E0 <= window:
                    weights[i, k] = weight
                    n_states += multiplicity
                else:
                    excluded += weight
        Z = float(sum(weights.values()))
        energy = float(sum(w * energies[i][k] for (i, k), w in weights.items())) / Z

        G, variance = np.zeros((2 * L, 2 * L)), 0.0
        dirs: list[tempfile.TemporaryDirectory[str]] = []
        states: list[_ThermalState] = []
        for i, (_, run_Gs, tags, _, scratch) in runs.items():
            n_elec, sector = tasks[i]
            kept = [(k, w / Z) for (j, k), w in weights.items() if j == i]
            if not kept:
                scratch.cleanup()
                continue
            dirs.append(scratch)
            for k, p in kept:
                G += p * run_Gs[k]
                states.append((float(p), scratch.name, tags[k], sector, n_elec))
                if self.calculate_variance:
                    v, h_tag = self._variance(scratch.name, sector, n_elec, tags[k])
                    _remove_mps(scratch.name, h_tag)
                    variance = max(variance, v)
        G = self.comm.allreduce(G)
        if self.calculate_variance:
            self.variance = max(self.comm.allgather(variance))
        # The largest discarded weight of the sectors in the average
        discarded = gather_tasks(
            self.comm,
            {i: run[3] for i, run in runs.items() if any(j == i for j, _ in weights)},
        )
        if self.comm.rank == 0:
            self._report(
                tasks, energies, E0, n_states, excluded / Z, max(discarded.values())
            )
        return G, energy, -self.beta * E0 + np.log(Z), dirs, states

    def _report(
        self,
        tasks: Sequence[tuple[int, _Sector]],
        energies: Mapping[int, Sequence[float]],
        E0: float,
        n_states: int,
        excluded: float,
        discarded: float,
    ) -> None:
        # Log the lowest states, and warn if delta or eta is too small
        L = len(self._sites)
        lowest: dict[int, float] = {}
        for i, es in energies.items():
            n_elec = tasks[i][0]
            lowest[n_elec] = min(lowest.get(n_elec, np.inf), self.beta * (es[0] - E0))
        n0, sector0 = tasks[min(energies, key=lambda i: energies[i][0])]
        self._emit(
            "thermal.window",
            lowest_energy=E0,
            particles=n0,
            sector=sector0,
            states=n_states,
            known_excluded_weight=excluded,
            discarded_weight=discarded,
            variance=self.variance,
        )
        logger.info("Lowest energy %.10f, sector %d, %s", E0, n0, sector0)
        logger.info(
            "Lowest beta (E - E0) by particle number: %s",
            ", ".join(f"{n}: {b:.2f}" for n, b in sorted(lowest.items())),
        )
        logger.info(
            "%d states in the thermal average. The found states outside it have "
            "a weight of %.1e",
            n_states,
            excluded,
        )
        logger.info("Largest discarded weight of the sectors in it %.1e", discarded)
        if self.variance is not None:
            logger.info("Largest energy variance of its states %.1e", self.variance)
        edges = []
        if self.method == "lowest":
            edges = [n for n in (L - self.delta, L + self.delta) if 0 < n < 2 * L]
        inside = [n for n in edges if lowest[n] <= self.eta]
        if inside:
            msg = (
                f"Sectors with {inside} particles, delta from half filling, have "
                f"states with beta (E - E0) <= eta. Increase delta."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=5)
        if excluded > _EXCLUDED_WEIGHT_TOL:
            msg = (
                f"The found states with beta (E - E0) > eta have a weight of "
                f"{excluded:.1e}, which changes the density matrices by up to "
                f"twice as much. Increase eta."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=5)
        tol = self.settings.discarded_weight_tol
        if discarded > tol:
            msg = (
                f"DMRG discarded a weight of {discarded:.0e}, "
                f"above discarded_weight_tol = {tol:.0e}."
            )
            self._warn_once("discarded_weight", msg, stacklevel=5)

    def _spin_sectors(self, top: int) -> list[_Sector]:
        # The spin sectors of a particle number with top unpaired electrons at
        # most
        if "s" in self.symmetries:
            return [(twos, None) for twos in range(top % 2, top + 1, 2)]
        if "sz" in self.symmetries:
            return [(None, twosz) for twosz in range(-top, top + 1, 2)]
        return [(None, None)]

    def _doubled_mpo(
        self,
        driver: DMRGDriver,
        const: float,
        h1: NDArray[np.float64],
        V: NDArray[np.float64],
    ) -> _MPO:
        # The MPO of the particle-number chain of each spin orbital and its
        # ancilla next to it, with h1 and V on the spin orbitals
        n = len(h1)
        p = np.arange(0, 2 * n, 2)
        h1_doubled = np.zeros((2 * n, 2 * n))
        h1_doubled[np.ix_(p, p)] = h1
        V_doubled = np.zeros((2 * n,) * 4)
        V_doubled[np.ix_(p, p, p, p)] = V
        return self._mpo(driver, SymmetryTypes.SGF, const, h1_doubled, V_doubled)


class ChargePredictor(ImpurityChargePredictor):
    r"""
    Number of electrons :math:`N_c` on the physical orbitals of a :class:`Block2ImpuritySolver`, for an impurity Hamiltonian that has not been solved.

    The prediction is :math:`N_c` of the lowest state of the impurity
    Hamiltonian in the span of the kept states. These are the ground state
    :math:`|0\rangle` and the charge response
    :math:`(H - E_0)^{-1} Q N_c |0\rangle` of each of the last `max_solves`
    solves, with :math:`Q = 1 - |0\rangle\langle 0|`. The charge response is
    the first-order change of the ground state when :math:`-\delta\mu N_c` is
    added to :math:`H`. Nearly linearly dependent combinations of the kept
    states are dropped. The kept states are of one sector of the spin: a solve
    in another sector replaces them.

    Parameters
    ----------
    impurity_solver : Block2ImpuritySolver
        Impurity solver whose ground states are kept.
    max_solves : int, optional
        Number of the most recent solves whose states are kept.
    match_last_solve : bool, optional
        Shift the prediction so that at the impurity Hamiltonian of the last
        solve it is the :math:`N_c` of that solve. This removes the error of
        the Rayleigh-Ritz method from a ground state that is not an exact
        eigenstate, e.g., a matrix product state of finite bond dimension.
        Default is ``True``.

    """

    def __init__(
        self,
        impurity_solver: Block2ImpuritySolver,
        max_solves: int = 4,
        match_last_solve: bool = True,
    ) -> None:
        #: risb.impurity_solvers.Block2ImpuritySolver : The impurity solver
        #: whose solves the predictor uses.
        self.impurity_solver = impurity_solver
        self.max_solves = max_solves
        self.match_last_solve = match_last_solve

        #: list of str : Tags of the matrix product states of the ground state
        #: and charge response of each kept solve.
        self.tags: list[str] = []

        #: tuple : Sector of the kept states, as
        #: :attr:`~risb.impurity_solvers.Block2ImpuritySolver.sector`.
        self.sector: tuple[tuple[str, float], ...] | None = None

        #: numpy.ndarray : Inner products of the states of :attr:`tags`.
        self.inner_products = np.zeros((0, 0), dtype=complex)

        #: numpy.ndarray : Matrix elements of :math:`N_c` between the states of
        #: :attr:`tags`.
        self.N_c_elements = np.zeros((0, 0), dtype=complex)

        #: numpy.ndarray : Matrix elements of the impurity Hamiltonian between
        #: the states of :attr:`tags`.
        self.h_imp_elements = np.zeros((0, 0), dtype=complex)

        #: float : :math:`N_c` of the Rayleigh-Ritz method at the impurity
        #: Hamiltonian of the last solve minus the :math:`N_c` of that solve.
        #: Zero without `match_last_solve`.
        self.charge_offset = 0.0

        self._scratch: tempfile.TemporaryDirectory[str] | None = None
        self._n_added = 0

    @override
    def add_states(self) -> None:
        """
        Keep the ground state and charge response of the last solve of :attr:`impurity_solver`.

        With `match_last_solve`, also set :attr:`h_imp_elements` and
        :attr:`charge_offset` at the impurity Hamiltonian of the solve.

        """
        solver = self.impurity_solver
        if self._scratch is None:
            self._scratch = tempfile.TemporaryDirectory(dir=solver.settings.scratch_dir)
        sector = tuple(sorted(solver.sector.items()))
        n_drop = len(self.tags) if sector != self.sector else 0
        self.sector = sector
        kept: list[str] = []
        if solver._state is not None:
            response = solver.charge_response()
            scratch, solver_sector = solver._state
            L = len(solver._sites)
            driver, _ = solver._driver(scratch.name, solver_sector, L)
            norm = driver.expectation(
                driver.load_mps(response),
                driver.get_identity_mpo(),
                driver.load_mps(response),
                iprint=solver._iprint,
            )
            kept = ["KET"] if norm == 0 else ["KET", response]
            for m, tag in enumerate(kept):
                new_tag = f"STATE{self._n_added + m}"
                copied = driver.copy_mps(driver.load_mps(tag), tag=new_tag)
                copied.info.save_data(f"{scratch.name}/{new_tag}-mps_info.bin")
                _move_mps(scratch.name, self._scratch.name, new_tag)
        n_new = solver.comm.allreduce(len(kept))
        new_tags = [f"STATE{self._n_added + m}" for m in range(n_new)]
        self._n_added += n_new
        n_drop = max(n_drop, len(self.tags) + len(new_tags) - 2 * self.max_solves)
        for tag in self.tags[:n_drop]:
            _remove_mps(self._scratch.name, tag)
        self.tags = [*self.tags[n_drop:], *new_tags]
        overlaps = np.zeros((len(self.tags), len(new_tags)), dtype=complex)
        N_c = np.zeros_like(overlaps)
        if solver._state is not None:
            driver, symm_type = solver._driver(
                self._scratch.name, solver._state[1], len(solver._sites)
            )
            identity = driver.get_identity_mpo()
            N_c_mpo = _n_c_mpo(solver, driver, symm_type)
            for j, new_tag in enumerate(new_tags):
                ket = driver.load_mps(new_tag)
                for i, tag in enumerate(self.tags):
                    bra = driver.load_mps(tag)
                    driver.align_mps_center(bra, ket)
                    overlaps[i, j] = driver.expectation(
                        bra, identity, ket, iprint=solver._iprint
                    )
                    N_c[i, j] = driver.expectation(
                        bra, N_c_mpo, ket, iprint=solver._iprint
                    )
        self.inner_products = _with_new_states(
            self.inner_products, n_drop, solver.comm.allreduce(overlaps)
        )
        self.N_c_elements = _with_new_states(
            self.N_c_elements, n_drop, solver.comm.allreduce(N_c)
        )
        self.charge_offset = 0.0
        if self.match_last_solve:
            self.set_h_imp_elements()
            self.charge_offset = self.charge(0.0) - sum(
                np.trace(solver.rho_c[bl]).real for bl, _ in solver.gf_struct
            )

    @override
    def set_h_imp_elements(self) -> None:
        """Set :attr:`h_imp_elements` from the current impurity Hamiltonian of :attr:`impurity_solver`."""
        solver = self.impurity_solver
        elements = np.zeros((len(self.tags),) * 2, dtype=complex)
        if solver._state is not None and self._scratch is not None:
            driver, symm_type = solver._driver(
                self._scratch.name, solver._state[1], len(solver._sites)
            )
            h_imp = solver._mpo(driver, symm_type, solver._const, solver._h1, solver._V)
            for j, ket_tag in enumerate(self.tags):
                ket = driver.load_mps(ket_tag)
                for i, bra_tag in enumerate(self.tags[: j + 1]):
                    bra = driver.load_mps(bra_tag)
                    driver.align_mps_center(bra, ket)
                    elements[i, j] = driver.expectation(
                        bra, h_imp, ket, iprint=solver._iprint
                    )
                    elements[j, i] = np.conj(elements[i, j])
        self.h_imp_elements = solver.comm.allreduce(elements)

    @override
    def charge(self, dmu: float) -> float:
        r"""Return :math:`N_c` of the lowest state in the span of the states of :attr:`tags`, with :math:`-\delta\mu N_c` added to the impurity Hamiltonian of :meth:`set_h_imp_elements` and :math:`\delta\mu` = ``dmu``, minus :attr:`charge_offset`."""
        scale = 1 / np.sqrt(np.diag(self.inner_products).real)
        normalized = np.outer(scale, scale)
        return (
            get_rayleigh_ritz_impurity_charge(
                normalized * self.inner_products,
                normalized * self.h_imp_elements,
                normalized * self.N_c_elements,
                dmu,
                _LINEAR_DEPENDENCE_TOL,
            )
            - self.charge_offset
        )


def charge_susceptibility(impurity_solver: Block2ImpuritySolver) -> float:
    r"""
    Return the static charge susceptibility of the physical orbitals of a solved impurity problem.

    It is the change of the number of electrons :math:`N_c` on the physical
    orbitals when :math:`-\mu N_c` is added to the impurity Hamiltonian,

    .. math::

        \frac{d \langle N_c \rangle}{d\mu}
        = 2 \langle 0 | N_c Q (H - E_0)^{-1} Q N_c | 0 \rangle,

    in the sector of the ground state :math:`|0\rangle`, with
    :math:`Q = 1 - |0\rangle\langle 0|`, from the charge response of
    :meth:`~risb.impurity_solvers.Block2ImpuritySolver.charge_response`. The
    ground state must not be degenerate.

    Parameters
    ----------
    impurity_solver : Block2ImpuritySolver
        Solved, so that it keeps the matrix product state of its ground state.

    Returns
    -------
    float

    """
    tag = impurity_solver.charge_response()
    assert impurity_solver._state is not None
    scratch, sector = impurity_solver._state
    driver, symm_type = impurity_solver._driver(
        scratch.name, sector, len(impurity_solver._sites)
    )
    ground = driver.load_mps("KET")
    response = driver.load_mps(tag)
    driver.align_mps_center(response, ground)
    N_c = _n_c_mpo(impurity_solver, driver, symm_type)
    overlap = driver.expectation(ground, N_c, response, iprint=impurity_solver._iprint)
    return 2 * float(np.real(overlap))


def _energy_matrices_from_densities(
    h1: NDArray[np.float64], G: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    # <c_p (E - H) c_q^dag> and <c_q^dag (H - E) c_p> of an eigenstate, for
    # modes p, q that the interaction does not act on, from the one-body terms
    # h1 and G = <c^dag c>: there [H, c_p] = -sum_r h1[p, r] c_r
    particle = G.T @ h1 - h1
    hole = -h1 @ G.T
    return particle, hole


def _bath(bl: str) -> str:
    return "bath_" + bl


def _real(A: NDArray[np.inexact]) -> NDArray[np.float64]:
    if np.abs(A.imag).max(initial=0) > 1e-12:
        msg = "Block2ImpuritySolver needs a real impurity Hamiltonian."
        raise ValueError(msg)
    return np.asarray(A.real, dtype=np.float64)


def _sector_size(L: int, n_elec: int, sector: _Sector) -> int:
    # Number of states (spin multiplets with a conserved total spin) of
    # n_elec electrons in L spatial orbitals in sector
    twos, twosz = sector
    if twos is not None:
        # Weyl-Paldus formula
        return (
            (twos + 1)
            * math.comb(L + 1, (n_elec - twos) // 2)
            * math.comb(L + 1, (n_elec + twos) // 2 + 1)
            // (L + 1)
        )
    if twosz is not None:
        return math.comb(L, (n_elec + twosz) // 2) * math.comb(L, (n_elec - twosz) // 2)
    return math.comb(2 * L, n_elec)


def _n_c_mpo(
    impurity_solver: Block2ImpuritySolver, driver: DMRGDriver, symm_type: SymmetryTypes
) -> _MPO:
    # The MPO of the number of electrons on the physical orbitals
    L = len(impurity_solver._sites)
    h1 = np.zeros((2 * L, 2 * L))
    for bl, size in impurity_solver.gf_struct:
        for a in range(size):
            h1[impurity_solver._index[bl, a], impurity_solver._index[bl, a]] = 1.0
    return impurity_solver._mpo(driver, symm_type, 0.0, h1, np.zeros((2 * L,) * 4))


def _copy_mps(source: str, target: str, tag: str) -> None:
    # Copy the files of the matrix product state tag from source to target
    for path in Path(source).iterdir():
        if path.name == f"{tag}-mps_info.bin" or f".{tag}." in path.name:
            shutil.copy(path, Path(target) / path.name)


def _move_mps(source: str, target: str, tag: str) -> None:
    # Move the files of the matrix product state tag from source to target
    for path in Path(source).iterdir():
        if path.name == f"{tag}-mps_info.bin" or f".{tag}." in path.name:
            shutil.move(path, Path(target) / path.name)


def _with_new_states(
    M: NDArray[np.inexact], n_drop: int, new_columns: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    # M without its first n_drop states, with the columns and rows of the new
    # states, <psi_i|op|psi_new> for every kept state i
    old = M[n_drop:, n_drop:]
    n_old = old.shape[0]
    grown = np.zeros((n_old + new_columns.shape[1],) * 2, dtype=complex)
    grown[:n_old, :n_old] = old
    grown[:, n_old:] = new_columns
    grown[n_old:, :] = new_columns.conj().T
    return grown


def _remove_mps(scratch: str, tag: str) -> None:
    # Delete the files of the matrix product state tag in scratch
    for path in Path(scratch).iterdir():
        if path.name == f"{tag}-mps_info.bin" or f".{tag}." in path.name:
            path.unlink()
