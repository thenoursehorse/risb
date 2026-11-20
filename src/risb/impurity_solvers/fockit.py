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

"""Impurity solver using exact diagonalization from fockit."""

import warnings
from abc import abstractmethod
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from functools import partial
from typing import Any, Literal, override

import numpy as np
import scipy.linalg
import scipy.sparse as sp
from fockit.algebra import (
    Ladder,
    OpSum,
    c,
    cdag,
    commutator,
    hc,
    nc,
    normal_order,
    zero,
)
from fockit.hilbert import (
    Basis,
    FermionSpace,
    build_basis,
    expand_state,
    expectation,
    matrix_elements,
    symmetry_components,
    to_matrix,
)
from fockit.hilbert.symmetries import (
    OnsiteSymmetry,
    PermutationSymmetry,
    symmetry_phases,
)
from numpy.typing import NDArray
from scipy.sparse.linalg import ArpackNoConvergence, aslinearoperator, eigsh, gmres

from risb.diagnostics import FockitObserver
from risb.diagnostics.fockit import FockitContext
from risb.diagnostics.output import stage
from risb.helpers import get_entropy_impurity, get_rayleigh_ritz_impurity_charge
from risb.helpers_mpi import Comm, SerialComm, gather_tasks
from risb.types import (
    BlockMatrix,
    BlockMatrixLike,
    GfStruct,
    ImpurityChargePredictor,
    ThermalImpuritySolver,
    ZeroTemperatureImpuritySolver,
)

# Boltzmann weight, relative to the ground state, below which a state is dropped
_WEIGHT_TOL = 1e-14

# Largest sector that a thermal solve diagonalizes as a dense matrix
_DENSE_DIM = 2000

# Times eigsh is retried with a doubled ncv when it does not converge
_ARPACK_RETRIES = 2

# Energy below the highest state found by eigsh at which a state was missed
_MISSED_TOL = 1e-10

# Weight of the found states outside the window of a thermal solve, relative
# to the states in it, above which it warns
_EXCLUDED_WEIGHT_TOL = 1e-4

# Eigenvalue of the inner products of the kept states of ChargePredictor,
# relative to the largest, below which a combination of them is dropped
_LINEAR_DEPENDENCE_TOL = 1e-10

# A symmetry sector: the values of the diagonal symmetries, None where a
# sector does not fix one, and the eigenvalues of the permutation and on-site
# symmetries, or None without them
type _Key = tuple[tuple[float | None, ...], tuple[complex, ...] | None]

# The annihilators of the modes into one sector they reach: the indices of the
# modes and the matrices
type _Annihilators = tuple[list[int], list[Any]]

# The annihilators (creators) of the modes into one sector they reach: that
# sector, the indices of the modes and the matrices
type _Ladder = tuple[_Key, list[int], list[Any]]


class _FockitBase:
    # The impurity Hamiltonian, density matrices and expectation values of the
    # fockit solvers. A subclass finds the states in _find_states

    def __init__(
        self,
        h_int: OpSum,
        gf_struct: GfStruct,
        conserved: Sequence[OpSum],
        bath_size: Mapping[str, int] | None,
        permutation_symmetries: Sequence[PermutationSymmetry] = (),
        onsite_symmetries: Sequence[OnsiteSymmetry] = (),
        comm: Comm | None = None,
        diagnostics: FockitObserver | None = None,
    ) -> None:
        #: fockit.algebra.OpSum : Interaction Hamiltonian.
        self.h_int = h_int

        #: risb.helpers_mpi.Comm : Communicator of the ranks the sectors are
        #: split over.
        self.comm = SerialComm() if comm is None else comm
        self.diagnostics = diagnostics

        #: risb.types.GfStruct : Block matrix structure of the physical orbitals
        #: (c-electrons).
        self.gf_struct = gf_struct

        #: risb.types.GfStruct : Block matrix structure of the bath orbitals
        #: (f-electrons).
        self.gf_struct_bath = [
            (_bath(bl), (bath_size or {}).get(bl, bl_size)) for bl, bl_size in gf_struct
        ]

        modes = [
            (bl, i)
            for bl, bl_size in self.gf_struct + self.gf_struct_bath
            for i in range(bl_size)
        ]
        if len(modes) % 2:
            msg = f"The impurity problem has {len(modes)} orbitals, so it has no half-filled sector."
            raise ValueError(msg)
        N = zero()
        for mode in modes:
            N += nc(*mode)
        self._modes = modes
        self._index = {mode: j for j, mode in enumerate(modes)}
        self._N = N
        self._permutation = list(permutation_symmetries)
        self._onsite = list(onsite_symmetries)

        # The diagonal symmetries, the particle number first, and how much the
        # annihilator of each mode lowers each, or None if the sectors it
        # reaches do not have one value of it
        self._diagonal = [N, *conserved]
        self._shifts = [self._shift(Q) for Q in self._diagonal]

        # Built once: the bases of the sectors, the annihilators from them,
        # and the matrices of h_int in them
        self._bases: dict[_Key, Basis] = {}
        self._ladders: dict[tuple[_Key, bool], list[_Ladder] | None] = {}
        self._h_int_matrices: dict[_Key, Any] = {}

        #: float : Lowest energy of the impurity problem, set by :meth:`solve`.
        self.gs_energy: float

        #: numpy.ndarray : Weights of the states in the expectation values, of
        #: every rank, set by :meth:`solve`.
        self.weights: NDArray[np.float64]

        #: list of tuple : The states of this rank that the expectation values
        #: average over, as ``(basis, states, weights)`` with the states as
        #: columns in the basis, set by :meth:`solve`.
        self.ensemble: list[tuple[Basis, NDArray[np.complex128], NDArray[np.float64]]]

        #: float : Entropy ``-sum(weights * log(weights))`` of the states of
        #: the impurity problem, set by :meth:`solve`. It is zero for the
        #: ground state.
        self.entropy: float

        #: fockit.algebra.OpSum : Impurity Hamiltonian. It is the sum of
        #: :attr:`h0_loc`, :attr:`h_int`, :attr:`h_hybr`, and :attr:`h_bath`.
        self.h_imp: OpSum = zero()

        #: fockit.algebra.OpSum : Single-particle quadratic couplings of
        #: c-electron terms in :attr:`h_imp`.
        self.h0_loc: OpSum = zero()

        #: fockit.algebra.OpSum : Bath terms in :attr:`h_imp`.
        self.h_bath: OpSum = zero()

        #: fockit.algebra.OpSum : Hybridization terms in :attr:`h_imp`.
        self.h_hybr: OpSum = zero()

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

    def set_h0_loc(self, h0_loc_matrix: BlockMatrixLike) -> None:
        """
        Set the single-particle quadratic couplings of the physical orbitals in the impurity Hamiltonian.

        Parameters
        ----------
        h0_loc_matrix : risb.types.BlockMatrixLike
            Quadratic terms as a matrix. Each key in dictionary must follow
            :attr:`gf_struct`.

        """
        self.h0_loc = zero()
        for bl, bl_size in self.gf_struct:
            self.h0_loc += _bilinear(
                [cdag(bl, i) for i in range(bl_size)],
                h0_loc_matrix[bl],
                [c(bl, i) for i in range(bl_size)],
            )

    def set_h_int(self, h_int: OpSum) -> None:
        """
        Set the interaction terms of the physical orbitals in the impurity Hamiltonian.

        Parameters
        ----------
        h_int : fockit.algebra.OpSum
            Interaction Hamiltonian of the physical orbitals.

        """
        self.h_int = h_int
        self._h_int_matrices = {}

    def set_h_bath(self, Lambda_c: BlockMatrixLike) -> None:
        """
        Set the bath terms in the impurity Hamiltonian.

        Parameters
        ----------
        Lambda_c : risb.types.BlockMatrixLike
            Bath coupling. Each key in dictionary must follow
            :attr:`gf_struct`.

        """
        self.h_bath = zero()
        for (bl, _), (bl_bath, n_bath) in zip(
            self.gf_struct, self.gf_struct_bath, strict=True
        ):
            self.h_bath += _bilinear(
                [c(bl_bath, a) for a in range(n_bath)],
                Lambda_c[bl],
                [cdag(bl_bath, a) for a in range(n_bath)],
            )

    def set_h_hybr(self, D: BlockMatrixLike) -> None:
        """
        Set the hybridization terms in the impurity Hamiltonian.

        Parameters
        ----------
        D : risb.types.BlockMatrixLike
            Hybridization coupling, indexed as ``D[bl][a, alpha]`` with ``a`` a
            bath orbital and ``alpha`` a physical orbital. The term is
            ``sum D[bl][a, alpha] c^dag(bl, alpha) c(bath, a) + h.c.``. Each key
            in dictionary must follow :attr:`gf_struct`.

        """
        self.h_hybr = zero()
        for (bl, bl_size), (bl_bath, n_bath) in zip(
            self.gf_struct, self.gf_struct_bath, strict=True
        ):
            tmp = _bilinear(
                [cdag(bl, alpha) for alpha in range(bl_size)],
                np.asarray(D[bl]).T,
                [c(bl_bath, a) for a in range(n_bath)],
            )
            self.h_hybr += tmp + hc(tmp)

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
            Hybridization coupling. Each key in dictionary must follow
            :attr:`gf_struct`.
        h0_loc_matrix : risb.types.BlockMatrixLike, optional
            Single-particle quadratic couplings of the c-electrons. Each key
            in dictionary must follow :attr:`gf_struct`.
        mu : float, optional
            Chemical potential, subtracted as ``mu * n`` on the physical and
            bath orbitals.

        """
        if h0_loc_matrix is not None:
            self.set_h0_loc(h0_loc_matrix)
        self.set_h_bath(Lambda_c)
        self.set_h_hybr(D)
        self.h_imp = self.h0_loc + self.h_int + self.h_bath + self.h_hybr
        if mu is not None:
            self.h_imp -= mu * self._N

    def _emit(self, event: str, **fields: object) -> None:
        if self.diagnostics is not None:
            self.diagnostics.emit(
                event, rank=self.comm.rank, size=self.comm.size, **fields
            )

    def _stage(self, name: str, **fields: object) -> AbstractContextManager[None]:
        observer = (
            None
            if self.diagnostics is None
            else FockitContext(self.diagnostics, self.comm.rank, self.comm.size)
        )
        return stage(observer, name, **fields)

    def _eigensolver_report(self, key: _Key) -> Callable[..., None] | None:
        return None if self.diagnostics is None else partial(self._emit, sector=key)

    def solve(self) -> None:
        """
        Solve the impurity problem.

        Sets the density matrices :attr:`rho_f`, :attr:`rho_cf`, and
        :attr:`rho_c` of every block.

        Raises
        ------
        ValueError
            If :attr:`h_imp` is not Hermitian, or does not have the symmetries
            of the basis.

        """
        with self._stage("solve", solver=type(self).__name__):
            for Q in self._diagonal[1:]:
                terms = normal_order(commutator(self.h_imp, Q)).terms.values()
                if any(abs(complex(coeff)) > 1e-10 for coeff in terms):
                    msg = "h_imp does not conserve a diagonal symmetry."
                    raise ValueError(msg)
            with self._stage("states"):
                keys = self._find_states()
            self.entropy = get_entropy_impurity(self.weights)

            # <c_i^dag c_j> of every pair of modes, as the sum over the sectors
            # c_j reaches of (c_i psi)^dag (c_j psi)
            with self._stage("density_matrices"):
                G = np.zeros((len(self._modes), len(self._modes)), dtype=complex)
                for key, (_, states, weights) in zip(keys, self.ensemble, strict=True):
                    scaled = states * np.sqrt(weights)
                    annihilators = self._annihilators_of(key)
                    assert annihilators is not None
                    for modes, matrices in annihilators:
                        A = np.stack([(C @ scaled).ravel() for C in matrices])
                        G[np.ix_(modes, modes)] += A.conj() @ A.T
                G = self.comm.allreduce(G)

                for (bl, bl_size), (bl_bath, n_bath) in zip(
                    self.gf_struct, self.gf_struct_bath, strict=True
                ):
                    cs = [self._index[(bl, alpha)] for alpha in range(bl_size)]
                    fs = [self._index[(bl_bath, a)] for a in range(n_bath)]
                    self.hole_rho_f[bl] = G[np.ix_(fs, fs)]
                    self.rho_f[bl] = np.eye(n_bath) - self.hole_rho_f[bl]
                    self.rho_cf[bl] = G[np.ix_(cs, fs)]
                    self.rho_c[bl] = G[np.ix_(cs, cs)]

            self._emit(
                "solve.result",
                lowest_energy=self.gs_energy,
                states=len(self.weights),
                entropy=self.entropy,
            )

    @abstractmethod
    def _find_states(self) -> list[_Key]:
        """Set gs_energy, weights and ensemble, and return the sector of each entry of ensemble."""

    def _shift(self, Q: OpSum) -> NDArray[np.float64] | None:
        # q_j with [Q, c_j] = -q_j c_j, if Q is a sum of number operators that
        # the permutation and on-site symmetries keep
        T, _, rest = _one_body(Q, self._index)
        if rest.terms or np.any(T - np.diag(np.diag(T))):
            return None
        if self._permutation or self._onsite:
            try:
                phases = symmetry_phases(Q, self._permutation, self._onsite)
            except ValueError:
                return None
            if not np.allclose(phases, 1):
                return None
        return np.diag(T).real

    def _basis(self, key: _Key) -> Basis:
        if key not in self._bases:
            with self._stage("basis", sector=key):
                values, eigenvalues = key
                n_permutation = len(self._permutation)
                permutation, onsite = [], []
                if eigenvalues is not None:
                    permutation = [
                        (m, e)
                        for (m, _), e in zip(
                            self._permutation, eigenvalues[:n_permutation], strict=True
                        )
                    ]
                    onsite = [
                        (f, e)
                        for (f, _), e in zip(
                            self._onsite, eigenvalues[n_permutation:], strict=True
                        )
                    ]
                diagonal = {
                    Q: v
                    for Q, v in zip(self._diagonal, values, strict=True)
                    if v is not None
                }
                self._bases[key] = build_basis(
                    {FermionSpace(): self._modes},
                    diagonal_symmetries=diagonal,
                    permutation_symmetries=permutation,
                    onsite_symmetries=onsite,
                )
            self._emit("basis.built", sector=key, dimension=self._bases[key].dim)
        else:
            self._emit("cache.hit", item="basis", sector=key)
        return self._bases[key]

    def _annihilators_of(self, key: _Key) -> list[_Annihilators] | None:
        # The matrices of the annihilators of the modes from the sector into
        # each sector they reach, or None if the permutation and on-site
        # symmetries do not keep the particle number, or do not split them
        # into parts that reach one sector each
        ladders = self._ladders_of(key, create=False)
        if ladders is None:
            return None
        return [(modes, matrices) for _, modes, matrices in ladders]

    def _ladders_of(self, key: _Key, create: bool) -> list[_Ladder] | None:
        # The matrices of the annihilators (creators) of the modes from the
        # sector into each sector they reach, with that sector, or None as in
        # _annihilators_of
        if (key, create) not in self._ladders:
            name = "creators" if create else "annihilators"
            with self._stage(name, sector=key):
                values, eigenvalues = key
                if eigenvalues is not None and self._shifts[0] is None:
                    self._emit(
                        f"{name}.unavailable", sector=key, reason="particle_number"
                    )
                    self._ladders[key, create] = None
                    return None
                source = self._basis(key)
                sign = 1 if create else -1
                reached: dict[_Key, _Annihilators] = {}
                for j, mode in enumerate(self._modes):
                    target_values = tuple(
                        None
                        if v is None or shift is None
                        else round(v + sign * shift[j], 8)
                        for v, shift in zip(values, self._shifts, strict=True)
                    )
                    op = cdag(*mode) if create else c(*mode)
                    parts: dict[tuple[complex, ...] | None, OpSum] = {None: op}
                    if eigenvalues is not None:
                        try:
                            parts = dict(symmetry_components(op, source).items())
                        except ValueError:
                            self._emit(
                                f"{name}.unavailable",
                                sector=key,
                                reason="symmetry_components",
                            )
                            self._ladders[key, create] = None
                            return None
                    for target_eigenvalues, part in parts.items():
                        target = (target_values, target_eigenvalues)
                        # A sector with no states is not reached
                        if self._basis(target).dim == 0:
                            continue
                        modes, matrices = reached.setdefault(target, ([], []))
                        modes.append(j)
                        matrices.append(
                            to_matrix(part, self._basis(target), source=source).tocsr()
                        )
                self._ladders[key, create] = [
                    (target, modes, matrices)
                    for target, (modes, matrices) in reached.items()
                ]
        else:
            self._emit(
                "cache.hit", item="creators" if create else "annihilators", sector=key
            )
        return self._ladders[key, create]

    def _hamiltonian(
        self, key: _Key, T: NDArray[np.inexact], const: float, rest: OpSum
    ) -> Any:
        # h_int + const + sum_ij T_ij c_i^dag c_j + rest in the sector, with
        # the one-body terms from the annihilators if it has them
        with self._stage("hamiltonian", sector=key):
            basis = self._basis(key)
            annihilators = self._annihilators_of(key)
            if annihilators is None:
                self._emit("hamiltonian.direct", sector=key)
                H = _hermitian_matrix(self.h_imp, basis)
                self._emit(
                    "hamiltonian.built", sector=key, dimension=basis.dim, nonzeros=H.nnz
                )
                return H
            if key not in self._h_int_matrices:
                with self._stage("interaction", sector=key):
                    self._h_int_matrices[key] = _hermitian_matrix(self.h_int, basis)
            else:
                self._emit("cache.hit", item="interaction", sector=key)
            H = self._h_int_matrices[key] + const * sp.identity(basis.dim, format="csr")
            if rest.terms:
                H = H + _hermitian_matrix(rest, basis)
            for modes, matrices in annihilators:
                block = T[np.ix_(modes, modes)]
                for a, C in enumerate(matrices):
                    nonzero = np.flatnonzero(block[a])
                    if len(nonzero):
                        Y = sum(block[a, b] * matrices[b] for b in nonzero)
                        H = H + C.conj().T @ Y
            H = H.tocsr()
            self._emit(
                "hamiltonian.built", sector=key, dimension=basis.dim, nonzeros=H.nnz
            )
            return H

    def get_rho_f(self, bl: str) -> NDArray[np.inexact]:
        """
        Return f-electron density matrix.

        Parameters
        ----------
        bl : str
            Which block in :attr:`gf_struct` to return.

        Returns
        -------
        numpy.ndarray
            The f-electron density matrix :attr:`rho_f` from the impurity problem.

        """
        return self.rho_f[bl]

    def get_rho_c(self, bl: str) -> NDArray[np.inexact]:
        """
        Return c-electron density matrix.

        Parameters
        ----------
        bl : str
            Which block in :attr:`gf_struct` to return.

        Returns
        -------
        numpy.ndarray
            The c-electron density matrix :attr:`rho_c` from the impurity problem.

        """
        return self.rho_c[bl]

    def get_rho_cf(self, bl: str) -> NDArray[np.inexact]:
        """
        Return the cf hybridization (off-diagonal) density matrix.

        Parameters
        ----------
        bl : str
            Which block in :attr:`gf_struct` to return.

        Returns
        -------
        numpy.ndarray
            The c,f-electron hybridization density matrix :attr:`rho_cf` from
            the impurity problem.

        """
        return self.rho_cf[bl]

    def overlap(self, Op: OpSum, force_real: bool = True) -> float | complex:
        """
        Calculate the expectation value of an operator in the states of the impurity problem.

        Parameters
        ----------
        Op : fockit.algebra.OpSum
            Operator to take expectation of. The bath modes are
            ``("bath_" + block, index)``.
        force_real : bool, optional
            Whether the result should be real or complex.

        Returns
        -------
        float or complex
            Expectation value.

        """
        res = 0j
        for basis, states, weights in self.ensemble:
            # The parts of Op that leave the sector have no expectation value
            part = Op
            if len(basis.group) > 1 or basis.onsite_symmetries:
                eigenvalues = [
                    e
                    for _, e in (
                        *basis.permutation_symmetries,
                        *basis.onsite_symmetries,
                    )
                ]
                part = zero()
                for key, piece in symmetry_components(Op, basis).items():
                    if np.allclose(key, eigenvalues):
                        part = piece
            Op_matrix = to_matrix(part, basis)
            res += complex(
                sum(
                    weight * expectation(Op_matrix, state)
                    for weight, state in zip(weights, states.T, strict=True)
                )
            )
        res = complex(self.comm.allreduce(res))
        if force_real:
            return res.real
        return res


class FockitImpuritySolver(_FockitBase, ZeroTemperatureImpuritySolver):
    """
    Impurity solver using exact diagonalization from fockit.

    Parameters
    ----------
    h_int : fockit.algebra.OpSum
        Interaction Hamiltonian of the physical orbitals. Its modes are
        ``(block, index)``, e.g. ``nc("up", 0) * nc("dn", 0)``.
    gf_struct : risb.types.GfStruct
        Structure of the matrices. It must be a
        list of pairs, each containing the name of the
        matrix block as a string and the size of that block.
        For example: ``[ ('up', 3), ('down', 3) ]``.
    eigensolver : {"eigsh", "eigh"}, optional
        Find the ground state with :func:`scipy.sparse.linalg.eigsh` or with
        :func:`scipy.linalg.eigh` on the dense matrix. Default is ``"eigsh"``.
    eigensolver_options : mapping, optional
        Keyword arguments passed to ``eigensolver``, e.g. ``{"ncv": 60}``.
    diagonal_symmetries : mapping, optional
        Passed to ``fockit.hilbert.build_basis``, e.g. ``{Sz: 0}``. The
        half-filled particle number is always added. Modes of the bath orbitals
        are ``("bath_" + block, index)``.
    permutation_symmetries : sequence, optional
        Passed to ``fockit.hilbert.build_basis``.
    onsite_symmetries : sequence, optional
        Passed to ``fockit.hilbert.build_basis``.
    degenerate : {"ignore", "warn"}, optional
        With ``"warn"``, find two states and warn if their energies are within
        ``degenerate_tol``. Default is ``"ignore"``.
    degenerate_tol : float, optional
        Energy difference below which the ground state is degenerate.
    beta : float, optional
        Inverse temperature of the impurity problem. With the default ``None``
        the density matrices are from its ground state. With a float they are
        averages over the eigenstates of the half-filled sector with Boltzmann
        weights, dropping states with a weight below ``1e-14`` relative to the
        ground state. It is a convergence aid for the zero-temperature
        solution. A sector of at most 2000 states is diagonalized as a dense
        matrix.
    bath_size : mapping, optional
        Number of bath orbitals of each block, ``B`` times its size for ghost
        RISB with ``B`` quasiparticle orbitals per orbital, e.g.,
        ``{"up": 3, "dn": 3}`` for ``B = 3`` and one orbital per spin. Blocks
        that are not given have as many bath orbitals as physical orbitals
        (``B = 1``). The total number of physical and bath orbitals must be
        even.
    diagnostics : risb.diagnostics.FockitObserver, optional
        Use :class:`~risb.diagnostics.FockitDiagnostics` for progress reports.

    """

    def __init__(
        self,
        h_int: OpSum,
        gf_struct: GfStruct,
        eigensolver: Literal["eigsh", "eigh"] = "eigsh",
        eigensolver_options: Mapping[str, Any] | None = None,
        diagonal_symmetries: Mapping[OpSum, complex] | None = None,
        permutation_symmetries: Sequence[PermutationSymmetry] = (),
        onsite_symmetries: Sequence[OnsiteSymmetry] = (),
        degenerate: Literal["ignore", "warn"] = "ignore",
        degenerate_tol: float = 1e-8,
        beta: float | None = None,
        *,
        bath_size: Mapping[str, int] | None = None,
        diagnostics: FockitObserver | None = None,
    ) -> None:
        if eigensolver not in ("eigsh", "eigh"):
            msg = f"Unknown eigensolver {eigensolver!r}."
            raise ValueError(msg)
        if degenerate not in ("ignore", "warn"):
            msg = f"Unknown degenerate {degenerate!r}."
            raise ValueError(msg)
        super().__init__(
            h_int,
            gf_struct,
            list(diagonal_symmetries or {}),
            bath_size,
            permutation_symmetries,
            onsite_symmetries,
            diagnostics=diagnostics,
        )

        #: str : Method that finds the ground state.
        self.eigensolver = eigensolver

        #: dict : Keyword arguments passed to :attr:`eigensolver`.
        self.eigensolver_options = dict(eigensolver_options or {})

        #: dict : Diagonal symmetries of the basis, without the particle number.
        self.diagonal_symmetries = dict(diagonal_symmetries or {})

        #: str : What to do when the ground state is degenerate.
        self.degenerate = degenerate

        #: float : Energy difference below which the ground state is degenerate.
        self.degenerate_tol = degenerate_tol

        #: float or None : Inverse temperature of the impurity problem, or
        #: ``None`` for its ground state.
        self.beta = beta

        values = (len(self._modes) // 2, *self.diagonal_symmetries.values())
        eigenvalues = [e for _, e in (*permutation_symmetries, *onsite_symmetries)]
        self._key: _Key = (
            tuple(round(float(np.real(v)), 8) for v in values),
            tuple(complex(e) for e in eigenvalues) if eigenvalues else None,
        )

        # The states are found in the sector of _key. If its symmetries do not
        # split the annihilators into parts that reach one sector each, they
        # are written in the sector without the permutation and on-site
        # symmetries
        self._states_key = self._key
        if self._annihilators_of(self._key) is None:
            self._states_key = (self._key[0], None)

        #: fockit.hilbert.Basis : Half-filled particle sector of the impurity
        #: problem that the states are in, restricted by the symmetries.
        self.basis: Basis = self._basis(self._states_key)

        #: numpy.ndarray : Ground state of the impurity problem in
        #: :attr:`basis`, set by :meth:`solve`.
        self.gs_vector: NDArray[np.complex128]

        #: numpy.ndarray : Eigenstates of the impurity problem in :attr:`basis`
        #: that the expectation values average over, as columns, set by
        #: :meth:`solve`.
        self.states: NDArray[np.complex128]

        #: numpy.ndarray : Energies of :attr:`states`, set by :meth:`solve`.
        self.energies: NDArray[np.float64]

        #: risb.types.BlockMatrix : ``<f_a (E - H) f_b^dag>`` of each block,
        #: averaged over :attr:`states`, set by :meth:`solve`.
        self.particle_energy_f: BlockMatrix = {}

        #: risb.types.BlockMatrix : ``<f_b^dag (H - E) f_a>`` of each block,
        #: averaged over :attr:`states`, set by :meth:`solve`.
        self.hole_energy_f: BlockMatrix = {}

        self._charge_response: NDArray[np.inexact] | None = None

    @override
    def solve(self) -> None:
        """
        Solve for the groundstate in the half-filled number sector of the impurity problem.

        With :attr:`beta` set, also find the low-lying eigenstates for the
        averages with Boltzmann weights. Sets the density matrices
        :attr:`rho_f`, :attr:`rho_cf`, :attr:`rho_c` and :attr:`hole_rho_f`,
        and :attr:`particle_energy_f` and :attr:`hole_energy_f`, of every
        block.

        Raises
        ------
        ValueError
            If :attr:`h_imp` is not Hermitian, or does not have the symmetries
            of the basis.

        Warns
        -----
        RuntimeWarning
            If :attr:`degenerate` is ``"warn"`` and the ground state is
            degenerate.

        """
        self._charge_response = None
        super().solve()
        with self._stage("energy_matrices"):
            self._set_energy_matrices()

    @override
    def get_hole_rho_f(self, bl: str) -> NDArray[np.inexact]:
        return self.hole_rho_f[bl]

    @override
    def get_particle_energy_f(self, bl: str) -> NDArray[np.inexact]:
        return self.particle_energy_f[bl]

    @override
    def get_hole_energy_f(self, bl: str) -> NDArray[np.inexact]:
        return self.hole_energy_f[bl]

    def charge_response(self) -> NDArray[np.inexact]:
        r"""
        Return the charge response of the ground state of the last solve.

        It is :math:`(H - E_0)^{-1} Q N_c |0\rangle`, with
        :math:`Q = 1 - |0\rangle\langle 0|`, the first-order change of the
        ground state :math:`|0\rangle` when :math:`-\delta\mu N_c` is added to
        the impurity Hamiltonian :math:`H`. It is found once after each
        :meth:`solve`.

        Returns
        -------
        numpy.ndarray
            In :attr:`basis`.

        """
        if self._charge_response is None:
            ground = self.gs_vector
            A = to_matrix(self.h_imp, self.basis) - self.gs_energy * sp.identity(
                self.basis.dim, format="csr"
            )
            b = to_matrix(_n_c(self), self.basis) @ ground
            b = b - ground * np.vdot(ground, b)
            # In a basis of symmetric combinations the matrices need not be symmetric
            x, _ = gmres(
                A,
                b,
                rtol=1e-12,
                atol=1e-12,
                restart=min(self.basis.dim, 200),
                maxiter=100,
            )
            self._charge_response = x - ground * np.vdot(ground, x)
        return self._charge_response

    def _set_energy_matrices(self) -> None:
        # <f_a (E - H) f_b^dag> and <f_b^dag (H - E) f_a>, from the states
        # f^dag psi and f psi in the sectors one electron up and down, with
        # (H - E) applied to them, so that a small weight there is not found
        # as a difference of large numbers
        T, const, rest = _one_body(self.h_imp - self.h_int, self._index)
        n_modes = len(self._modes)
        particle = np.zeros((n_modes, n_modes), dtype=complex)
        hole = np.zeros((n_modes, n_modes), dtype=complex)
        for create, result in ((True, particle), (False, hole)):
            ladders = self._ladders_of(self._states_key, create)
            assert ladders is not None
            for target, modes, matrices in ladders:
                H = self._hamiltonian(target, T, const, rest)
                for psi, weight, energy in zip(
                    self.states.T, self.weights, self.energies, strict=True
                ):
                    A = np.stack([C @ psi for C in matrices])
                    X = H @ A.T - energy * A.T
                    # [a, b] is <psi| f_a (E - H) f_b^dag |psi> for the
                    # creators and <psi| f_b^dag (H - E) f_a |psi> for the
                    # annihilators
                    block = -(A.conj() @ X) if create else (A.conj() @ X).T
                    result[np.ix_(modes, modes)] += weight * block
        for (bl, _), (bl_bath, n_bath) in zip(
            self.gf_struct, self.gf_struct_bath, strict=True
        ):
            fs = [self._index[(bl_bath, a)] for a in range(n_bath)]
            self.particle_energy_f[bl] = particle[np.ix_(fs, fs)]
            self.hole_energy_f[bl] = hole[np.ix_(fs, fs)]

    @override
    def _find_states(self) -> list[_Key]:
        self._emit(
            "configuration",
            sector=self._key,
            eigensolver=self.eigensolver,
            beta=self.beta,
            degenerate=self.degenerate,
        )
        if self._permutation or self._onsite:
            try:
                phases = symmetry_phases(self.h_imp, self._permutation, self._onsite)
            except ValueError:
                phases = [np.nan]
            if not np.allclose(phases, 1):
                msg = (
                    "h_imp does not have the permutation and onsite symmetries. "
                    "They act on the bath orbitals in a fixed basis, so a rotation "
                    "of the quasiparticles, e.g., a gauge_fix of the lattice "
                    "solver, can break them."
                )
                raise ValueError(msg)
        H = self._hamiltonian(
            self._key, *_one_body(self.h_imp - self.h_int, self._index)
        )
        with self._stage("diagonalization", sector=self._key):
            energies, states = _lowest_states(
                H,
                self.beta,
                2 if self.degenerate == "warn" else 1,
                self.eigensolver,
                self.eigensolver_options,
                diagnostics=self._eigensolver_report(self._key),
            )
        if (
            self.degenerate == "warn"
            and len(energies) > 1
            and energies[1] - energies[0] < self.degenerate_tol
        ):
            msg = (
                "The ground state of h_imp is degenerate (E1 - E0 = "
                f"{energies[1] - energies[0]:.1e}). The density matrices are from "
                "one state in the degenerate subspace."
            )
            warnings.warn(msg, RuntimeWarning, stacklevel=4)

        if self.beta is None:
            states = states[:, :1]
            self.weights = np.ones(1)
            self.energies = np.asarray(energies[:1], dtype=float)
        else:
            weights = _weight(energies, self.beta, energies[0])
            keep = weights > _WEIGHT_TOL
            states = states[:, keep]
            self.weights = weights[keep] / np.sum(weights[keep])
            self.energies = np.asarray(energies, dtype=float)[keep]
        if self._states_key != self._key:
            self._emit("states.expanded", source=self._key, target=self._states_key)
            states = np.column_stack(
                [expand_state(v, self._basis(self._key), self.basis) for v in states.T]
            )
        self.states = np.asarray(states, dtype=complex)
        self.gs_energy = float(energies[0])
        self.ensemble = [(self.basis, self.states, self.weights)]
        self.gs_vector = self.states[:, 0]
        self._emit(
            "ground_state.summary",
            sector=self._key,
            energy=self.gs_energy,
            states=len(self.weights),
        )
        if self.diagnostics is not None and len(energies) > 1:
            self._emit("spectrum.gap", gap=float(energies[1] - energies[0]))
        return [self._states_key]


class FockitThermalImpuritySolver(_FockitBase, ThermalImpuritySolver):
    """
    Grand-canonical impurity solver at finite temperature using exact diagonalization from fockit.

    The density matrices are thermal averages over every particle number of
    the impurity problem, with the chemical potential of :meth:`set_h_imp`, as
    :class:`risb.ThermalLatticeSolver` needs.

    Parameters
    ----------
    h_int : fockit.algebra.OpSum
        Interaction Hamiltonian of the physical orbitals. Its modes are
        ``(block, index)``, e.g. ``nc("up", 0) * nc("dn", 0)``.
    gf_struct : risb.types.GfStruct
        Structure of the matrices. It must be a
        list of pairs, each containing the name of the
        matrix block as a string and the size of that block.
        For example: ``[ ('up', 3), ('down', 3) ]``.
    beta : float
        Inverse temperature of the impurity problem.
    eigensolver : {"eigsh", "eigh"}, optional
        Find the states with :func:`scipy.sparse.linalg.eigsh` or with
        :func:`scipy.linalg.eigh` on the dense matrix. Default is ``"eigsh"``.
        A block of at most 2000 states is always diagonalized as a dense
        matrix.
    eigensolver_options : mapping, optional
        Keyword arguments passed to ``eigensolver``, e.g. ``{"ncv": 60}``.
    diagonal_symmetries : sequence, optional
        Sums of number operators that commute with the impurity Hamiltonian,
        e.g. ``[Sz]``. They split the Hamiltonian into blocks, and every block
        is in the average. Modes of the bath orbitals are
        ``("bath_" + block, index)``.
    permutation_symmetries : sequence, optional
        Mode relabellings that commute with the impurity Hamiltonian, as the
        maps of ``fockit.hilbert.build_basis`` without eigenvalues, e.g.
        ``[layer_swap]``. They split the blocks further, and every eigenvalue
        is in the average.
    onsite_symmetries : sequence, optional
        Products of single-mode operators that commute with the impurity
        Hamiltonian, as the factors of ``fockit.hilbert.build_basis`` without
        eigenvalues.
    method : {"lowest", "lowest-scan"}, optional
        The particle numbers in the average. ``"lowest"`` (the default) takes
        those within ``delta`` of half filling, as ``"lowest"`` of
        :class:`risb.impurity_solvers.Block2ThermalImpuritySolver`.
        ``"lowest-scan"`` takes them from half filling outwards, until the
        lowest state of each of the two at the ends has ``beta * (E - E0) >
        eta``. Both keep the states with ``beta * (E - E0) <= eta`` above the
        lowest energy ``E0``.
    eta : float, optional
        Largest ``beta * (E - E0)`` of a state. Default is 8.
    delta : int, optional
        Largest difference of the particle number from half filling of a
        sector in ``"lowest"``. Default is 2.
    bath_size : mapping, optional
        Number of bath orbitals of each block, ``B`` times its size for ghost
        RISB with ``B`` quasiparticle orbitals per orbital, e.g.,
        ``{"up": 3, "dn": 3}`` for ``B = 3`` and one orbital per spin. Blocks
        that are not given have as many bath orbitals as physical orbitals
        (``B = 1``). The total number of physical and bath orbitals must be
        even.
    comm : risb.helpers_mpi.Comm, optional
        MPI communicator, e.g. ``mpi4py.MPI.COMM_WORLD``, whose ranks solve
        the sectors in parallel. Every rank must call :meth:`solve` and
        :meth:`overlap`. Default is a single process.
    diagnostics : risb.diagnostics.FockitObserver, optional
        Use :class:`~risb.diagnostics.FockitThermalDiagnostics` for progress reports.

    Raises
    ------
    ValueError
        If a diagonal symmetry is not a sum of number operators, if a
        permutation or onsite symmetry changes a diagonal symmetry or the
        particle number, or if the permutation and onsite symmetries do not
        commute with each other, or if ``method`` is unknown.

    """

    def __init__(
        self,
        h_int: OpSum,
        gf_struct: GfStruct,
        beta: float,
        eigensolver: Literal["eigsh", "eigh"] = "eigsh",
        eigensolver_options: Mapping[str, Any] | None = None,
        diagonal_symmetries: Sequence[OpSum] = (),
        permutation_symmetries: Sequence[Mapping[Any, Any]] = (),
        onsite_symmetries: Sequence[Sequence[OpSum]] = (),
        method: Literal["lowest", "lowest-scan"] = "lowest",
        eta: float = 8.0,
        delta: int = 2,
        *,
        bath_size: Mapping[str, int] | None = None,
        comm: Comm | None = None,
        diagnostics: FockitObserver | None = None,
    ) -> None:
        if eigensolver not in ("eigsh", "eigh"):
            msg = f"Unknown eigensolver {eigensolver!r}."
            raise ValueError(msg)
        if method not in ("lowest", "lowest-scan"):
            msg = 'method must be "lowest" or "lowest-scan".'
            raise ValueError(msg)
        super().__init__(
            h_int,
            gf_struct,
            diagonal_symmetries,
            bath_size,
            [(m, 1) for m in permutation_symmetries],
            [(f, 1) for f in onsite_symmetries],
            comm,
            diagnostics=diagnostics,
        )
        if any(shift is None for shift in self._shifts):
            msg = (
                "Each diagonal symmetry must be a sum of number operators, like "
                "Sz, and the permutation and onsite symmetries must not change it "
                "or the particle number. Use one or the other, e.g., Sz or the "
                "spin swap."
            )
            raise ValueError(msg)

        #: float : Inverse temperature of the impurity problem.
        self.beta = beta

        #: str : Method that finds the states.
        self.eigensolver = eigensolver

        #: dict : Keyword arguments passed to :attr:`eigensolver`.
        self.eigensolver_options = dict(eigensolver_options or {})

        #: str : How the particle numbers in the average are chosen.
        self.method = method

        #: float : Largest ``beta * (E - E0)`` of a state.
        self.eta = eta

        #: int : Largest difference of the particle number from half filling
        #: of a sector in ``"lowest"``.
        self.delta = delta

        #: list : Operators that split the Hamiltonian into blocks.
        self.diagonal_symmetries = list(diagonal_symmetries)

        #: float : ``-log(sum(exp(-beta * E))) / beta`` over the states, set by
        #: :meth:`solve`.
        self.grand_potential: float

        # The number of states with each set of values of the diagonal
        # symmetries, adding the modes one at a time
        with self._stage("sectors"):
            vacuum = tuple(round(_constant(Q).real, 8) for Q in self._diagonal)
            self._counts: dict[tuple[float | None, ...], int] = {vacuum: 1}
            for j in range(len(self._modes)):
                counts = dict(self._counts)
                for vs, count in self._counts.items():
                    vs_j = self._raised(vs, j)
                    counts[vs_j] = counts.get(vs_j, 0) + count
                self._counts = counts

            # How the parts of the creation operator of each mode change the
            # eigenvalues of the permutation and onsite symmetries
            self._phases: list[list[tuple[complex, ...]]] = [[] for _ in self._modes]
            eigenvalues: tuple[complex, ...] | None = None
            if self._permutation or self._onsite:
                reference = self._basis(
                    (vacuum, (1,) * len(self._permutation + self._onsite))
                )
                for j, mode in enumerate(self._modes):
                    try:
                        self._phases[j] = list(
                            symmetry_components(cdag(*mode), reference)
                        )
                    except ValueError:
                        msg = "The permutation and onsite symmetries must commute with each other."
                        raise ValueError(msg) from None
                eigenvalues = tuple(
                    [1] * len(self._permutation)
                    + [
                        np.prod([_constant(f) for f in factors])
                        for factors, _ in self._onsite
                    ]
                )

            # Every sector, from the vacuum: each state is a product of creation
            # operators on it, so the sectors their parts reach are all of them
            found: set[_Key] = {(vacuum, eigenvalues)}
            frontier = list(found)
            while frontier:
                vs, eigs = frontier.pop()
                for j in range(len(self._modes)):
                    targets: list[_Key] = [(self._raised(vs, j), None)]
                    if eigs is not None:
                        targets = [
                            (
                                self._raised(vs, j),
                                _rounded(
                                    [a * b for a, b in zip(eigs, phase, strict=True)]
                                ),
                            )
                            for phase in self._phases[j]
                        ]
                    for target in targets:
                        if target[0] in self._counts and target not in found:
                            found.add(target)
                            frontier.append(target)
            self._sectors: dict[int, list[_Key]] = {}
            for key in sorted(found, key=str):
                n = key[0][0]
                assert n is not None  # every sector has a particle number
                self._sectors.setdefault(round(n), []).append(key)

    def _raised(self, values: tuple[float | None, ...], j: int) -> tuple[float, ...]:
        # The values of the diagonal symmetries after adding a particle in mode j
        return tuple(
            round(v + shift[j], 8)
            for v, shift in zip(values, self._shifts, strict=True)
            if v is not None and shift is not None
        )

    @override
    def solve(self) -> None:
        """
        Solve for the thermal state of the impurity problem.

        Sets the density matrices :attr:`rho_f`, :attr:`rho_cf`, and
        :attr:`rho_c` of every block, and :attr:`grand_potential`.

        Raises
        ------
        ValueError
            If :attr:`h_imp` is not Hermitian, or does not have the symmetries
            of the basis.

        Warns
        -----
        RuntimeWarning
            With ``"lowest"``, if the sectors ``delta`` particles from half
            filling have states with ``beta * (E - E0) <= eta``, and with
            either method, if the states found with ``beta * (E - E0) > eta``
            have a weight above ``1e-4``.

        """
        super().solve()

    @override
    def _find_states(self) -> list[_Key]:
        # The lowest energy of every sector of the particle numbers of the
        # method, and then the states with beta (E - E0) <= eta of the sectors
        # with one. A rank keeps the sectors it solves
        self._emit(
            "configuration",
            eigensolver=self.eigensolver,
            beta=self.beta,
            method=self.method,
            eta=self.eta,
            delta=self.delta,
        )
        one_body = _one_body(self.h_imp - self.h_int, self._index)
        window = self.eta / self.beta
        half = len(self._modes) // 2
        keys: list[_Key] = []
        lowest: dict[int, float] = {}
        hamiltonians: dict[_Key, Any] = {}
        if self.method == "lowest":
            numbers = [
                n
                for n in range(half - self.delta, half + self.delta + 1)
                if n in self._sectors
            ]
        else:
            numbers = [n for n in (half - 1, half, half + 1) if n in self._sectors]
        number_of = {key: n for n, ks in self._sectors.items() for key in ks}
        lowest_n: dict[int, float] = {}
        while numbers:
            self._emit("scan.extended", particles=numbers, energy_window=window)
            lowest |= self._lowest_energies(numbers, keys, hamiltonians, one_body)
            for i, key in enumerate(keys):
                n = number_of[key]
                lowest_n[n] = min(lowest_n.get(n, np.inf), lowest[i])
            numbers = []
            if self.method == "lowest-scan":
                # The next particle number past each end with a state in the
                # window
                e0 = min(lowest_n.values())
                numbers = [
                    n + step
                    for n, step in ((min(lowest_n), -1), (max(lowest_n), 1))
                    if n + step in self._sectors and lowest_n[n] - e0 <= window
                ]
                self._emit(
                    "scan.decision",
                    lowest_by_particles=lowest_n,
                    next_particles=numbers,
                    energy_window=window,
                )
        e0 = min(lowest_n.values())

        # The found states outside the window: the lowest state of the
        # sectors outside it, and the states past the window of those in it
        ensemble = []
        excluded = 0.0
        for i, key in enumerate(keys):
            if key not in hamiltonians:
                continue
            if lowest[i] - e0 > window:
                self._emit(
                    "sector.skipped",
                    sector=key,
                    energy=lowest[i],
                    reference=e0,
                    energy_window=window,
                )
                excluded += float(np.exp(-self.beta * (lowest[i] - e0)))
                continue
            with self._stage("diagonalization", sector=key):
                energies, states = _lowest_states(
                    hamiltonians[key],
                    self.beta,
                    1,
                    self.eigensolver,
                    self.eigensolver_options,
                    e0,
                    np.exp(-self.eta),
                    diagnostics=self._eigensolver_report(key),
                )
            inside = energies - e0 <= window
            excluded += float(np.sum(_weight(energies[~inside], self.beta, e0)))
            ensemble.append((key, states[:, inside], energies[inside]))
            self._emit(
                "sector.retained",
                sector=key,
                found=len(energies),
                retained=len(ensemble[-1][2]),
            )
        all_energies = np.concatenate(
            self.comm.allgather(
                np.concatenate([np.zeros(0)] + [e for *_, e in ensemble])
            )
        )
        Z = float(np.sum(_weight(all_energies, self.beta, e0)))
        self.weights = _weight(all_energies, self.beta, e0) / Z
        self.ensemble = [
            (self._basis(key), states, _weight(energies, self.beta, e0) / Z)
            for key, states, energies in ensemble
        ]
        self.gs_energy = e0
        self.grand_potential = e0 - float(np.log(Z)) / self.beta

        excluded = float(self.comm.allreduce(excluded)) / Z
        if self.comm.rank == 0:
            self._emit(
                "thermal.summary",
                lowest_energy=e0,
                grand_potential=self.grand_potential,
                sectors_searched=len(keys),
                states=len(self.weights),
                known_excluded_weight=excluded,
            )
            edges = []
            if self.method == "lowest":
                edges = [
                    n
                    for n in (half - self.delta, half + self.delta)
                    if 0 < n < 2 * half and lowest_n[n] - e0 <= window
                ]
            if edges:
                msg = (
                    f"Sectors with {edges} particles, delta from half filling, have "
                    f"states with beta (E - E0) <= eta. Increase delta."
                )
                warnings.warn(msg, RuntimeWarning, stacklevel=4)
            if excluded > _EXCLUDED_WEIGHT_TOL:
                msg = (
                    f"The found states with beta (E - E0) > eta have a weight of "
                    f"{excluded:.1e}, which changes the density matrices by up to "
                    f"twice as much. Increase eta."
                )
                warnings.warn(msg, RuntimeWarning, stacklevel=4)
        return [key for key, *_ in ensemble]

    def _lowest_energies(
        self,
        numbers: Sequence[int],
        keys: list[_Key],
        hamiltonians: dict[_Key, Any],
        one_body: tuple[NDArray[np.inexact], float, OpSum],
    ) -> dict[int, float]:
        # Append the sectors of the particle numbers to keys, largest first,
        # and return the lowest energy of each by its index in keys. Each rank
        # solves every comm.size-th sector, and keeps its Hamiltonian
        new = []
        for n in numbers:
            dims: dict[tuple[float | None, ...], int] = {}
            for key in self._sectors[n]:
                dim = self._basis(key).dim
                dims[key[0]] = dims.get(key[0], 0) + dim
                if dim:
                    new.append(key)
            if any(dim != self._counts[vs] for vs, dim in dims.items()):
                msg = (
                    "Some states are in no sector of the symmetries. The "
                    "permutation and onsite symmetries must commute with each other."
                )
                raise ValueError(msg)
        start = len(keys)
        keys.extend(sorted(new, key=lambda key: -self._basis(key).dim))
        energies = {}
        for i in range(start, len(keys)):
            if i % self.comm.size == self.comm.rank:
                hamiltonians[keys[i]] = self._hamiltonian(keys[i], *one_body)
                with self._stage("diagonalization", sector=keys[i]):
                    energies[i] = _lowest_energy(
                        hamiltonians[keys[i]],
                        self.eigensolver_options,
                        diagnostics=self._eigensolver_report(keys[i]),
                    )
        return gather_tasks(self.comm, energies)


class ChargePredictor(ImpurityChargePredictor):
    r"""
    Number of electrons :math:`N_c` on the physical orbitals of a :class:`FockitImpuritySolver`, for an impurity Hamiltonian that has not been solved.

    The prediction is :math:`N_c` of the lowest state of the impurity
    Hamiltonian in the span of the kept states. These are the ground state
    :math:`|0\rangle` and the charge response
    :math:`(H - E_0)^{-1} Q N_c |0\rangle` of each of the last `max_solves`
    solves, with :math:`Q = 1 - |0\rangle\langle 0|`. The charge response is
    the first-order change of the ground state when :math:`-\delta\mu N_c` is
    added to :math:`H`. Nearly linearly dependent combinations of the kept
    states are dropped.

    Parameters
    ----------
    impurity_solver : FockitImpuritySolver
        Impurity solver whose ground states are kept, without ``beta``.
    max_solves : int, optional
        Number of the most recent solves whose states are kept.
    match_last_solve : bool, optional
        Shift the prediction so that at the impurity Hamiltonian of the last
        solve it is the :math:`N_c` of that solve. This removes the error of
        the Rayleigh-Ritz method from a ground state that is not an exact
        eigenstate. Default is ``True``.

    """

    def __init__(
        self,
        impurity_solver: FockitImpuritySolver,
        max_solves: int = 4,
        match_last_solve: bool = True,
    ) -> None:
        #: risb.impurity_solvers.FockitImpuritySolver : The impurity solver
        #: whose solves the predictor uses.
        self.impurity_solver = impurity_solver
        self.max_solves = max_solves
        self.match_last_solve = match_last_solve

        #: list of numpy.ndarray : Ground state and charge response of each
        #: kept solve, in the basis of the impurity solver.
        self.states: list[NDArray[np.inexact]] = []

        #: numpy.ndarray : Inner products of :attr:`states`.
        self.inner_products = np.zeros((0, 0), dtype=complex)

        #: numpy.ndarray : Matrix elements of :math:`N_c` between
        #: :attr:`states`.
        self.N_c_elements = np.zeros((0, 0), dtype=complex)

        #: numpy.ndarray : Matrix elements of the impurity Hamiltonian between
        #: :attr:`states`.
        self.h_imp_elements = np.zeros((0, 0), dtype=complex)

        #: float : :math:`N_c` of the Rayleigh-Ritz method at the impurity
        #: Hamiltonian of the last solve minus the :math:`N_c` of that solve.
        #: Zero without `match_last_solve`.
        self.charge_offset = 0.0

    @override
    def add_states(self) -> None:
        """
        Keep the ground state and charge response of the last solve of :attr:`impurity_solver`.

        With `match_last_solve`, also set :attr:`h_imp_elements` and
        :attr:`charge_offset` at the impurity Hamiltonian of the solve.

        Raises
        ------
        ValueError
            If :attr:`impurity_solver` has ``beta``.

        """
        solver = self.impurity_solver
        if solver.beta is not None:
            # TODO: add support for averaging over states
            msg = (
                "ChargePredictor needs the ground state of the impurity, without beta."
            )
            raise ValueError(msg)
        response = solver.charge_response()
        norm = np.linalg.norm(response)
        kept = [solver.gs_vector] if norm == 0 else [solver.gs_vector, response / norm]
        self.states = [*self.states, *kept][-2 * self.max_solves :]
        states = np.column_stack(self.states)
        self.inner_products = states.conj().T @ states
        self.N_c_elements = matrix_elements(
            to_matrix(_n_c(solver), solver.basis), states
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
        self.h_imp_elements = matrix_elements(
            to_matrix(solver.h_imp, solver.basis), np.column_stack(self.states)
        )

    @override
    def charge(self, dmu: float) -> float:
        r"""Return :math:`N_c` of the lowest state in the span of :attr:`states`, with :math:`-\delta\mu N_c` added to the impurity Hamiltonian of :meth:`set_h_imp_elements` and :math:`\delta\mu` = ``dmu``, minus :attr:`charge_offset`."""
        return (
            get_rayleigh_ritz_impurity_charge(
                self.inner_products,
                self.h_imp_elements,
                self.N_c_elements,
                dmu,
                _LINEAR_DEPENDENCE_TOL,
            )
            - self.charge_offset
        )


def charge_susceptibility(impurity_solver: FockitImpuritySolver) -> float:
    r"""
    Return the static charge susceptibility of the physical orbitals of a solved impurity problem.

    It is the change of the number of electrons :math:`N_c` on the physical
    orbitals when :math:`-\mu N_c` is added to the impurity Hamiltonian,

    .. math::

        \frac{d \langle N_c \rangle}{d\mu}
        = 2 \langle 0 | N_c Q (H - E_0)^{-1} Q N_c | 0 \rangle,

    in the particle-number sector of the ground state :math:`|0\rangle`, with
    :math:`Q = 1 - |0\rangle\langle 0|`. It needs one linear solve and no
    new diagonalization. The ground state must not be degenerate.

    Parameters
    ----------
    impurity_solver : FockitImpuritySolver
        Solved.

    Returns
    -------
    float

    """
    N_c_ground = (
        to_matrix(_n_c(impurity_solver), impurity_solver.basis)
        @ impurity_solver.gs_vector
    )
    return 2 * float(np.vdot(N_c_ground, impurity_solver.charge_response()).real)


def _eigsh(
    H: Any,
    k: int,
    eigensolver_options: Mapping[str, Any],
    diagnostics: Callable[..., None] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    dim = H.shape[0]
    options: dict[str, Any] = {
        "which": "SA",
        "v0": np.random.default_rng(0).normal(size=dim),
        "ncv": min(dim, max(40, 2 * k + 1)),
    } | dict(eigensolver_options)
    # ARPACK can run out of iterations when eigenvalues are close, and a
    # larger Krylov space usually fixes it
    if diagnostics is not None:
        diagnostics("eigensolver.selected", algorithm="eigsh", dimension=dim, states=k)
    for attempt in range(_ARPACK_RETRIES):
        if diagnostics is not None:
            diagnostics(
                "eigsh.attempt", attempt=attempt + 1, states=k, ncv=options["ncv"]
            )
        try:
            energies, states = eigsh(H, k=k, **options)
            break
        except ArpackNoConvergence:
            options["ncv"] = min(dim, 2 * options["ncv"])
            if diagnostics is not None:
                diagnostics("eigsh.retry", ncv=options["ncv"])
    else:
        if diagnostics is not None:
            diagnostics(
                "eigsh.attempt",
                attempt=_ARPACK_RETRIES + 1,
                states=k,
                ncv=options["ncv"],
            )
        energies, states = eigsh(H, k=k, **options)
    order = np.argsort(energies)
    return energies[order], states[:, order]


def _add_missed_states(
    H: Any,
    states: NDArray[np.complex128],
    eigensolver_options: Mapping[str, Any],
    diagnostics: Callable[..., None] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    # Lanczos finds one state of a degenerate level in exact arithmetic, so
    # eigsh can skip the others. Shift the states found above the highest of
    # them, and add the lowest state of the shifted H while it is below it
    dim = H.shape[0]
    while True:
        # As when eigsh finds more states, diagonalize the whole sector once
        # the states would be more than a quarter of it
        if dim <= 2 * (2 * states.shape[1] + 1):
            if diagnostics is not None:
                diagnostics(
                    "eigensolver.selected",
                    algorithm="eigh",
                    dimension=dim,
                    reason="degeneracy_recovery",
                )
            energies, states = np.linalg.eigh(H.toarray())
            return energies, states
        # eigsh's vectors within a degenerate level need not be orthogonal
        states = scipy.linalg.orth(states)
        energies, rotation = np.linalg.eigh(states.conj().T @ (H @ states))
        states = states @ rotation
        shift = energies[-1] - energies[0] + 1
        shifted = aslinearoperator(H) + shift * (
            aslinearoperator(states) @ aslinearoperator(states.conj().T)
        )
        energy, state = _eigsh(shifted, 1, eigensolver_options, diagnostics)
        if energy[0] > energies[-1] - _MISSED_TOL:
            return energies, states
        states = np.column_stack([states, state])
        if diagnostics is not None:
            diagnostics(
                "states.recovered", states=states.shape[1], energy=float(energy[0])
            )


def _weight(
    energies: NDArray[np.float64], beta: float, reference: float
) -> NDArray[np.float64]:
    weights: NDArray[np.float64] = np.exp(-beta * (energies - reference))
    return weights


def _hermitian_matrix(op: OpSum, basis: Basis) -> Any:
    H = to_matrix(op, basis)
    if abs(H - H.conj().T).max() > 1e-10:
        msg = "h_imp is not Hermitian."
        raise ValueError(msg)
    return H


def _lowest_energy(
    H: Any,
    eigensolver_options: Mapping[str, Any],
    diagnostics: Callable[..., None] | None = None,
) -> float:
    if H.shape[0] <= _DENSE_DIM:
        if diagnostics is not None:
            diagnostics(
                "eigensolver.selected",
                algorithm="eigvalsh",
                dimension=H.shape[0],
                reason="sector_size",
            )
        return float(np.linalg.eigvalsh(H.toarray())[0])
    return float(_eigsh(H, 1, eigensolver_options, diagnostics)[0][0])


def _bath(bl: str) -> str:
    return "bath_" + bl


def _bilinear(
    left: Sequence[OpSum], A: NDArray[np.inexact], right: Sequence[OpSum]
) -> OpSum:
    out = zero()
    for i, j in np.ndindex(A.shape):
        out += complex(A[i, j]) * left[i] * right[j]
    return out


def _lowest_states(
    H: Any,
    beta: float | None,
    k: int,
    eigensolver: str,
    eigensolver_options: Mapping[str, Any],
    reference: float | None = None,
    weight_tol: float = _WEIGHT_TOL,
    diagnostics: Callable[..., None] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    # The lowest k states, or with beta every state with a weight above
    # weight_tol relative to the energy reference (default the lowest)
    dim = H.shape[0]
    if eigensolver == "eigh":
        if diagnostics is not None:
            diagnostics(
                "eigensolver.selected",
                algorithm="eigh",
                dimension=dim,
                reason="requested",
            )
        energies, states = scipy.linalg.eigh(H.toarray(), **eigensolver_options)
        return energies, states
    if dim <= k + 1 or (beta is not None and dim <= _DENSE_DIM):
        if diagnostics is not None:
            diagnostics(
                "eigensolver.selected",
                algorithm="eigh",
                dimension=dim,
                reason="sector_size",
            )
        energies, states = np.linalg.eigh(H.toarray())
        return energies, states
    energies, states = _eigsh(H, k, eigensolver_options, diagnostics)
    # Find more states until the highest one has a negligible weight
    while beta is not None and (
        _weight(energies, beta, energies[0] if reference is None else reference)[-1]
        > weight_tol
    ):
        if diagnostics is not None:
            diagnostics("states.requested", old=k, new=2 * k)
        k *= 2
        # Diagonalize the whole sector once the Krylov space of eigsh
        # would be more than half of it
        if dim <= 2 * (2 * k + 1):
            if diagnostics is not None:
                diagnostics(
                    "eigensolver.selected",
                    algorithm="eigh",
                    dimension=dim,
                    reason="requested_states",
                )
            energies, states = np.linalg.eigh(H.toarray())
            return energies, states
        energies, states = _eigsh(H, k, eigensolver_options, diagnostics)
    if 1 < len(energies) < dim:
        energies, states = _add_missed_states(
            H, states, eigensolver_options, diagnostics
        )
    return energies, states


def _one_body(
    op: OpSum, index: Mapping[Any, int]
) -> tuple[NDArray[np.inexact], float, OpSum]:
    # op as const + sum_ij T_ij c_i^dag c_j + rest, with rest the other terms
    T = np.zeros((len(index), len(index)), dtype=complex)
    const = 0j
    rest = {}
    for mono, coeff in normal_order(op).terms.items():
        ops = mono.ops
        if not ops:
            const += complex(coeff)
        elif (
            len(ops) == 2
            and ops[0].kind == Ladder.CREATE
            and ops[1].kind == Ladder.ANNIHILATE
        ):
            T[index[ops[0].mode], index[ops[1].mode]] += complex(coeff)
        else:
            rest[mono] = coeff
    if abs(T - T.conj().T).max(initial=0) > 1e-10 or abs(const.imag) > 1e-10:
        msg = "h_imp is not Hermitian."
        raise ValueError(msg)
    return (T if np.any(T.imag) else T.real), const.real, OpSum(rest)


def _constant(op: OpSum) -> complex:
    # The coefficient of the identity in op
    return sum(
        (
            complex(coeff)
            for mono, coeff in normal_order(op).terms.items()
            if not mono.ops
        ),
        start=0j,
    )


def _rounded(eigenvalues: Sequence[complex]) -> tuple[complex, ...]:
    # As fockit rounds the eigenvalues of the sectors it reaches
    return tuple(
        complex(round(complex(e).real, 10) + 0.0, round(complex(e).imag, 10) + 0.0)
        for e in eigenvalues
    )


def _n_c(impurity_solver: FockitImpuritySolver) -> OpSum:
    N_c = zero()
    for bl, size in impurity_solver.gf_struct:
        for a in range(size):
            N_c += nc(bl, a)
    return N_c
