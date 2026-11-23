# Copyright (c) 2023 H. L. Nourse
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

"""Solver for rotationally invariant slave-boson mean-field theory on a lattice."""

from collections.abc import Callable, Mapping, Sequence
from typing import cast, override

import numpy as np

from risb import helpers
from risb.diagnostics import DiagnosticObserver
from risb.helpers_mpi import Comm
from risb.kintegration import BandKIntegrator, Bands, max_occupation_slope
from risb.solve_lattice_base import BaseLatticeSolver
from risb.stabilization import (
    FullEmptyPinning,
    LinearWeightedDensityFeedback,
    MuNewtonStep,
    MuUnitStep,
)
from risb.types import (
    BlockMatrix,
    BlockMatrixLike,
    ChemicalPotentialStep,
    DensityFeedback,
    GaugeFix,
    GfStruct,
    ImpurityChargePredictor,
    ImpurityChargeSusceptibility,
    PinFullEmpty,
    Symmetrize,
    ZeroTemperatureImpuritySolver,
)

_DEFAULT_PINNING = FullEmptyPinning()
_DEFAULT_FEEDBACK = LinearWeightedDensityFeedback()
_DEFAULT_MU_STEP = MuUnitStep()
_DEFAULT_REFIT_STEP = MuNewtonStep(min_slope=1e-3)


class ZeroTemperatureLatticeSolver(BaseLatticeSolver):
    """
    Base for the zero-temperature RISB lattice solvers.

    It computes the bath, the residuals and the next :attr:`R` and
    :attr:`Lambda` from the zero-temperature RISB equations, and can pin the
    levels of full and empty orbitals and shift the quasiparticle levels
    against the density mismatch.

    Parameters
    ----------
    band_integrator : risb.kintegration.BandKIntegrator
        k-point weights, smearing and beta of the quasiparticle bands.
    pin_full_empty : risb.types.PinFullEmpty or None, optional
        Sets the levels of full or empty auxiliary orbitals. Default is
        :class:`risb.stabilization.FullEmptyPinning` with its default parameters.
        ``None`` does no pinning.
    density_feedback : risb.types.DensityFeedback or None, optional
        Shifts the quasiparticle levels against the density mismatch, before
        pinning, e.g.,
        :class:`risb.stabilization.LinearWeightedDensityFeedback`. Default is
        no feedback.
    diagnostics : risb.diagnostics.DiagnosticObserver, optional
        Use :class:`~risb.diagnostics.LatticeDiagnostics` for progress reports.

    Other Parameters
    ----------------
    h0_k, gf_struct, impurity_solvers, projectors, gf_struct_mapping, symmetrizers, force_real, force_real_atol, force_real_rtol, check_projectors, double_counting, bath_size, gauge_fix, clip_r, comm
        As in :class:`.BaseLatticeSolver`.

    """

    _impurities_take_mu = False

    def __init__(
        self,
        h0_k: BlockMatrixLike,
        gf_struct: GfStruct | list[GfStruct],
        impurity_solvers: ZeroTemperatureImpuritySolver
        | Sequence[ZeroTemperatureImpuritySolver],
        band_integrator: BandKIntegrator,
        projectors: Sequence[BlockMatrixLike] | None = None,
        gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
        symmetrizers: Sequence[Symmetrize] = (),
        force_real: bool = False,
        check_projectors: bool = False,
        double_counting: Callable[[int, BlockMatrix], BlockMatrixLike] | None = None,
        *,
        bath_size: Sequence[Mapping[str, int]] | None = None,
        pin_full_empty: PinFullEmpty | None = _DEFAULT_PINNING,
        density_feedback: DensityFeedback | None = None,
        gauge_fix: GaugeFix | None = None,
        clip_r: bool = True,
        force_real_atol: float = 1e-12,
        force_real_rtol: float = 1e-10,
        diagnostics: DiagnosticObserver | None = None,
        comm: Comm | None = None,
    ) -> None:
        super().__init__(
            h0_k,
            gf_struct,
            impurity_solvers,
            projectors=projectors,
            gf_struct_mapping=gf_struct_mapping,
            symmetrizers=symmetrizers,
            force_real=force_real,
            force_real_atol=force_real_atol,
            force_real_rtol=force_real_rtol,
            diagnostics=diagnostics,
            comm=comm,
            check_projectors=check_projectors,
            double_counting=double_counting,
            bath_size=bath_size,
            band_integrator=band_integrator,
            gauge_fix=gauge_fix,
            clip_r=clip_r,
        )
        self.pin_full_empty = pin_full_empty
        self.density_feedback = density_feedback

        #: list of risb.types.BlockMatrix : Bath-electron density matrix
        #: ``<f_a^dag f_b>`` of each cluster, 1 - :attr:`rho_f` computed from
        #: the impurity states, set by :meth:`solve_impurities`.
        self.hole_rho_f: list[BlockMatrix] = [{} for _ in range(self.n_clusters)]

        #: list of risb.types.BlockMatrix : ``<f_a (E - H) f_b^dag>`` of each
        #: cluster, see :meth:`risb.types.ZeroTemperatureImpuritySolver.get_particle_energy_f`.
        self.particle_energy_f: list[BlockMatrix] = [{} for _ in range(self.n_clusters)]

        #: list of risb.types.BlockMatrix : ``<f_b^dag (H - E) f_a>`` of each
        #: cluster, see :meth:`risb.types.ZeroTemperatureImpuritySolver.get_hole_energy_f`.
        self.hole_energy_f: list[BlockMatrix] = [{} for _ in range(self.n_clusters)]

    @override
    def solve_impurities(self) -> None:
        """
        Solve the impurity problem of each cluster.

        Sets :attr:`rho_f`, :attr:`rho_cf` and :attr:`rho_c`, and
        :attr:`hole_rho_f`, :attr:`particle_energy_f` and
        :attr:`hole_energy_f`.
        """
        super().solve_impurities()
        for i, solver in enumerate(self.impurity_solvers):
            # The zero-temperature lattice solvers take only zero-temperature
            # impurity solvers
            solver = cast(ZeroTemperatureImpuritySolver, solver)
            for bl, _ in self.gf_struct[i]:
                self.hole_rho_f[i][bl] = solver.get_hole_rho_f(bl)
                self.particle_energy_f[i][bl] = solver.get_particle_energy_f(bl)
                self.hole_energy_f[i][bl] = solver.get_hole_energy_f(bl)
        self.hole_rho_f = self._project(
            self.hole_rho_f, is_hermitian=True, name="hole_rho_f"
        )
        self.particle_energy_f = self._project(
            self.particle_energy_f, is_hermitian=True, name="particle_energy_f"
        )
        self.hole_energy_f = self._project(
            self.hole_energy_f, is_hermitian=True, name="hole_energy_f"
        )
        for symmetrize in self.symmetrizers:
            self.hole_rho_f = symmetrize(self.hole_rho_f)
            self.particle_energy_f = symmetrize(self.particle_energy_f)
            self.hole_energy_f = symmetrize(self.hole_energy_f)

    @override
    def update_bath(self) -> None:
        for i in range(self.n_clusters):
            if i in self._copies:
                continue
            for bl, _ in self.gf_struct[i]:
                self.D[i][bl] = helpers.get_d_2(
                    self.rho_qp[i][bl],
                    self.hole_rho_qp[i][bl],
                    self.lopsided_ke_qp[i][bl],
                )
                if self.force_real:
                    self._warn_if_complex(self.D[i][bl], "D", i, bl)
                    self.D[i][bl] = self.D[i][bl].real
                self.Lambda_c[i][bl] = helpers.get_lambda_c_2(
                    self.rho_qp[i][bl],
                    self.hole_rho_qp[i][bl],
                    self.particle_energy_qp[i][bl],
                    self.hole_energy_qp[i][bl],
                    self.Lambda[i][bl],
                )

        self.D = self._copy_clusters(self.D)
        self.Lambda_c = self._copy_clusters(self.Lambda_c)

        # Enforce matrix structure from symmetries
        self.Lambda_c = self._project(self.Lambda_c, is_hermitian=True, name="Lambda_c")
        self.D = self._project(self.D, is_hermitian=False, name="D")
        for symmetrize in self.symmetrizers:
            self.Lambda_c = symmetrize(self.Lambda_c)
            self.D = symmetrize(self.D)

        if self.pin_full_empty is not None:
            energy_scale = self._energy_scale()
            for i in range(self.n_clusters):
                for bl in self.Lambda_c[i]:
                    self.D[i][bl], self.Lambda_c[i][bl] = self.pin_full_empty.bath(
                        self.D[i][bl],
                        self.Lambda_c[i][bl],
                        self.rho_qp[i][bl],
                        self.hole_rho_qp[i][bl],
                        energy_scale,
                    )

    @override
    def update_residuals(self) -> None:
        for i in range(self.n_clusters):
            if i in self._copies:
                continue
            for bl, _ in self.gf_struct[i]:
                self.f1[i][bl] = helpers.get_f1(
                    self.rho_cf[i][bl], self.rho_qp[i][bl], self.R[i][bl]
                )
                self.f2[i][bl] = helpers.get_f2(self.rho_f[i][bl], self.rho_qp[i][bl])
        self.f1 = self._copy_clusters(self.f1)
        self.f2 = self._copy_clusters(self.f2)

        # Enforce matrix structure from symmetries
        self.f2 = self._project(self.f2, is_hermitian=True, name="f2")
        self.f1 = self._project(self.f1, is_hermitian=False, name="f1")
        for symmetrize in self.symmetrizers:
            self.f1 = symmetrize(self.f1)
            self.f2 = symmetrize(self.f2)

    @override
    def next_r_lambda(self) -> tuple[list[BlockMatrix], list[BlockMatrix]]:
        Lambda: list[BlockMatrix] = [{} for _ in range(self.n_clusters)]
        R: list[BlockMatrix] = [{} for _ in range(self.n_clusters)]
        for i in range(self.n_clusters):
            if i in self._copies:
                continue
            for bl, _ in self.gf_struct[i]:
                Lambda[i][bl] = helpers.get_lambda_2(
                    self.rho_f[i][bl],
                    self.hole_rho_f[i][bl],
                    self.particle_energy_f[i][bl],
                    self.hole_energy_f[i][bl],
                    self.Lambda_c[i][bl],
                    self.R[i][bl],
                    self.D[i][bl],
                    self.rho_cf[i][bl],
                )
                R[i][bl] = helpers.get_r_2(
                    self.rho_cf[i][bl], self.rho_f[i][bl], self.hole_rho_f[i][bl]
                )
        Lambda = self._copy_clusters(Lambda)
        R = self._copy_clusters(R)

        # Enforce matrix structure from symmetries
        Lambda = self._project(Lambda, is_hermitian=True, name="Lambda")
        R = self._project(R, is_hermitian=False, name="R")
        for symmetrize in self.symmetrizers:
            Lambda = symmetrize(Lambda)
            R = symmetrize(R)

        if self.density_feedback is not None:
            slope = self._occupation_slope()
            for i in range(self.n_clusters):
                for bl in Lambda[i]:
                    Lambda[i][bl] = self.density_feedback.qp_levels(
                        Lambda[i][bl], self.R[i][bl], self.f2[i][bl], slope
                    )

        if self.pin_full_empty is not None:
            energy_scale = self._energy_scale()
            for i in range(self.n_clusters):
                for bl in Lambda[i]:
                    R[i][bl], Lambda[i][bl] = self.pin_full_empty.qp(
                        R[i][bl],
                        Lambda[i][bl],
                        self.Lambda[i][bl],
                        self.rho_f[i][bl],
                        self.hole_rho_f[i][bl],
                        energy_scale,
                        self._kinetic_half_bandwidth,
                    )
        return R, Lambda

    def _occupation_slope(self) -> float:
        return max_occupation_slope(
            self.band_integrator.smearing, self.band_integrator.beta
        )


class LatticeSolver(ZeroTemperatureLatticeSolver):
    """
    Rotationally invariant slave-bosons (RISB) lattice solver with a local interaction on each cluster.

    It solves the zero-temperature RISB equations, with the quasiparticle
    bands holding `n_target` electrons per unit cell or filled up to the
    chemical potential `mu`.

    Parameters
    ----------
    band_integrator : risb.kintegration.BandKIntegrator
        k-point weights, smearing and beta of the quasiparticle bands.
    n_target : float, optional
        Number of electrons per unit cell. In each cycle the quasiparticle
        bands are filled with it plus :attr:`n_ghost_electrons`.
    mu : float, optional
        Fill the quasiparticle bands up to this chemical potential instead.
    pin_full_empty, density_feedback, diagnostics
        As in :class:`.ZeroTemperatureLatticeSolver`.

    Other Parameters
    ----------------
    h0_k, gf_struct, impurity_solvers, projectors, gf_struct_mapping, symmetrizers, force_real, force_real_atol, force_real_rtol, check_projectors, double_counting, bath_size, gauge_fix, clip_r, comm
        As in :class:`.BaseLatticeSolver`.

    """

    def __init__(
        self,
        h0_k: BlockMatrixLike,
        gf_struct: GfStruct | list[GfStruct],
        impurity_solvers: ZeroTemperatureImpuritySolver
        | Sequence[ZeroTemperatureImpuritySolver],
        band_integrator: BandKIntegrator,
        projectors: Sequence[BlockMatrixLike] | None = None,
        gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
        symmetrizers: Sequence[Symmetrize] = (),
        force_real: bool = False,
        check_projectors: bool = False,
        double_counting: Callable[[int, BlockMatrix], BlockMatrixLike] | None = None,
        *,
        n_target: float | None = None,
        mu: float | None = None,
        bath_size: Sequence[Mapping[str, int]] | None = None,
        pin_full_empty: PinFullEmpty | None = _DEFAULT_PINNING,
        density_feedback: DensityFeedback | None = None,
        gauge_fix: GaugeFix | None = None,
        clip_r: bool = True,
        force_real_atol: float = 1e-12,
        force_real_rtol: float = 1e-10,
        diagnostics: DiagnosticObserver | None = None,
        comm: Comm | None = None,
    ) -> None:
        if (n_target is None) == (mu is None):
            msg = "Need one of mu or n_target !"
            raise ValueError(msg)
        super().__init__(
            h0_k,
            gf_struct,
            impurity_solvers,
            band_integrator,
            projectors=projectors,
            gf_struct_mapping=gf_struct_mapping,
            symmetrizers=symmetrizers,
            force_real=force_real,
            check_projectors=check_projectors,
            double_counting=double_counting,
            bath_size=bath_size,
            pin_full_empty=pin_full_empty,
            density_feedback=density_feedback,
            gauge_fix=gauge_fix,
            clip_r=clip_r,
            force_real_atol=force_real_atol,
            force_real_rtol=force_real_rtol,
            diagnostics=diagnostics,
            comm=comm,
        )
        # The quasiparticle bands are filled with one of these. self.mu and
        # self.n_target stay None: they belong to the physical orbitals
        self._qp_filling_target = (
            None if n_target is None else n_target + self.n_ghost_electrons
        )
        self._fixed_qp_mu = mu

    @override
    def _band_chemical_potential(self, bands: Bands) -> tuple[float, float]:
        if self._qp_filling_target is None:
            assert self._fixed_qp_mu is not None
            return self._fixed_qp_mu, 0.0
        return self.band_integrator.find_mu(bands, self._qp_filling_target)


class PhysicalMuLatticeSolver(ZeroTemperatureLatticeSolver):
    r"""
    Zero-temperature RISB lattice solver at a fixed physical chemical potential or filling.

    The quasiparticle bands are filled at the chemical potential :attr:`mu`.
    With `n_target`, :attr:`mu` is solved for with :attr:`Lambda` and
    :attr:`R` so that :attr:`n_electrons` is `n_target`. Each step of
    :attr:`mu` also shifts :attr:`Lambda` by the same amount and
    :attr:`Lambda_c` the other way, so the quasiparticle levels of the
    clusters keep their place relative to :attr:`mu`. Their occupations then change only through hybridization with
    the orbitals in no cluster. A solution is a solution of
    :class:`LatticeSolver` with the same :attr:`Lambda` and :attr:`R`.

    At a solution the filling of the quasiparticle bands is `n_target` plus
    :attr:`n_ghost_electrons`. While solving, :attr:`mu` is kept where the
    filling is within `max_qp_filling_deviation` of this, so that a step of
    :attr:`mu` cannot fill or empty every band.

    Parameters
    ----------
    band_integrator : risb.kintegration.BandKIntegrator
        k-point weights, smearing and beta of the quasiparticle bands.
    mu : float, optional
        Chemical potential, or with `n_target` the starting guess for it. The
        starting :attr:`Lambda` is shifted by `mu`. Default (only with
        `n_target`) is the chemical potential at which the quasiparticle bands
        of :attr:`Lambda` and :attr:`R` at the first :meth:`solve` without
        ``x0`` have filling `n_target` plus :attr:`n_ghost_electrons`.
    n_target : float, optional
        Number of electrons per unit cell. The chemical potential :attr:`mu`
        is then solved for with :attr:`Lambda` and :attr:`R`, and the root
        functions include ``n_electrons - n_target``. Default is a fixed `mu`.
    max_qp_filling_deviation : float or None, optional
        Largest deviation of the quasiparticle filling from its value at a
        solution, in electrons per unit cell. ``None`` does not limit it.
    mu_step : risb.types.ChemicalPotentialStep, optional
        The step of :attr:`mu` after each cycle, with `n_target`. Default is
        :class:`risb.stabilization.MuUnitStep`; see also
        :class:`risb.stabilization.MuNewtonStep`.
    impurity_charge_susceptibility : sequence of callable, optional
        Charge susceptibility of the physical orbitals of each impurity, e.g.,
        ``partial(risb.impurity_solvers.fockit.charge_susceptibility,
        impurity_solver)``, for the :math:`dn/d\mu` that `mu_step` may use.
        One per cluster in the order of `impurity_solvers`; ``None`` leaves an
        impurity out, and is needed for a cluster with a
        :class:`.DummyImpuritySolver`, which takes that of the cluster it
        copies. Default leaves every impurity out.
    max_filling_error : float or None, optional
        With `n_target`, the chemical potential of the impurities is refitted
        in each cycle until ``|n_electrons - n_target|`` is at most this. A
        refit moves :attr:`mu` and :attr:`Lambda` by :math:`\delta\mu` and
        :attr:`Lambda_c` by :math:`-\delta\mu`, with :attr:`D` and the
        double counting held, and solves the impurities again. At the fixed
        particle number of each impurity this adds :math:`-\delta\mu N_c`,
        with :math:`N_c` the number of electrons on its physical orbitals. The
        step comes from `mu_impurity_refit_step`, kept between the chemical
        potentials found with too few and too many electrons, and is at most
        the largest energy of the model, the half bandwidth plus the largest
        local term or interaction. The rest of the cycle runs at the last
        refit. ``None`` does not refit.
    mu_impurity_refit_step : risb.types.ChemicalPotentialStep, optional
        The step of each refit. Default is
        :class:`risb.stabilization.MuNewtonStep` with ``min_slope = 1e-3``,
        which needs `impurity_charge_susceptibility`; see also
        :class:`risb.stabilization.MuSecantStep`, which does not.
    max_mu_refits : int, optional
        Largest number of refits in a cycle. When they run out, the cycle
        carries on.
    impurity_charge_predictor : sequence of risb.types.ImpurityChargePredictor, optional
        Predicts :math:`N_c` of each impurity from its earlier solves, e.g.,
        ``risb.impurity_solvers.fockit.ChargePredictor(impurity_solver)``.
        From the second cycle, :attr:`mu` is set before the impurity solves
        so that the filling with the predicted :math:`N_c` is `n_target`.
        The change of :attr:`mu` is at most the largest step of a refit, and
        :attr:`mu` is kept if there is none. :attr:`mu`, :attr:`Lambda` and
        :attr:`Lambda_c` change as in a refit. One per cluster in the order
        of `impurity_solvers`, and ``None`` for a cluster with a
        :class:`.DummyImpuritySolver`. Needs `n_target` and
        `max_filling_error`. Default is no prediction.
    density_feedback : risb.types.DensityFeedback or None, optional
        Shifts the quasiparticle levels against the density mismatch, before
        pinning. Default is
        :class:`risb.stabilization.LinearWeightedDensityFeedback` with its
        default parameters. ``None`` does no feedback.

    Other Parameters
    ----------------
    h0_k, gf_struct, impurity_solvers, projectors, gf_struct_mapping, symmetrizers, force_real, check_projectors, double_counting, bath_size, pin_full_empty, gauge_fix, clip_r, force_real_atol, force_real_rtol, diagnostics, comm
        As in :class:`.ZeroTemperatureLatticeSolver`.

    """

    def __init__(
        self,
        h0_k: BlockMatrixLike,
        gf_struct: GfStruct | list[GfStruct],
        impurity_solvers: ZeroTemperatureImpuritySolver
        | Sequence[ZeroTemperatureImpuritySolver],
        band_integrator: BandKIntegrator,
        projectors: Sequence[BlockMatrixLike] | None = None,
        gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
        symmetrizers: Sequence[Symmetrize] = (),
        force_real: bool = False,
        check_projectors: bool = False,
        double_counting: Callable[[int, BlockMatrix], BlockMatrixLike] | None = None,
        *,
        mu: float | None = None,
        n_target: float | None = None,
        max_qp_filling_deviation: float | None = 0.75,
        mu_step: ChemicalPotentialStep = _DEFAULT_MU_STEP,
        impurity_charge_susceptibility: Sequence[ImpurityChargeSusceptibility | None]
        | None = None,
        max_filling_error: float | None = None,
        mu_impurity_refit_step: ChemicalPotentialStep = _DEFAULT_REFIT_STEP,
        max_mu_refits: int = 3,
        impurity_charge_predictor: Sequence[ImpurityChargePredictor | None]
        | None = None,
        bath_size: Sequence[Mapping[str, int]] | None = None,
        pin_full_empty: PinFullEmpty | None = _DEFAULT_PINNING,
        density_feedback: DensityFeedback | None = _DEFAULT_FEEDBACK,
        gauge_fix: GaugeFix | None = None,
        clip_r: bool = True,
        force_real_atol: float = 1e-12,
        force_real_rtol: float = 1e-10,
        diagnostics: DiagnosticObserver | None = None,
        comm: Comm | None = None,
    ) -> None:
        super().__init__(
            h0_k,
            gf_struct,
            impurity_solvers,
            band_integrator,
            projectors=projectors,
            gf_struct_mapping=gf_struct_mapping,
            symmetrizers=symmetrizers,
            force_real=force_real,
            check_projectors=check_projectors,
            double_counting=double_counting,
            bath_size=bath_size,
            pin_full_empty=pin_full_empty,
            density_feedback=density_feedback,
            gauge_fix=gauge_fix,
            clip_r=clip_r,
            force_real_atol=force_real_atol,
            force_real_rtol=force_real_rtol,
            diagnostics=diagnostics,
            comm=comm,
        )

        self.max_qp_filling_deviation = max_qp_filling_deviation
        self._set_chemical_potential(
            mu,
            n_target,
            mu_step,
            impurity_charge_susceptibility,
            max_filling_error,
            mu_impurity_refit_step,
            max_mu_refits,
            impurity_charge_predictor,
        )

    @override
    def _band_chemical_potential(self, bands: Bands) -> tuple[float, float]:
        # mu, with the filling of the quasiparticle bands kept within
        # max_qp_filling_deviation of its value at a solution
        assert self.mu is not None
        if self.n_target is None or self.max_qp_filling_deviation is None:
            return self.mu, 0.0
        integrator = self.band_integrator
        filling = self.n_target + self.n_ghost_electrons
        excess = integrator.electron_count(bands, self.mu, beta=self.beta) - filling
        if abs(excess) <= self.max_qp_filling_deviation:
            return self.mu, 0.0
        mu, dmu = integrator.find_mu(
            bands,
            filling + np.copysign(self.max_qp_filling_deviation, excess),
            beta=self.beta,
        )
        self.mu = mu + dmu
        return mu, dmu
