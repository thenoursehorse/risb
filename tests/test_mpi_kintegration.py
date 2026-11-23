# ruff: noqa: D100, D103
# Also run on two ranks by test_kintegration.py, as
# mpirun -n 2 python -m mpi4py -m pytest tests/test_mpi_kintegration.py
from functools import partial

import numpy as np
import pytest
from fockit.algebra import nc, zero
from numpy.typing import NDArray
from test_common import EXACT_THERMAL, symmetrize_blocks

from risb import LatticeSolver, PhysicalMuLatticeSolver, ThermalLatticeSolver, helpers
from risb.helpers_mpi import Comm, contiguous_slice
from risb.impurity_solvers import FockitImpuritySolver, FockitThermalImpuritySolver
from risb.impurity_solvers.fockit import ChargePredictor, charge_susceptibility
from risb.kintegration import BandKIntegrator
from risb.solve_lattice_base import BaseLatticeSolver

try:
    from mpi4py import MPI
except (ImportError, RuntimeError) as error:
    # Without mpi4py, or without an MPI library for it to load
    pytest.skip(str(error), allow_module_level=True)

SPINS = ["up", "dn"]
GF_STRUCT = [(bl, 1) for bl in SPINS]
BATH_SIZE = dict.fromkeys(SPINS, 3)
N_TARGET = 2.8


def metal_on_ligand(U: float) -> tuple[dict[str, object], NDArray[np.float64]]:
    # One metal orbital with three quasiparticles, hybridized with an
    # uncorrelated ligand orbital. The semicircular density of states comes
    # from the weights of an odd number of levels at equal steps, and the
    # orbitals are rotated by a different angle at each k
    energies = np.linspace(-1, 1, 203)[1:-1]
    e = energies[:, None, None]
    h0 = np.block([[0.5 * e, 0.5 + 0 * e], [0.5 + 0 * e, (U / 2 - 0.5) + e]])
    rotations = np.array(
        [
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
            for angle in np.linspace(0, np.pi, len(energies))
        ]
    )
    rotations_T = rotations.transpose(0, 2, 1)
    model = {
        "h0_k": dict.fromkeys(SPINS, rotations @ h0 @ rotations_T),
        "gf_struct": GF_STRUCT,
        "projectors": [dict.fromkeys(SPINS, np.eye(2)[:1] @ rotations_T)],
        "symmetrizers": [symmetrize_blocks],
        "force_real": True,
        "bath_size": [BATH_SIZE],
    }
    return model, np.sqrt(1 - energies**2)


def impurity_solver(U: float) -> FockitImpuritySolver:
    sz = nc("up", 0) - nc("dn", 0)
    sz += sum((nc("bath_up", a) - nc("bath_dn", a) for a in range(3)), zero())
    return FockitImpuritySolver(
        U * nc("up", 0) * nc("dn", 0),
        GF_STRUCT,
        diagonal_symmetries={sz: 0},
        bath_size=BATH_SIZE,
    )


def assert_same_z(S: BaseLatticeSolver, expected: BaseLatticeSolver) -> None:
    for bl in SPINS:
        assert S.Z[0][bl] == pytest.approx(expected.Z[0][bl], abs=1e-8)


@pytest.mark.parametrize("n_target", [0.3, 1.0], ids=["metal", "insulator"])
def test_chemical_potential_of_bands_split_over_ranks_is_the_serial_one(
    n_target: float,
) -> None:
    # A lower and an upper band with a gap between them, on an odd number of
    # k-points with nonuniform weights
    n_k = 101
    hamiltonian = np.stack(
        [np.diag([-1.5 + 0.5 * e, 1.5 + 0.5 * e]) for e in np.linspace(-1, 1, n_k)]
    )
    integrator = BandKIntegrator(np.linspace(1, 2, n_k), beta=1000)
    expected = integrator.find_mu(integrator.diagonalize({"up": hamiltonian}), n_target)
    split = integrator.split(n_k, MPI.COMM_WORLD)
    kpoints = contiguous_slice(MPI.COMM_WORLD, n_k)
    mu = split.find_mu(split.diagonalize({"up": hamiltonian[kpoints]}), n_target)
    assert sum(mu) == pytest.approx(sum(expected), abs=1e-10)


def test_band_filling_on_kpoints_split_over_ranks_gives_the_serial_solution() -> None:
    U = 6.0
    model, weights = metal_on_ligand(U)

    def solved(comm: Comm | None) -> LatticeSolver:
        S = LatticeSolver(
            impurity_solvers=impurity_solver(U),
            band_integrator=BandKIntegrator(weights, beta=100),
            n_target=N_TARGET,
            comm=comm,
            **model,  # type: ignore[arg-type]
        )
        assert S.solve(tol=1e-10).converged
        return S

    expected, S = solved(None), solved(MPI.COMM_WORLD)
    assert S.qp_mu == pytest.approx(expected.qp_mu, abs=1e-8)
    assert_same_z(S, expected)
    # Each rank has its part of the bands, in the order of the ranks
    for bl in SPINS:
        bands = np.concatenate(MPI.COMM_WORLD.allgather(S.eigenvalues_qp[bl]))
        assert bands == pytest.approx(expected.eigenvalues_qp[bl], abs=1e-8)


def test_density_on_kpoints_split_over_ranks_is_the_serial_one() -> None:
    U = 6.0
    model, weights = metal_on_ligand(U)

    def density_and_energy(
        comm: Comm | None,
    ) -> tuple[dict[str, NDArray[np.inexact]], float]:
        S = LatticeSolver(
            impurity_solvers=impurity_solver(U),
            band_integrator=BandKIntegrator(weights, beta=100),
            n_target=N_TARGET,
            comm=comm,
            **model,  # type: ignore[arg-type]
        )
        assert S.solve(tol=1e-10).converged
        weights_of_rank = weights[contiguous_slice(S.comm, len(weights))]
        density_k = helpers.get_density_matrix_k(
            R_full=S.R_full,
            density_qp_k=S.density_qp_k,
            weights=weights_of_rank,
            rho_c=S.rho_c,
            projectors=S.projectors,
            comm=S.comm,
        )
        # One electron fewer than the solution, so that the projection shifts
        # the occupations
        projected = helpers.project_charge_neutral_density_matrix_k(
            density_k=density_k,
            n_target=N_TARGET - 1,
            weights=weights_of_rank,
            comm=S.comm,
        )
        energy = helpers.get_band_energy(
            S.h0_k, density_k, weights=weights_of_rank, comm=S.comm
        )
        # The parts of every rank, in the order of the ranks
        return {
            bl: np.concatenate(S.comm.allgather(rho)) for bl, rho in projected.items()
        }, energy

    (expected, expected_energy), (projected, energy) = (
        density_and_energy(None),
        density_and_energy(MPI.COMM_WORLD),
    )
    for bl in SPINS:
        assert projected[bl] == pytest.approx(expected[bl], abs=1e-8)
    assert energy == pytest.approx(expected_energy, abs=1e-8)


def test_mu_with_refits_on_kpoints_split_over_ranks_gives_the_serial_solution() -> None:
    U = 6.0
    model, weights = metal_on_ligand(U)

    def solved(comm: Comm | None) -> tuple[PhysicalMuLatticeSolver, float]:
        solver = impurity_solver(U)
        S = PhysicalMuLatticeSolver(
            impurity_solvers=solver,
            band_integrator=BandKIntegrator(weights, beta=100),
            n_target=N_TARGET,
            max_filling_error=1e-4,
            max_mu_refits=10,
            impurity_charge_susceptibility=[partial(charge_susceptibility, solver)],
            impurity_charge_predictor=[ChargePredictor(solver)],
            comm=comm,
            **model,  # type: ignore[arg-type]
        )
        assert S.solve(tol=1e-10, maxiter=300).converged
        assert S.mu is not None
        lagrangian = helpers.get_lagrangian(
            h0_kin_k=S.h0_kin_k,
            R=S.R,
            Lambda=S.Lambda,
            D=S.D,
            Lambda_c=S.Lambda_c,
            Delta_p=S.rho_qp,
            rho_f=S.rho_f,
            rho_cf=S.rho_cf,
            h_loc_energy=[float(np.real(solver.overlap(solver.h_int + solver.h0_loc)))],
            beta=100,
            mu=S.mu,
            projectors=S.projectors,
            comm=S.comm,
        )
        return S, lagrangian

    (expected, expected_lagrangian), (S, lagrangian) = (
        solved(None),
        solved(MPI.COMM_WORLD),
    )
    assert S.n_electrons == pytest.approx(N_TARGET, abs=1e-8)
    assert S.mu == pytest.approx(expected.mu, abs=1e-8)
    assert_same_z(S, expected)
    assert lagrangian == pytest.approx(expected_lagrangian, abs=1e-8)


def test_thermal_solution_on_kpoints_split_over_ranks_has_the_serial_grand_potential() -> (
    None
):
    U, T = 2.0, 0.1
    model, weights = metal_on_ligand(U)

    def solved(comm: Comm | None) -> tuple[ThermalLatticeSolver, list[float]]:
        solver = FockitThermalImpuritySolver(
            U * nc("up", 0) * nc("dn", 0),
            GF_STRUCT,
            bath_size=BATH_SIZE,
            beta=1 / T,
            **EXACT_THERMAL,
        )
        S = ThermalLatticeSolver(
            impurity_solvers=solver,
            beta=1 / T,
            band_integrator=BandKIntegrator(weights),
            n_target=N_TARGET,
            max_filling_error=1e-4,
            comm=comm,
            **model,  # type: ignore[arg-type]
        )
        assert S.solve(tol=1e-10, maxiter=300).converged
        grand_potential = helpers.get_thermal_grand_potential(
            eigenvalues=S.eigenvalues_qp,
            R=S.R,
            Lambda=S.Lambda,
            D=S.D,
            Lambda_c=S.Lambda_c,
            beta=S.beta,
            mu=S.mu,
            impurity_grand_potential=[solver.grand_potential],
            comm=S.comm,
        )
        entropy = helpers.get_thermal_entropy(
            eigenvalues=S.eigenvalues_qp,
            R=S.R,
            Lambda=S.Lambda,
            D=S.D,
            Lambda_c=S.Lambda_c,
            beta=S.beta,
            mu=S.mu,
            impurity_entropy=[solver.entropy],
            comm=S.comm,
        )
        return S, [grand_potential, entropy]

    (expected, expected_values), (S, values) = solved(None), solved(MPI.COMM_WORLD)
    assert S.mu == pytest.approx(expected.mu, abs=1e-8)
    assert_same_z(S, expected)
    assert values == pytest.approx(expected_values, abs=1e-8)
