# ruff: noqa: D100, D103

from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from fockit.algebra import OpSum, c, cdag, hc, nc, zero
from fockit.hilbert import FermionSpace, build_basis, to_matrix
from numpy.typing import NDArray
from test_common import (
    bethe_h0_k,
    build_two_orbital_complex_h0_k,
    one_band_cubic_h0_k,
    random_unitary,
    symmetrize_blocks,
)

from risb import LatticeSolver, helpers
from risb.helpers_fockit import h_int_kanamori
from risb.impurity_solvers import FockitImpuritySolver
from risb.kintegration import (
    BandKIntegrator,
    fermi_function,
    gaussian_function,
    methfessel_paxton_function,
)
from risb.types import BlockMatrix, SmearFunction

# FIXME finish helpers: lambda, r, f1, f2

abs = 1e-12
helpers_filename = Path(__file__).parent / Path("data_helpers.npz")


def test_get_h_qp(subtests: pytest.Subtests) -> None:
    with np.load(helpers_filename) as f:
        h0_k = f["h0_k"]
        eig_expected = f["eig"]
        eigenvectors_expected = f["vec"]
    R = np.zeros(shape=(2, 2))
    np.fill_diagonal(R, 1)
    Lambda = np.zeros(shape=(2, 2))
    np.fill_diagonal(Lambda, 0.5)
    h_qp = helpers.get_h_qp(R, Lambda, h0_k)
    eig, eigenvectors = np.linalg.eigh(h_qp)
    with subtests.test(msg="eigenvalues"):
        assert eig == pytest.approx(eig_expected, abs=abs)
    with subtests.test(msg="eigenvectors"):
        assert eigenvectors == pytest.approx(eigenvectors_expected, abs=abs)


def test_get_h0_kin_k_R() -> None:
    R = np.zeros(shape=(2, 2))
    np.fill_diagonal(R, 1)
    with np.load(helpers_filename) as f:
        h0_k = f["h0_k"]
        eigenvectors = f["vec"]
        h0_k_R_expected = f["h0_R"]
    h0_k_R = helpers.get_h0_kin_k_R(R, h0_k, eigenvectors)
    assert h0_k_R == pytest.approx(h0_k_R_expected, abs=abs)


def test_get_ke() -> None:
    with np.load(helpers_filename) as f:
        h0_k_R = f["h0_R"]
        eigenvectors = f["vec"]
        wks = f["wks"]
    ke = helpers.get_ke(h0_k_R, eigenvectors, wks)
    ke_expected = np.array([[-0.36035732126514364, 0], [0, -0.36035732126514364]])
    assert ke == pytest.approx(ke_expected, abs=abs)


def test_get_rho_qp() -> None:
    with np.load(helpers_filename) as f:
        eigenvectors = f["vec"]
        wks = f["wks"]
    rho_qp = helpers.get_rho_qp(eigenvectors, wks)
    rho_qp_expected = np.array([[0.30667105643085796, 0], [0, 0.30667105643085796]])
    assert rho_qp == pytest.approx(rho_qp_expected, abs=abs)


def test_outside_filling_is_the_density_of_the_orbital_in_no_cluster() -> None:
    # Two orbitals, with a k-dependent combination of them in the cluster
    n_k = 4
    rng = np.random.default_rng(2)
    U_k = np.linalg.qr(
        rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2))
    )[0]
    occupations = rng.uniform(size=(n_k, 2))
    h0_k = {"up": np.zeros((n_k, 2, 2))}
    rows = U_k.conj().swapaxes(-1, -2)
    for projectors, expected in [
        ([{"up": rows[:, :1, :]}], occupations[:, 1]),
        ([{"up": rows}], np.zeros(n_k)),
    ]:
        identities = [{"up": np.eye(P["up"].shape[-2])} for P in projectors]
        cluster_projector = helpers.upfold(identities, h0_k, projectors)
        filling = helpers.get_outside_filling_k(
            {"up": U_k}, {"up": occupations}, cluster_projector
        )
        assert filling == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(
    "smearing", [fermi_function, gaussian_function, methfessel_paxton_function]
)
def test_outside_filling_slope_is_the_derivative_of_the_outside_filling(
    smearing: SmearFunction,
) -> None:
    # Two copies of a band of three orbitals, so that every level is doubly
    # degenerate, and a projector of rank two onto the clusters
    n_k, mu = 20, 0.3
    rng = np.random.default_rng(3)
    h = rng.normal(size=(n_k, 3, 3)) + 1j * rng.normal(size=(n_k, 3, 3))
    hamiltonian = np.kron(np.eye(2), h + h.conj().swapaxes(-1, -2))
    rows = np.linalg.qr(rng.normal(size=(6, 2)) + 1j * rng.normal(size=(6, 2)))[0]
    cluster_projector = {"up": rows @ rows.conj().T}
    integrator = BandKIntegrator(smearing=smearing, beta=10)

    def outside_filling(shift: float) -> float:
        # The levels of the clusters move with the chemical potential
        bands = integrator.diagonalize(
            {"up": hamiltonian + shift * cluster_projector["up"]}
        )
        occupations = integrator.occupations(bands, mu + shift)
        return float(
            integrator.integrate(
                helpers.get_outside_filling_k(
                    bands.eigenvectors, occupations, cluster_projector
                )
            )
        )

    bands = integrator.diagonalize({"up": hamiltonian})
    slope = integrator.integrate(
        helpers.get_outside_filling_slope_k(
            bands.eigenvectors,
            integrator.occupation_divided_differences(bands, mu),
            cluster_projector,
        )
    )
    step = 1e-5
    assert slope == pytest.approx(
        (outside_filling(step) - outside_filling(-step)) / (2 * step), rel=1e-6
    )


def test_get_d() -> None:
    rho_qp = np.array([[0.19618454, 0.0], [0.0, 0.19618454]])
    ke = np.array([[-0.13447044, 0.0], [0.0, -0.13447044]])
    D = helpers.get_d(rho_qp, ke)
    D_expected = np.array([[-0.33862284815908383, 0.0], [0.0, -0.33862284815908383]])
    assert pytest.approx(D_expected, abs=abs) == D


def test_get_lambda_c() -> None:
    Lambda = np.array([[0.5, 0.0], [0.0, 0.5]])
    R = np.array([[1.0, 0.0], [0.0, 1.0]])
    rho_qp = np.array([[0.19618454, 0.0], [0.0, 0.19618454]])
    D = np.array([[-0.33862285, 0.0], [0.0, -0.33862285]])
    Lambda_c = helpers.get_lambda_c(rho_qp, R, Lambda, D)
    Lambda_c_expected = np.array(
        [[0.018138135818154377, 0.0], [0.0, 0.018138135818154377]]
    )
    assert Lambda_c == pytest.approx(Lambda_c_expected, abs=abs)


def test_get_lambda() -> None:
    # R = np.zeros(shape=(2,2))
    # np.fill_diagonal(R, 1.0)
    # Lambda = helpers.get_lambda(R, D, Lambda_c, rho_f)
    pass


def test_get_R() -> None:
    # R = helpers.get_r(rho_cf, rho_f)
    pass


def test_get_f1() -> None:
    # R = np.zeros(shape=(2,2))
    # np.fill_diagonal(R, 1.0)
    # f1 = helpers.get_f1(rho_cf, rho_qp, R)
    pass


def test_get_f2() -> None:
    # f2 = helpers.get_f2(rho_f, rho_qp)
    pass


def _complex_lattice() -> LatticeSolver:
    gf_struct = [(bl, 2) for bl in ["up", "dn"]]
    S = LatticeSolver(
        h0_k=build_two_orbital_complex_h0_k(),
        gf_struct=gf_struct,
        impurity_solvers=FockitImpuritySolver(zero(), gf_struct),
        band_integrator=BandKIntegrator(beta=40),
        n_target=2,
    )
    u = random_unitary(2, seed=4)
    for bl in ["up", "dn"]:
        S.R[0][bl] = 0.8 * u
        S.Lambda[0][bl] = u @ np.diag([-0.5, 1.0]) @ u.conj().T
    S.update_bands()
    return S


def _embedding(
    deep: float, complex_terms: bool
) -> tuple[FockitImpuritySolver, BlockMatrix, BlockMatrix]:
    # One orbital per spin with U = 2 and three bath orbitals, the last at
    # the level -deep
    B = 3
    gf_struct = [("up", 1), ("dn", 1)]
    off: NDArray[np.inexact] = (
        np.triu(np.ones((B, B)), 1) - np.tril(np.ones((B, B)), -1)
    ) * 1j
    if not complex_terms:
        off = 1 - np.eye(B)
    Lambda_c: BlockMatrix = {
        bl: np.diag([0.6, -0.3, -deep]) + 0.1 * off for bl, _ in gf_struct
    }
    D: BlockMatrix = {
        bl: np.array([[0.5], [0.3 + 0.2j * complex_terms], [0.2]])
        for bl, _ in gf_struct
    }
    solver = FockitImpuritySolver(
        2.0 * nc("up", 0) * nc("dn", 0),
        gf_struct,
        bath_size={bl: B for bl, _ in gf_struct},
    )
    solver.set_h_imp(Lambda_c, D, {bl: np.array([[-1.0]]) for bl, _ in gf_struct})
    solver.solve()
    return solver, Lambda_c, D


def test_helpers_for_full_and_empty_orbitals_are_the_rotationally_invariant_ones_elsewhere() -> (
    None
):
    S = _complex_lattice()
    rho, hole = S.rho_qp[0]["up"], S.hole_rho_qp[0]["up"]
    ke, R, Lambda = S.lopsided_ke_qp[0]["up"], S.R[0]["up"], S.Lambda[0]["up"]
    D = helpers.get_d(rho, ke)
    assert helpers.get_d_2(rho, hole, ke) == pytest.approx(D, abs=1e-12)
    assert helpers.get_lambda_c_2(
        rho, hole, S.particle_energy_qp[0]["up"], S.hole_energy_qp[0]["up"], Lambda
    ) == pytest.approx(helpers.get_lambda_c(rho, R, Lambda, D), abs=1e-12)

    solver, Lambda_c, D_imp = _embedding(2.0, complex_terms=True)
    rho_f, hole_f, rho_cf = (
        solver.get_rho_f("up"),
        solver.get_hole_rho_f("up"),
        solver.get_rho_cf("up"),
    )
    R_next = helpers.get_r(rho_cf, rho_f)
    assert helpers.get_r_2(rho_cf, rho_f, hole_f) == pytest.approx(R_next, abs=1e-12)
    # The R of the cycle, which is not the R of the impurity's density matrices
    R_in = R_next + np.array([[0.05], [-0.1j], [0.02]])
    assert helpers.get_lambda_2(
        rho_f,
        hole_f,
        solver.get_particle_energy_f("up"),
        solver.get_hole_energy_f("up"),
        Lambda_c["up"],
        R_in,
        D_imp["up"],
        rho_cf,
    ) == pytest.approx(
        helpers.get_lambda(R_in, D_imp["up"], Lambda_c["up"], rho_f), abs=1e-10
    )


def test_bath_level_of_a_filling_quasiparticle_orbital_stays_finite() -> None:
    B = 3
    gf_struct = [("up", 1), ("dn", 1)]
    bath_size = {bl: B for bl, _ in gf_struct}
    S = LatticeSolver(
        h0_k={bl: bethe_h0_k(200) for bl, _ in gf_struct},
        gf_struct=gf_struct,
        impurity_solvers=FockitImpuritySolver(zero(), gf_struct, bath_size=bath_size),
        band_integrator=BandKIntegrator(beta=200),
        bath_size=[bath_size],
        mu=0.0,
    )
    Lambda0 = S.Lambda[0]["up"].copy()
    _, vectors = np.linalg.eigh(Lambda0)
    v = vectors[:, 0]
    levels = []
    for depth in [1e2, 1e4, 1e6]:
        S.Lambda = [dict.fromkeys(["up", "dn"], Lambda0 - depth * np.outer(v, v))]
        S.update_bands()
        Lambda_c = helpers.get_lambda_c_2(
            S.rho_qp[0]["up"],
            S.hole_rho_qp[0]["up"],
            S.particle_energy_qp[0]["up"],
            S.hole_energy_qp[0]["up"],
            S.Lambda[0]["up"],
        )
        levels.append(v @ Lambda_c.T @ v)
    # The orbital fills as 1 / depth^2, and its bath level tends to a limit
    assert -10 < levels[2] < 10
    assert levels[2] == pytest.approx(levels[1], abs=1e-3)


def test_quasiparticle_level_of_a_filling_auxiliary_orbital_stays_finite() -> None:
    levels = []
    for deep in [1e3, 1e5, 1e7]:
        solver, Lambda_c, D = _embedding(deep, complex_terms=False)
        rho_f, hole_f, rho_cf = (
            solver.get_rho_f("up"),
            solver.get_hole_rho_f("up"),
            solver.get_rho_cf("up"),
        )
        R = helpers.get_r_2(rho_cf, rho_f, hole_f)
        Lambda = helpers.get_lambda_2(
            rho_f,
            hole_f,
            solver.get_particle_energy_f("up"),
            solver.get_hole_energy_f("up"),
            Lambda_c["up"],
            R,
            D["up"],
            rho_cf,
        )
        vectors = np.linalg.eigh(rho_f)[1]
        levels.append(float(np.real(vectors[:, -1].conj() @ Lambda @ vectors[:, -1])))
    assert -10 < levels[2] < 10
    assert levels[2] == pytest.approx(levels[1], abs=1e-4)


def test_get_h0_kin_k_removes_local_terms_with_complex_projector() -> None:
    rng = np.random.default_rng(0)
    h0_k = {"up": rng.random((4, 2, 2))}
    P = np.array([[1j, 0]])
    h0_kin_k = helpers.get_h0_kin_k(h0_k, [{"up": P}])
    h0_loc = (P @ h0_k["up"] @ P.conj().T).mean(axis=0)
    assert h0_kin_k["up"] == pytest.approx(h0_k["up"] - P.conj().T @ h0_loc @ P)


def assert_lagrangian_is_stationary(
    S: LatticeSolver,
    impurity_solvers: list[FockitImpuritySolver],
    band_integrator: BandKIntegrator,
) -> None:
    assert S.qp_mu is not None
    mu = S.qp_mu
    variables = {
        "R": S.R,
        "Lambda": S.Lambda,
        "D": S.D,
        "Lambda_c": S.Lambda_c,
        "Delta_p": S.rho_qp,
    }
    h_loc_energy = [
        float(np.real(s.overlap(s.h_int + s.h0_loc))) for s in impurity_solvers
    ]

    def lagrangian(name: str, i: int, bl: str, E: NDArray[np.inexact]) -> float:
        shifted = [dict(cluster) for cluster in variables[name]]
        shifted[i][bl] = shifted[i][bl] + E
        v = {**variables, name: shifted}
        return helpers.get_lagrangian(
            h0_kin_k=S.h0_kin_k,
            R=v["R"],
            Lambda=v["Lambda"],
            D=v["D"],
            Lambda_c=v["Lambda_c"],
            Delta_p=v["Delta_p"],
            rho_f=S.rho_f,
            rho_cf=S.rho_cf,
            h_loc_energy=h_loc_energy,
            beta=band_integrator.beta,
            mu=mu,
            projectors=S.projectors,
            gf_struct_mapping=S.gf_struct_mapping,
            impurity_entropy=[s.entropy for s in impurity_solvers],
        )

    # R and D are general matrices, Lambda, Lambda_c and Delta_p Hermitian.
    # Ghost orbitals can be nearly full or empty, where sqrt(Delta_p (1 -
    # Delta_p)) is steep, so the step is small
    step = 1e-7
    for name in variables:
        for i in range(S.n_clusters):
            for bl, _ in S.gf_struct[i]:
                shape = variables[name][i][bl].shape
                for a, b in np.ndindex(shape):
                    for phase in [1, 1j]:
                        E = np.zeros(shape, dtype=complex)
                        E[a, b] = phase
                        if name not in ("R", "D"):
                            E = E + E.conj().T
                        derivative = (
                            lagrangian(name, i, bl, step * E)
                            - lagrangian(name, i, bl, -step * E)
                        ) / (2 * step)
                        assert derivative == pytest.approx(0, abs=1e-7), (
                            name,
                            i,
                            bl,
                            a,
                            b,
                        )


def test_converged_solution_is_a_stationary_point_of_the_lagrangian() -> None:
    U, J = 3.0, 0.6
    Up = U - 2 * J
    h_int = h_int_kanamori(
        ["up", "dn"],
        2,
        U=(Up - J) * (1 - np.eye(2)),
        Uprime=U * np.eye(2) + Up * (1 - np.eye(2)),
        J_hund=J,
    )
    gf_struct = [(bl, 2) for bl in ["up", "dn"]]
    band_integrator = BandKIntegrator(beta=40)
    impurity_solver = FockitImpuritySolver(h_int, gf_struct)
    S = LatticeSolver(
        h0_k=build_two_orbital_complex_h0_k(),
        gf_struct=gf_struct,
        impurity_solvers=impurity_solver,
        band_integrator=band_integrator,
        n_target=2,
    )
    # A quasiparticle basis rotated away from R = 1
    u = random_unitary(2, seed=1)
    for bl, _ in gf_struct:
        S.Lambda[0][bl] = 1.5 * np.eye(2)
        S.R[0][bl] = u.conj().T
    assert S.solve(tol=1e-8).converged
    assert_lagrangian_is_stationary(S, [impurity_solver], band_integrator)


def test_converged_solution_with_a_thermal_impurity_is_a_stationary_point_of_the_lagrangian() -> (
    None
):
    # At this temperature the excited states of the impurity problem change
    # the solution
    U, J = 3.0, 0.6
    Up = U - 2 * J
    h_int = h_int_kanamori(
        ["up", "dn"],
        2,
        U=(Up - J) * (1 - np.eye(2)),
        Uprime=U * np.eye(2) + Up * (1 - np.eye(2)),
        J_hund=J,
    )
    gf_struct = [(bl, 2) for bl in ["up", "dn"]]
    beta = 20
    band_integrator = BandKIntegrator(beta=beta)
    impurity_solver = FockitImpuritySolver(h_int, gf_struct, beta=beta)
    S = LatticeSolver(
        h0_k=build_two_orbital_complex_h0_k(),
        gf_struct=gf_struct,
        impurity_solvers=impurity_solver,
        band_integrator=band_integrator,
        n_target=2,
    )
    for bl, _ in gf_struct:
        S.Lambda[0][bl] = 1.5 * np.eye(2)
    assert S.solve(tol=1e-8).converged
    assert impurity_solver.entropy > 0.01
    assert_lagrangian_is_stationary(S, [impurity_solver], band_integrator)


def test_converged_solution_with_several_clusters_is_a_stationary_point_of_the_lagrangian() -> (
    None
):
    # One band on a cell of two sites, with a cluster on each site. The
    # hopping along y and z is larger on site 0, so the sites are inequivalent
    h0_k = one_band_cubic_h0_k(6, supercell=True)
    h0_k[:, 0, 0] *= 1.3
    spin_names = ["up", "dn"]
    gf_struct = [[(bl, 1) for bl in spin_names]] * 2
    impurity_solvers = [
        FockitImpuritySolver(4 * nc("up", 0) * nc("dn", 0), gf) for gf in gf_struct
    ]
    band_integrator = BandKIntegrator(beta=40)
    S = LatticeSolver(
        h0_k=dict.fromkeys(spin_names, h0_k),
        gf_struct=gf_struct,
        impurity_solvers=impurity_solvers,
        band_integrator=band_integrator,
        projectors=[
            dict.fromkeys(spin_names, np.array([[1.0, 0.0]])),
            dict.fromkeys(spin_names, np.array([[0.0, 1.0]])),
        ],
        n_target=2,
    )
    for i in range(2):
        for bl in spin_names:
            S.Lambda[i][bl] = np.array([[2.0]])
    assert S.solve(tol=1e-8).converged
    assert_lagrangian_is_stationary(S, impurity_solvers, band_integrator)


def test_completely_full_orbital_is_decoupled_and_the_rest_is_unchanged() -> None:
    rho = np.diag([1.0, 0.3])
    # No correlation between the physical orbitals and the full orbital a = 0
    rho_cf = np.array([[0.0, 0.2], [0.0, 0.1]])
    ke = np.array([[0.4, 0.3], [0.1, 0.2]])
    R = helpers.get_r(rho_cf, rho)
    D = helpers.get_d(rho, ke)
    Lambda_c = helpers.get_lambda_c(rho, R, np.diag([0.5, -0.2]), D)
    Lambda = helpers.get_lambda(R, D, Lambda_c, rho)
    for A in [R, D, Lambda_c, Lambda]:
        assert np.all(np.isfinite(A))
    assert R[0] == pytest.approx(np.zeros(2), abs=1e-12)
    assert D[0] == pytest.approx(np.zeros(2), abs=1e-12)
    assert R[1] == pytest.approx(rho_cf[:, 1] / np.sqrt(0.3 * 0.7), abs=1e-12)
    assert D[1] == pytest.approx(ke[:, 1] / np.sqrt(0.3 * 0.7), abs=1e-12)


def test_converged_solution_with_an_orbital_in_no_cluster_is_a_stationary_point_of_the_lagrangian() -> (
    None
):
    # One band on a cell of two sites, with a cluster on site 0 only
    spin_names = ["up", "dn"]
    gf_struct = [[(bl, 1) for bl in spin_names]]
    impurity_solvers = [
        FockitImpuritySolver(4 * nc("up", 0) * nc("dn", 0), gf_struct[0])
    ]
    band_integrator = BandKIntegrator(beta=40)
    S = LatticeSolver(
        h0_k=dict.fromkeys(spin_names, one_band_cubic_h0_k(6, supercell=True)),
        gf_struct=gf_struct,
        impurity_solvers=impurity_solvers,
        band_integrator=band_integrator,
        projectors=[dict.fromkeys(spin_names, np.array([[1.0, 0.0]]))],
        n_target=2,
    )
    for bl in spin_names:
        S.Lambda[0][bl] = np.array([[2.0]])
    assert S.solve(tol=1e-8).converged
    assert_lagrangian_is_stationary(S, impurity_solvers, band_integrator)


def test_converged_solution_with_ghosts_is_a_stationary_point_of_the_lagrangian() -> (
    None
):
    # One band on a cell of two sites, with three quasiparticles per spin on
    # site 0 and site 1 in no cluster
    spin_names = ["up", "dn"]
    gf_struct = [[(bl, 1) for bl in spin_names]]
    bath_size = [dict.fromkeys(spin_names, 3)]
    impurity_solvers = [
        FockitImpuritySolver(
            4 * nc("up", 0) * nc("dn", 0), gf_struct[0], bath_size=bath_size[0]
        )
    ]
    band_integrator = BandKIntegrator(beta=40)
    S = LatticeSolver(
        h0_k=dict.fromkeys(spin_names, one_band_cubic_h0_k(6, supercell=True)),
        gf_struct=gf_struct,
        impurity_solvers=impurity_solvers,
        band_integrator=band_integrator,
        projectors=[dict.fromkeys(spin_names, np.array([[1.0, 0.0]]))],
        bath_size=bath_size,
        n_target=2,
    )
    assert S.solve(tol=1e-8).converged
    assert S.self_consistency_error < 1e-8
    assert_lagrangian_is_stationary(S, impurity_solvers, band_integrator)


@pytest.mark.parametrize(
    ("n_clusters", "n_qp", "T"),
    # With ghosts the cycle does not converge in this model above T ~ 0.03
    [(2, 1, 0.1), (1, 1, 0.1), (1, 3, 0.025)],
    ids=["every site", "a site in no cluster", "ghosts on a site"],
)
def test_entropy_is_minus_the_temperature_derivative_of_the_lagrangian(
    n_clusters: int, n_qp: int, T: float
) -> None:
    # One band on a cell of two sites, a cluster on each site or on site 0
    # only, with thermal impurity problems. At fixed chemical potential the
    # Lagrangian at a solution is the grand potential
    spin_names = ["up", "dn"]
    U, mu = 2.0, 1.0
    h0_k = dict.fromkeys(spin_names, one_band_cubic_h0_k(4, supercell=True))
    sites = [
        dict.fromkeys(spin_names, np.array([[1.0, 0.0]])),
        dict.fromkeys(spin_names, np.array([[0.0, 1.0]])),
    ]

    def solve(beta: float) -> tuple[float, float]:
        gf_struct = [[(bl, 1) for bl in spin_names]] * n_clusters
        bath_size = [dict.fromkeys(spin_names, n_qp)] * n_clusters
        impurity_solvers = [
            FockitImpuritySolver(
                U * nc("up", 0) * nc("dn", 0), gf, beta=beta, bath_size=bath_size[0]
            )
            for gf in gf_struct
        ]
        S = LatticeSolver(
            h0_k=h0_k,
            gf_struct=gf_struct,
            impurity_solvers=impurity_solvers,
            band_integrator=BandKIntegrator(beta=beta),
            projectors=sites[:n_clusters],
            bath_size=bath_size,
            mu=mu,
        )
        for i in range(n_clusters):
            for bl in spin_names:
                S.Lambda[i][bl] = S.Lambda[i][bl] + mu * np.eye(n_qp)
        assert S.solve(tol=1e-12).converged
        impurity_entropy = [s.entropy for s in impurity_solvers]
        lagrangian = helpers.get_lagrangian(
            h0_kin_k=S.h0_kin_k,
            R=S.R,
            Lambda=S.Lambda,
            D=S.D,
            Lambda_c=S.Lambda_c,
            Delta_p=S.rho_qp,
            rho_f=S.rho_f,
            rho_cf=S.rho_cf,
            h_loc_energy=[
                float(np.real(s.overlap(s.h_int + s.h0_loc))) for s in impurity_solvers
            ],
            beta=beta,
            mu=mu,
            projectors=S.projectors,
            gf_struct_mapping=S.gf_struct_mapping,
            impurity_entropy=impurity_entropy,
        )
        entropy = helpers.get_entropy(
            eigenvalues=S.eigenvalues_qp,
            beta=beta,
            mu=mu,
            impurity_entropy=impurity_entropy,
        )
        return lagrangian, entropy

    dT = 1e-3 * T
    lagrangian_minus, _ = solve(1 / (T - dT))
    _, entropy = solve(1 / T)
    lagrangian_plus, _ = solve(1 / (T + dT))
    assert entropy == pytest.approx(
        -(lagrangian_plus - lagrangian_minus) / (2 * dT), abs=1e-5
    )


def solved_lattice(
    model: str,
) -> tuple[LatticeSolver, list[FockitImpuritySolver], BandKIntegrator, int]:
    spin_names = ["up", "dn"]
    if model == "complex":
        U, J = 3.0, 0.6
        Up = U - 2 * J
        h_int = h_int_kanamori(
            spin_names,
            2,
            U=(Up - J) * (1 - np.eye(2)),
            Uprime=U * np.eye(2) + Up * (1 - np.eye(2)),
            J_hund=J,
        )
        gf_struct = [[(bl, 2) for bl in spin_names]]
        impurity_solvers = [FockitImpuritySolver(h_int, gf_struct[0])]
        h0_k = build_two_orbital_complex_h0_k()
        projectors = None
        n_target, start = 2, 1.5 * np.eye(2)
        bath_size = None
    else:
        # One band on a cell of two sites, with a cluster on site 0 only. The
        # cluster has three quasiparticles per spin in the model "ghosts"
        n_qp = 3 if model == "ghosts" else 1
        gf_struct = [[(bl, 1) for bl in spin_names]]
        bath_size = [dict.fromkeys(spin_names, n_qp)]
        impurity_solvers = [
            FockitImpuritySolver(
                2 * nc("up", 0) * nc("dn", 0), gf_struct[0], bath_size=bath_size[0]
            )
        ]
        h0_k = dict.fromkeys(spin_names, one_band_cubic_h0_k(4, supercell=True))
        projectors = [dict.fromkeys(spin_names, np.array([[1.0, 0.0]]))]
        n_target, start = 2, np.eye(n_qp)
    band_integrator = BandKIntegrator(beta=40)
    S = LatticeSolver(
        h0_k=h0_k,
        gf_struct=gf_struct,
        impurity_solvers=impurity_solvers,
        band_integrator=band_integrator,
        projectors=projectors,
        bath_size=bath_size,
        n_target=n_target,
    )
    for bl in spin_names:
        S.Lambda[0][bl] = S.Lambda[0][bl] + start
    assert S.solve(tol=1e-12).converged
    return S, impurity_solvers, band_integrator, n_target


@pytest.mark.parametrize("model", ["complex", "a site in no cluster", "ghosts"])
def test_density_matrix_k_has_the_local_density_of_each_impurity(model: str) -> None:
    S, _, _, n_target = solved_lattice(model)
    density = helpers.get_density_matrix_k(
        R_full=S.R_full,
        density_qp_k=S.density_qp_k,
        weights=S.band_integrator.weights,
        rho_c=S.rho_c,
        projectors=S.projectors,
    )
    assert sum(np.trace(rho.mean(axis=0)).real for rho in density.values()) == (
        pytest.approx(n_target, abs=1e-10)
    )
    for bl, rho in density.items():
        assert rho == pytest.approx(np.swapaxes(rho.conj(), -1, -2), abs=1e-12)
        P = np.eye(rho.shape[-1]) if S.projectors is None else S.projectors[0][bl]
        local = np.mean(P @ rho @ np.swapaxes(P.conj(), -1, -2), axis=0)
        # <c^dag_b c_a>, the transpose of rho_c
        assert local == pytest.approx(S.rho_c[0][bl].T, abs=1e-10)


def test_charge_projection_preserves_converged_risb_density() -> None:
    S, _, _, n_target = solved_lattice("complex")
    density = helpers.get_density_matrix_k(
        R_full=S.R_full,
        density_qp_k=S.density_qp_k,
        weights=S.band_integrator.weights,
        rho_c=S.rho_c,
        projectors=S.projectors,
    )
    projected = helpers.project_charge_neutral_density_matrix_k(
        density_k=density, n_target=n_target, weights=S.band_integrator.weights
    )
    for bl, rho in density.items():
        assert projected[bl] == pytest.approx(rho, abs=1e-10)


def test_charge_projection_neutralizes_an_unconverged_risb_density() -> None:
    S, _, _, n_target = solved_lattice("a site in no cluster")
    for cluster in S.Lambda:
        for bl, value in cluster.items():
            cluster[bl] = value + 0.4 * np.eye(value.shape[0])
    S.one_cycle()
    weights = S.band_integrator.weights
    density = helpers.get_density_matrix_k(
        R_full=S.R_full,
        density_qp_k=S.density_qp_k,
        weights=weights,
        rho_c=S.rho_c,
        projectors=S.projectors,
    )
    original = {bl: rho.copy() for bl, rho in density.items()}
    charge = sum(
        np.average(np.trace(rho, axis1=-2, axis2=-1).real, weights=weights)
        for rho in density.values()
    )
    assert charge != pytest.approx(n_target, abs=1e-3)
    projected = helpers.project_charge_neutral_density_matrix_k(
        density_k=density, n_target=n_target, weights=weights
    )
    assert sum(
        np.average(np.trace(rho, axis1=-2, axis2=-1).real, weights=weights)
        for rho in projected.values()
    ) == pytest.approx(n_target, abs=1e-12)
    for bl, rho in projected.items():
        assert rho == pytest.approx(np.swapaxes(rho.conj(), -1, -2), abs=1e-12)
        occupations = np.linalg.eigvalsh(rho)
        assert occupations.min() >= -1e-12
        assert occupations.max() <= 1 + 1e-12
        assert density[bl] == pytest.approx(original[bl], abs=0)


def test_charge_projection_returns_the_nearest_density() -> None:
    weights = np.array([1.0, 3.0])
    # Two mixed orbitals and one spectator, with excess and negative occupations.
    rotations = np.stack([random_unitary(2, seed) for seed in (12, 13)])
    density = {
        "up": (rotations * np.array([[-0.2, 0.3], [0.4, 1.2]])[:, None, :])
        @ np.swapaxes(rotations.conj(), -1, -2),
        "dn": np.array([[[0.5]], [[0.9]]]),
    }
    expected = {
        "up": (rotations * np.array([[0.0, 0.2], [0.3, 1.0]])[:, None, :])
        @ np.swapaxes(rotations.conj(), -1, -2),
        "dn": np.array([[[0.4]], [[0.8]]]),
    }
    target = 1.725
    projected = helpers.project_charge_neutral_density_matrix_k(
        density_k=density, n_target=target, weights=weights
    )
    for bl, rho in expected.items():
        assert projected[bl] == pytest.approx(rho, abs=1e-12)


def test_charge_projection_handles_an_empty_window() -> None:
    density = {"up": np.array([[[0.7, 0.2j], [-0.2j, 1.1]]])}
    projected = helpers.project_charge_neutral_density_matrix_k(
        density_k=density, n_target=0
    )
    assert projected["up"] == pytest.approx(np.zeros((1, 2, 2)), abs=1e-12)


def test_charge_projection_handles_a_full_window() -> None:
    rng = np.random.default_rng(9)
    rho = rng.normal(size=(3, 4, 4)) + 1j * rng.normal(size=(3, 4, 4))
    rho = 0.5 * (rho + np.swapaxes(rho.conj(), -1, -2))
    projected = helpers.project_charge_neutral_density_matrix_k(
        density_k={"up": rho}, n_target=4, weights=rng.random(3)
    )
    assert projected["up"] == pytest.approx(
        np.broadcast_to(np.eye(4), rho.shape), abs=1e-12
    )


@pytest.mark.parametrize("model", ["complex", "a site in no cluster", "ghosts"])
def test_band_and_interaction_energy_is_the_energy_of_risb(model: str) -> None:
    S, impurity_solvers, band_integrator, n_target = solved_lattice(model)
    assert S.qp_mu is not None
    density = helpers.get_density_matrix_k(
        R_full=S.R_full,
        density_qp_k=S.density_qp_k,
        weights=S.band_integrator.weights,
        rho_c=S.rho_c,
        projectors=S.projectors,
    )
    energy = helpers.get_band_energy(S.h0_k, density) + sum(
        float(np.real(s.overlap(s.h_int))) for s in impurity_solvers
    )
    # The grand potential plus mu N plus T S
    lagrangian = helpers.get_lagrangian(
        h0_kin_k=S.h0_kin_k,
        R=S.R,
        Lambda=S.Lambda,
        D=S.D,
        Lambda_c=S.Lambda_c,
        Delta_p=S.rho_qp,
        rho_f=S.rho_f,
        rho_cf=S.rho_cf,
        h_loc_energy=[
            float(np.real(s.overlap(s.h_int + s.h0_loc))) for s in impurity_solvers
        ],
        beta=band_integrator.beta,
        mu=S.qp_mu,
        projectors=S.projectors,
    )
    entropy = helpers.get_entropy(
        eigenvalues=S.eigenvalues_qp,
        beta=band_integrator.beta,
        mu=S.qp_mu,
        impurity_entropy=[s.entropy for s in impurity_solvers],
    )
    assert energy == pytest.approx(
        lagrangian + S.qp_mu * n_target + entropy / band_integrator.beta,
        abs=1e-8,
    )


def test_ghost_projectors_without_ghosts_are_the_projectors() -> None:
    h0_k = {"up": np.zeros((4, 3, 3))}
    U_k = np.linalg.qr(np.random.default_rng(1).normal(size=(4, 3, 3)) + 0j)[0]
    for projectors in [
        [{"up": np.array([[1.0, 0, 0]])}, {"up": np.array([[0, 1.0, 0]])}],
        [{"up": U_k[:, :2, :]}],
    ]:
        bath_size = [{"up": P["up"].shape[-2]} for P in projectors]
        projectors_qp = helpers.get_ghost_projectors(h0_k, bath_size, projectors)
        for P, P_qp in zip(projectors, projectors_qp, strict=True):
            assert P_qp["up"] == pytest.approx(P["up"], abs=abs)


@pytest.mark.parametrize("k_dependent", [False, True])
def test_upfolded_ghost_quasiparticle_hamiltonian_has_the_ghost_risb_form(
    k_dependent: bool,
) -> None:
    # A two-site cell with site 0 in a cluster of 3 quasiparticles and site 1 in
    # no cluster. In the quasiparticle space (site 0, site 1, ghost 1, ghost 2)
    # H_qp is T eps T^dag + Lambda on (site 0, ghost 1, ghost 2), with T the
    # rows of R on those orbitals and the identity on site 1
    rng = np.random.default_rng(2)
    n_k = 5
    eps = rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2))
    eps = eps + np.swapaxes(eps.conj(), -1, -2)
    R = rng.normal(size=(3, 1)) + 1j * rng.normal(size=(3, 1))
    Lambda = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))
    Lambda = Lambda + Lambda.conj().T
    cluster = [0, 2, 3]
    T = np.zeros((4, 2), complex)
    T[cluster, 0] = R[:, 0]
    T[1, 1] = 1
    expected = T @ eps @ T.conj().T
    expected[:, *np.ix_(cluster, cluster)] += Lambda
    # The same Hamiltonian in a basis of the cell that rotates with k
    U = np.eye(2)
    if k_dependent:
        U = np.linalg.qr(
            rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2))
        )[0]
    U_dag = np.swapaxes(U.conj(), -1, -2)
    h0_k = {"up": U @ eps @ U_dag}
    projectors = [{"up": np.array([[1.0, 0.0]]) @ U_dag}]
    projectors_qp = helpers.get_ghost_projectors(h0_k, [{"up": 3}], projectors)
    R_padded = np.hstack([R, np.zeros((3, 2))])
    R_full = helpers.upfold([{"up": R_padded}], h0_k, projectors_qp, outside=1)["up"]
    Lambda_full = helpers.upfold([{"up": Lambda}], h0_k, projectors_qp)["up"]
    assert R_full[..., 2:] == pytest.approx(np.zeros_like(R_full[..., 2:]), abs=abs)
    h_qp = helpers.get_h_qp(R_full[..., :2], Lambda_full, h0_k["up"])
    assert np.linalg.eigvalsh(h_qp) == pytest.approx(
        np.linalg.eigvalsh(expected), abs=abs
    )


def test_self_energy_with_ghosts_gives_the_green_function_at_every_k() -> None:
    rng = np.random.default_rng(3)
    n_orb, n_qp = 2, 6
    R = rng.normal(size=(n_qp, n_orb)) + 1j * rng.normal(size=(n_qp, n_orb))
    Lambda = rng.normal(size=(n_qp, n_qp)) + 1j * rng.normal(size=(n_qp, n_qp))
    Lambda = Lambda + Lambda.conj().T
    h0_kin_k = rng.normal(size=(4, n_orb, n_orb)) + 1j * rng.normal(
        size=(4, n_orb, n_orb)
    )
    h0_kin_k = h0_kin_k + np.swapaxes(h0_kin_k.conj(), -1, -2)
    h0_loc = np.diag([0.2, -0.1])
    mu = 0.3
    omega = np.array([0.4 + 0.1j, -1.3 + 0.05j, 2.5j])
    sigma = helpers.get_sigma_w(omega, R, Lambda, mu, h0_loc)
    z = (omega + mu)[:, None, None, None]
    G = np.linalg.inv(z * np.eye(n_orb) - h0_kin_k - h0_loc - sigma[:, None])
    G_qp = np.linalg.inv(z * np.eye(n_qp) - R @ h0_kin_k @ R.conj().T - Lambda)
    assert pytest.approx(R.conj().T @ G_qp @ R, abs=abs) == G


def test_self_energy_without_ghosts_is_linear_in_frequency() -> None:
    rng = np.random.default_rng(4)
    R = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
    Lambda = np.diag([0.3, -0.2])
    h0_loc = np.diag([0.1, 0.0])
    mu = 0.2
    # Includes w + mu at the eigenvalues of Lambda
    omega = np.array([0.1, -0.4, 1.7, 0.5j])
    Z_inv = np.linalg.inv(R.conj().T @ R)
    R_inv = np.linalg.inv(R)
    expected = (
        (np.eye(2) - Z_inv) * (omega + mu)[:, None, None]
        + R_inv @ Lambda @ R_inv.conj().T
        - h0_loc
    )
    assert helpers.get_sigma_w(omega, R, Lambda, mu, h0_loc) == pytest.approx(
        expected, abs=abs
    )


@pytest.mark.parametrize(("n_orb", "n_qp"), [(2, 2), (2, 6)])
def test_quasiparticle_weight_is_set_by_the_slope_of_the_self_energy(
    n_orb: int, n_qp: int
) -> None:
    rng = np.random.default_rng(5)
    R = rng.normal(size=(n_qp, n_orb)) + 1j * rng.normal(size=(n_qp, n_orb))
    Lambda = rng.normal(size=(n_qp, n_qp)) + 1j * rng.normal(size=(n_qp, n_qp))
    Lambda = Lambda + Lambda.conj().T
    mu, h = 0.3, 1e-5
    slope = (
        helpers.get_sigma_w(h, R, Lambda, mu) - helpers.get_sigma_w(-h, R, Lambda, mu)
    ) / (2 * h)
    Z = helpers.get_z(R, Lambda, mu)
    assert pytest.approx(np.linalg.inv(np.eye(n_orb) - slope), abs=1e-8) == Z


def test_green_functions_do_not_depend_on_the_quasiparticle_basis() -> None:
    U, J = 3.0, 0.6
    Up = U - 2 * J
    h_int = h_int_kanamori(
        ["up", "dn"],
        2,
        U=(Up - J) * (1 - np.eye(2)),
        Uprime=U * np.eye(2) + Up * (1 - np.eye(2)),
        J_hund=J,
    )
    gf_struct = [(bl, 2) for bl in ["up", "dn"]]
    h0_k = build_two_orbital_complex_h0_k(nkx=6)
    band_integrator = BandKIntegrator(beta=40)
    S = LatticeSolver(
        h0_k=h0_k,
        gf_struct=gf_struct,
        impurity_solvers=FockitImpuritySolver(h_int, gf_struct),
        band_integrator=band_integrator,
        n_target=2,
    )
    for bl, _ in gf_struct:
        S.Lambda[0][bl] = 1.5 * np.eye(2)
    S.solve(tol=1e-10)
    assert S.qp_mu is not None
    mu = S.qp_mu
    # Matsubara frequencies
    iw = 1j * (2 * np.arange(32) + 1) * np.pi / 40

    def green_functions(
        R: BlockMatrix, Lambda: BlockMatrix
    ) -> tuple[BlockMatrix, BlockMatrix, BlockMatrix]:
        sigma = {
            bl: helpers.get_sigma_w(iw, R[bl], Lambda[bl], mu, S.h0_loc_matrix[0][bl])
            for bl, _ in gf_struct
        }
        g0 = helpers.get_g0_k_w(iw, h0_k, mu)
        g_dyson = {
            bl: np.linalg.inv(np.linalg.inv(g0[bl]) - sigma[bl][None])
            for bl, _ in gf_struct
        }
        g_qp = helpers.get_g_k_w(iw, R, Lambda, S.h0_kin_k, mu)
        return (
            sigma,
            helpers.get_g_w_loc(g_dyson)[0],
            helpers.get_g_w_loc(g_qp)[0],
        )

    u = random_unitary(2, seed=4)
    sigma, g_dyson, g_qp = green_functions(S.R[0], S.Lambda[0])
    sigma_rotated, g_dyson_rotated, g_qp_rotated = green_functions(
        {bl: u.conj().T @ S.R[0][bl] for bl, _ in gf_struct},
        {bl: u.conj().T @ S.Lambda[0][bl] @ u for bl, _ in gf_struct},
    )
    for bl, _ in gf_struct:
        assert sigma_rotated[bl] == pytest.approx(sigma[bl], abs=1e-10)
        assert g_dyson[bl] == pytest.approx(g_qp[bl], abs=1e-10)
        assert g_dyson_rotated[bl] == pytest.approx(g_qp_rotated[bl], abs=1e-10)


def test_green_function_with_ghosts_and_projectors_is_dyson_with_the_upfolded_self_energy() -> (
    None
):
    # A two-orbital and a one-orbital cluster, both with three quasiparticles
    # per orbital, in a basis that rotates with k, and an orbital in no cluster
    rng = np.random.default_rng(7)
    n_k, n_band = 5, 4
    h0 = rng.normal(size=(n_k, n_band, n_band)) + 1j * rng.normal(
        size=(n_k, n_band, n_band)
    )
    h0_k = {"up": h0 + np.swapaxes(h0.conj(), -1, -2)}
    U = np.linalg.qr(
        rng.normal(size=(n_k, n_band, n_band))
        + 1j * rng.normal(size=(n_k, n_band, n_band))
    )[0]
    projectors = [{"up": U[:, 0:2, :]}, {"up": U[:, 2:3, :]}]
    R, Lambda, h0_loc = [], [], []
    for P in projectors:
        n_orb = P["up"].shape[-2]
        n_qp = 3 * n_orb
        R.append({"up": rng.normal(size=(n_qp, n_orb)) + 0.5j})
        L = rng.normal(size=(n_qp, n_qp)) + 1j * rng.normal(size=(n_qp, n_qp))
        Lambda.append({"up": L + L.conj().T})
        h0_loc.append(helpers.get_h0_loc_matrix(h0_k["up"], P["up"]))
    h0_kin_k = helpers.get_h0_kin_k(h0_k, projectors)
    projectors_qp = helpers.get_ghost_projectors(
        h0_kin_k, [{"up": R_i["up"].shape[0]} for R_i in R], projectors
    )
    R_full, Lambda_full = helpers.upfold_r_lambda(R, Lambda, h0_kin_k, projectors_qp)
    mu = 0.2
    omega = np.array([0.3 + 0.15j, -1.0 + 0.05j, 2.0j])
    g = helpers.get_g_k_w(omega, R_full, Lambda_full, h0_kin_k, mu)["up"]
    g0 = helpers.get_g0_k_w(omega, h0_k, mu)["up"]
    for w, z in enumerate(omega):
        sigma = [
            {"up": helpers.get_sigma_w(z, R[i]["up"], Lambda[i]["up"], mu, h0_loc[i])}
            for i in range(2)
        ]
        sigma_k = helpers.upfold(sigma, h0_k, projectors)["up"]
        g_dyson = np.linalg.inv(np.linalg.inv(g0[:, w]) - sigma_k)
        assert g[:, w] == pytest.approx(g_dyson, abs=abs)


def test_local_green_function_does_not_depend_on_a_basis_that_rotates_with_k() -> None:
    # A two-site cell with a cluster on site 0, three quasiparticles per
    # orbital, and site 1 in no cluster
    rng = np.random.default_rng(8)
    n_k = 5
    eps = rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2))
    eps = eps + np.swapaxes(eps.conj(), -1, -2)
    R = [{"up": rng.normal(size=(3, 1)) + 0.3j}]
    L = rng.normal(size=(3, 3))
    Lambda = [{"up": L + L.T}]
    omega = np.array([0.4 + 0.1j, 1.5j])
    U = np.linalg.qr(rng.normal(size=(n_k, 2, 2)) + 1j * rng.normal(size=(n_k, 2, 2)))[
        0
    ]
    g_w_loc = []
    for basis in [np.eye(2), U]:
        basis_dag = np.swapaxes(basis.conj(), -1, -2)
        h0_k = {"up": basis @ eps @ basis_dag}
        projectors = [{"up": np.array([[1.0, 0.0]]) @ basis_dag}]
        h0_kin_k = helpers.get_h0_kin_k(h0_k, projectors)
        projectors_qp = helpers.get_ghost_projectors(h0_kin_k, [{"up": 3}], projectors)
        R_full, Lambda_full = helpers.upfold_r_lambda(
            R, Lambda, h0_kin_k, projectors_qp
        )
        g = helpers.get_g_k_w(omega, R_full, Lambda_full, h0_kin_k, mu=0.1)
        g_w_loc.append(helpers.get_g_w_loc(g, projectors)[0]["up"])
    assert g_w_loc[1] == pytest.approx(g_w_loc[0], abs=abs)


def test_quadratic_embedding_is_the_exact_thermal_state_over_all_particle_numbers() -> (
    None
):
    # Compare with the Hamiltonian written out with fockit and diagonalized in
    # the whole Fock space of the quasiparticles f and bath orbitals b
    M, nu, beta, mu = 3, 2, 3.0, 0.3
    rng = np.random.default_rng(0)

    def hermitian() -> NDArray[np.complex128]:
        A: NDArray[np.complex128] = rng.normal(size=(M, M)) + 1j * rng.normal(
            size=(M, M)
        )
        return 0.5 * (A + A.conj().T)

    R = rng.normal(size=(M, nu)) + 1j * rng.normal(size=(M, nu))
    D = rng.normal(size=(M, nu)) + 1j * rng.normal(size=(M, nu))
    Lambda = hermitian()
    Lambda_c = hermitian()

    f = [("f", a) for a in range(M)]
    b = [("b", a) for a in range(M)]
    W = D @ R.T
    coupling = zero()
    for i in range(M):
        for j in range(M):
            coupling += complex(W[i, j]) * cdag(*f[j]) * c(*b[i])
    H: OpSum = coupling + hc(coupling)
    for i in range(M):
        for j in range(M):
            H += complex(Lambda[i, j]) * cdag(*f[i]) * c(*f[j])
            H += complex(Lambda_c[i, j]) * c(*b[i]) * cdag(*b[j])
    for mode in f + b:
        H -= mu * nc(*mode)
    basis = build_basis({FermionSpace(): f + b})
    eigenvalues, eigenvectors = np.linalg.eigh(to_matrix(H, basis).toarray())
    weights = np.exp(-beta * (eigenvalues - eigenvalues[0]))
    rho = (eigenvectors * (weights / np.sum(weights))) @ eigenvectors.conj().T

    def average(op: OpSum) -> complex:
        return complex(np.trace(rho @ to_matrix(op, basis).toarray()))

    rho_qp, rho_qpf, rho_f = helpers.get_h0_emb_densities(
        R, Lambda, D, Lambda_c, beta, mu
    )
    for i in range(M):
        for j in range(M):
            assert rho_qp[i, j] == pytest.approx(
                average(cdag(*f[i]) * c(*f[j])), abs=1e-12
            )
            assert rho_qpf[i, j] == pytest.approx(
                average(cdag(*f[i]) * c(*b[j])), abs=1e-12
            )
            assert rho_f[i, j] == pytest.approx(
                average(c(*b[j]) * cdag(*b[i])), abs=1e-12
            )
    omega = eigenvalues[0] - np.log(np.sum(weights)) / beta
    assert helpers.get_h0_emb_grand_potential(
        R, Lambda, D, Lambda_c, beta, mu
    ) == pytest.approx(omega, abs=1e-12)


def test_quadratic_embedding_at_low_temperature_purifies_a_solution() -> None:
    # At a solution of ghost RISB, the ground state of the quadratic embedding
    # Hamiltonian has the quasiparticle density matrix Delta, <f^dag b> =
    # sqrt(Delta (1 - Delta)), the bath density matrix of the impurity problem
    # and, through R, its c-f density matrix
    U, B = 2.4, 3
    gf_struct = [("up", 1), ("dn", 1)]
    bath_size = {bl: B for bl, _ in gf_struct}
    h_int = U * nc("up", 0) * nc("dn", 0) - U / 2 * (nc("up", 0) + nc("dn", 0))
    band_integrator = BandKIntegrator(beta=200)
    S = LatticeSolver(
        h0_k={bl: bethe_h0_k(200) for bl, _ in gf_struct},
        gf_struct=gf_struct,
        impurity_solvers=FockitImpuritySolver(h_int, gf_struct, bath_size=bath_size),
        band_integrator=band_integrator,
        symmetrizers=[symmetrize_blocks],
        force_real=True,
        bath_size=[bath_size],
        n_target=1,
    )
    S.solve(tol=1e-12)
    assert S.qp_mu is not None
    for bl, _ in gf_struct:
        R = S.R[0][bl]
        Delta = S.rho_qp[0][bl]
        rho_qp, rho_qpf, rho_f = helpers.get_h0_emb_densities(
            R, S.Lambda[0][bl], S.D[0][bl], S.Lambda_c[0][bl], 1e6, S.qp_mu
        )
        eigenvalues, eigenvectors = np.linalg.eigh(Delta @ (np.eye(B) - Delta))
        sqrt_k = (eigenvectors * np.sqrt(eigenvalues)) @ eigenvectors.conj().T
        assert rho_qp == pytest.approx(Delta, abs=1e-10)
        assert rho_qpf == pytest.approx(sqrt_k, abs=1e-10)
        assert rho_f == pytest.approx(Delta, abs=1e-10)
        assert rho_f == pytest.approx(S.rho_f[0][bl], abs=1e-10)
        assert R.T @ rho_qpf == pytest.approx(S.rho_cf[0][bl], abs=1e-10)


@pytest.mark.parametrize("is_real", [True, False])
def test_hermitian_basis_is_orthonormal_and_spans_the_hermitian_matrices(
    is_real: bool,
) -> None:
    N = 3
    basis = helpers.get_hermitian_basis(N, is_real)
    gram = np.array([[np.trace(a.conj().T @ b) for b in basis] for a in basis])
    assert gram == pytest.approx(np.eye(len(basis)), abs=1e-12)
    assert len(basis) == (N * (N + 1) // 2 if is_real else N * N)
    for h in basis:
        assert h == pytest.approx(h.conj().T, abs=1e-12)


@pytest.mark.parametrize(
    ("shape", "is_hermitian", "is_real"),
    [
        ((3, 3), True, False),
        ((3, 3), True, True),
        ((3, 3), False, False),
        ((3, 3), False, True),
        ((3, 1), False, False),
        ((3, 1), False, True),
    ],
)
def test_matrix_survives_a_round_trip_through_its_vector(
    shape: tuple[int, int], is_hermitian: bool, is_real: bool
) -> None:
    rng = np.random.default_rng(2)
    A: NDArray[np.inexact] = rng.normal(size=shape)
    if not is_real:
        A = A + 1j * rng.normal(size=shape)
    if is_hermitian:
        A = 0.5 * (A + A.conj().T)
    # After a number of another matrix
    x = [7.0, *helpers.matrix_to_vector(A, is_hermitian, is_real)]
    B, end = helpers.vector_to_matrix(x, shape, is_hermitian, is_real, offset=1)
    assert pytest.approx(A, abs=1e-12) == B
    assert end == len(x)


@pytest.mark.parametrize("force_real", [True, False])
def test_thermal_bath_fit_gives_the_quasiparticle_density_and_kinetic_energy(
    force_real: bool,
) -> None:
    # Three quasiparticles of one orbital. The fit stops on the size of its
    # step, along combinations that the equations barely fix, a little short
    # of a solution
    rng = np.random.default_rng(1)

    def matrix(rows: int, cols: int) -> NDArray[np.inexact]:
        A: NDArray[np.inexact] = rng.normal(size=(rows, cols))
        return A if force_real else A + 1j * rng.normal(size=(rows, cols))

    def hermitian() -> NDArray[np.inexact]:
        A = matrix(3, 3)
        return 0.5 * (A + A.conj().T)

    R, Lambda, D, Lambda_c = matrix(3, 1), hermitian(), matrix(3, 1), hermitian()
    beta, mu = 3.0, 0.3
    rho_qp, rho_qpf, _ = helpers.get_h0_emb_densities(R, Lambda, D, Lambda_c, beta, mu)
    ke = (rho_qpf @ D).T
    D_fit, Lambda_c_fit = helpers.get_thermal_d_lambda_c(
        rho_qp, ke, R, Lambda, beta, mu, 1.1 * D, 0.9 * Lambda_c, force_real=force_real
    )
    rho_qp_fit, rho_qpf_fit, _ = helpers.get_h0_emb_densities(
        R, Lambda, D_fit, Lambda_c_fit, beta, mu
    )
    assert rho_qp_fit == pytest.approx(rho_qp, abs=1e-6)
    assert pytest.approx(ke, abs=1e-6) == (rho_qpf_fit @ D_fit).T


def test_analytic_density_matching_agrees_with_finite_differences() -> None:
    rng = np.random.default_rng(2)

    def matrix(rows: int, cols: int) -> NDArray[np.complex128]:
        return rng.normal(size=(rows, cols)) + 1j * rng.normal(size=(rows, cols))

    R, D = 0.5 * matrix(3, 2), 0.2 * matrix(3, 2)
    a, b = 0.2 * matrix(3, 3), 0.2 * matrix(3, 3)
    beta, mu = 3.0, 0.3
    Lambda = 0.5 * (a + a.conj().T) + mu * np.eye(3)
    Lambda_c = 0.5 * (b + b.conj().T) - mu * np.eye(3)
    a = 0.01 * matrix(3, 3)
    shift = 0.5 * (a + a.conj().T)
    rho_qp, cross, rho_f = helpers.get_h0_emb_densities(
        R, Lambda, D, Lambda_c, beta, mu
    )
    kinetic, hybridization = cross @ D, R.T @ cross

    def match(jacobian: Literal["2-point", "analytic"]) -> NDArray[np.inexact]:
        D_fit, Lambda_c_fit = helpers.get_thermal_d_lambda_c(
            rho_qp,
            kinetic.T,
            R,
            Lambda,
            beta,
            mu,
            1.05 * D,
            Lambda_c + shift,
            jacobian=jacobian,
        )
        density_qp, cross_qp, _ = helpers.get_h0_emb_densities(
            R, Lambda, D_fit, Lambda_c_fit, beta, mu
        )
        R_fit, Lambda_fit = helpers.get_thermal_r_lambda(
            rho_f,
            hybridization,
            D,
            Lambda_c,
            beta,
            mu,
            1.05 * R,
            Lambda + shift,
            jacobian=jacobian,
        )
        _, cross_f, density_f = helpers.get_h0_emb_densities(
            R_fit, Lambda_fit, D, Lambda_c, beta, mu
        )
        return np.concatenate(
            [
                density_qp.ravel(),
                (cross_qp @ D_fit).ravel(),
                density_f.ravel(),
                (R_fit.T @ cross_f).ravel(),
            ]
        )

    expected = np.concatenate(
        [
            rho_qp.ravel(),
            kinetic.ravel(),
            rho_f.ravel(),
            hybridization.ravel(),
        ]
    )
    finite_difference = match("2-point")
    analytic = match("analytic")
    assert analytic == pytest.approx(finite_difference, abs=1e-8)
    assert analytic == pytest.approx(expected, abs=1e-8)
