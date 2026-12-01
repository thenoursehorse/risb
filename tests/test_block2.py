# ruff: noqa: D100, D103
import os
import sys
from io import StringIO
from itertools import product
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fockit.algebra import OpSum, c, cdag, hc, nc, zero
from numpy.typing import NDArray
from test_common import (
    EXACT_THERMAL,
    assert_passes_on_two_ranks,
    build_cubic_h0_k,
    symmetrize_blocks,
)

from risb import LatticeSolver, ThermalLatticeSolver
from risb.diagnostics import Block2Diagnostics, Block2ThermalDiagnostics
from risb.helpers_fockit import N_op, S2_op, h_int_kanamori
from risb.impurity_solvers import FockitImpuritySolver, FockitThermalImpuritySolver
from risb.impurity_solvers.fockit import (
    charge_susceptibility as fockit_charge_susceptibility,
)
from risb.kintegration import BandKIntegrator

pytest.importorskip("pyblock2")
from risb.impurity_solvers import (
    Block2ImpuritySolver,
    Block2Settings,
    Block2ThermalImpuritySolver,
)
from risb.impurity_solvers.block2 import (
    ChargePredictor,
)
from risb.impurity_solvers.block2 import (
    charge_susceptibility as block2_charge_susceptibility,
)

# The comparisons with exact results keep every state of a bond and converge
# each sweep and the charge response tightly
EXACT = Block2Settings(cutoff=1e-20, tol=1e-12, response_tol=1e-8)

type Problem = tuple[
    OpSum,
    list[tuple[str, int]],
    dict[str, int],
    dict[str, NDArray[np.floating[Any]]],
    dict[str, NDArray[np.floating[Any]]],
    dict[str, NDArray[np.floating[Any]]],
]


def kanamori(n_orb: int, U: float, J: float) -> OpSum:
    Up, off = U - 2 * J, 1 - np.eye(n_orb)
    return h_int_kanamori(
        ["up", "dn"],
        n_orb,
        U=(Up - J) * off,
        Uprime=U * np.eye(n_orb) + Up * off,
        J_hund=J,
    )


def ghost_problem(n_orb: int, B: int) -> Problem:
    # Each orbital couples to its own B ghosts, as at a RISB solution
    lam = np.diag(np.linspace(-0.8, 0.8, B)) if B > 1 else np.zeros((1, 1))
    d = np.random.default_rng(1).uniform(0.3, 1.0, size=(B, 1))
    spins = ("up", "dn")
    return (
        kanamori(n_orb, 3.0, 0.6),
        [(bl, n_orb) for bl in spins],
        dict.fromkeys(spins, B * n_orb),
        dict.fromkeys(spins, np.kron(lam, np.eye(n_orb))),
        dict.fromkeys(spins, np.kron(d, np.eye(n_orb))),
        dict.fromkeys(spins, np.diag(np.linspace(-0.1, 0.1, n_orb))),
    )


def solved(solver: Any, problem: Problem) -> Any:
    _, _, _, Lambda_c, D, h0_loc = problem
    solver.set_h_imp(Lambda_c, D, h0_loc, mu=1.5)
    solver.solve()
    return solver


def assert_same_state(solver: Any, expected: FockitImpuritySolver) -> None:
    assert solver.gs_energy == pytest.approx(expected.gs_energy, abs=1e-8)
    assert_same_rho(solver, expected)


def assert_same_rho(solver: Any, expected: Any) -> None:
    for bl, _ in expected.gf_struct:
        assert solver.rho_f[bl] == pytest.approx(expected.rho_f[bl], abs=1e-6)
        assert solver.rho_cf[bl] == pytest.approx(expected.rho_cf[bl], abs=1e-6)
        assert solver.rho_c[bl] == pytest.approx(expected.rho_c[bl], abs=1e-6)


@pytest.mark.parametrize(
    "symmetries", [{}, {"sz": None}, {"sz": 0}, {"s": None}, {"s": 0}]
)
@pytest.mark.parametrize(
    "full_empty_tol", [0.0, 1.0], ids=["from densities", "from fitted states"]
)
def test_ground_state_of_a_ghost_impurity_is_the_exact_one(
    symmetries: dict[str, Any], full_empty_tol: float
) -> None:
    problem = ghost_problem(2, 3)
    h_int, gf_struct, bath_size = problem[:3]
    expected = solved(
        FockitImpuritySolver(h_int, gf_struct, bath_size=bath_size), problem
    )
    solver = solved(
        Block2ImpuritySolver(
            h_int,
            gf_struct,
            bond_dim=200,
            symmetries=symmetries,
            full_empty_tol=full_empty_tol,
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    assert_same_state(solver, expected)
    for Op in (N_op(["up", "dn"], 2), S2_op(["up", "dn"], 2)):
        assert solver.overlap(Op) == pytest.approx(expected.overlap(Op), abs=1e-6)
    for bl, _ in gf_struct:
        for get in ["get_hole_rho_f", "get_particle_energy_f", "get_hole_energy_f"]:
            assert getattr(solver, get)(bl) == pytest.approx(
                getattr(expected, get)(bl), abs=1e-6
            )


def test_solve_from_the_previous_ground_state_reaches_the_new_parity_sector() -> None:
    # The crystal field moves an electron from one orbital and its bath
    # orbital to the other, which flips the parity of each, conserved by
    # Kanamori. At the default cutoff the bonds keep no state of the other
    # parities, so only the mixing sweeps reach them
    h_int, gf_struct, bath_size, Lambda_c, D, h0_loc = ghost_problem(2, 1)
    Sz = zero()
    for bl, i in product(("up", "bath_up"), range(2)):
        Sz += 0.5 * (nc(bl, i) - nc(bl.replace("up", "dn"), i))
    expected = FockitImpuritySolver(
        h_int, gf_struct, diagonal_symmetries={Sz: 0}, bath_size=bath_size
    )
    solver = Block2ImpuritySolver(
        h_int,
        gf_struct,
        bond_dim=100,
        symmetries={"sz": 0},
        bath_size=bath_size,
        settings=Block2Settings(reuse_states=True),
    )
    for delta in (0.0, 1.6):
        field = np.diag([-delta / 2, delta / 2])
        for impurity_solver in (expected, solver):
            impurity_solver.set_h_imp(
                {bl: Lambda_c[bl] - field for bl in Lambda_c},
                D,
                {bl: h0_loc[bl] + field for bl in h0_loc},
                mu=1.5,
            )
            impurity_solver.solve()
        assert_same_state(solver, expected)


def test_energy_matrices_of_a_nearly_full_bath_orbital_are_the_exact_ones() -> None:
    # The highest ghost of each orbital far below the others, so that its
    # quasiparticle is nearly full and the fitted states are used for its
    # block; the ground state stays non-degenerate
    problem = ghost_problem(2, 3)
    h_int, gf_struct, bath_size, Lambda_c, D, h0_loc = problem
    Lambda_c = {bl: L - np.diag([0, 0, 0, 0, 40.0, 40.0]) for bl, L in Lambda_c.items()}
    problem = (h_int, gf_struct, bath_size, Lambda_c, D, h0_loc)
    expected = solved(
        FockitImpuritySolver(h_int, gf_struct, bath_size=bath_size), problem
    )
    solver = solved(
        Block2ImpuritySolver(
            h_int, gf_struct, bond_dim=200, bath_size=bath_size, settings=EXACT
        ),
        problem,
    )
    n = np.linalg.eigvalsh(expected.get_rho_f("up"))
    assert np.min(n * (1 - n)) < solver.full_empty_tol
    for bl, _ in gf_struct:
        for get in ["get_hole_rho_f", "get_particle_energy_f", "get_hole_energy_f"]:
            assert getattr(solver, get)(bl) == pytest.approx(
                getattr(expected, get)(bl), abs=1e-6
            )


def test_charge_susceptibility_is_the_exact_one() -> None:
    problem = ghost_problem(2, 3)
    h_int, gf_struct, bath_size = problem[:3]
    expected = solved(
        FockitImpuritySolver(h_int, gf_struct, bath_size=bath_size), problem
    )
    solver = solved(
        Block2ImpuritySolver(
            h_int,
            gf_struct,
            bond_dim=200,
            symmetries={"sz": 0},
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    assert block2_charge_susceptibility(solver) == pytest.approx(
        fockit_charge_susceptibility(expected), rel=1e-4
    )


def test_charge_predictor_gives_the_filling_of_an_unsolved_impurity() -> None:
    # Two orbitals with three bath orbitals each
    spins, n_orb = ["up", "dn"], 2
    gf_struct = [(bl, n_orb) for bl in spins]
    bath_size = dict.fromkeys(spins, 3 * n_orb)
    off = 1 - np.eye(n_orb)
    h_int = h_int_kanamori(
        spins, n_orb, U=1.8 * off, Uprime=3 * np.eye(n_orb) + 1.8 * off, J_hund=0.6
    )
    h0_loc = dict.fromkeys(spins, np.diag([-0.1, 0.1]))
    solver = Block2ImpuritySolver(
        h_int,
        gf_struct,
        bond_dim=200,
        symmetries={"sz": 0},
        bath_size=bath_size,
        settings=EXACT,
    )
    exact_solver = FockitImpuritySolver(h_int, gf_struct, bath_size=bath_size)

    def set_h_imp(solver: Any, t: float, dmu: float) -> None:
        levels = np.diag([-0.8, 0.0, 0.8]) + t * np.diag([0.3, -0.2, 0.1])
        hybridization = (1 + t) * np.array([[0.4], [0.7], [0.5]])
        solver.set_h_imp(
            dict.fromkeys(spins, np.kron(levels, np.eye(n_orb))),
            dict.fromkeys(spins, np.kron(hybridization, np.eye(n_orb))),
            {bl: h - dmu * np.eye(n_orb) for bl, h in h0_loc.items()},
        )

    def filling(solver: Any) -> float:
        solver.solve()
        return sum(float(np.trace(solver.rho_c[bl]).real) for bl in spins)

    predictor = ChargePredictor(solver)
    fillings = []
    for t in [0.0, 0.05, 0.1, 0.15]:
        set_h_imp(solver, t, 0.0)
        fillings.append(filling(solver))
        predictor.add_states()
    last = fillings[-1]
    set_h_imp(solver, 0.2, 0.0)
    predictor.set_h_imp_elements()
    for dmu in [0.0, 0.05]:
        predicted = predictor.charge(dmu)
        set_h_imp(exact_solver, 0.2, dmu)
        exact = filling(exact_solver)
        assert abs(exact - last) > 1e-2
        assert predicted == pytest.approx(exact, abs=1e-5)


def test_charge_predictor_gives_the_filling_of_a_truncated_solve() -> None:
    # Two orbitals with three bath orbitals each, at a bond dimension too
    # small for the exact ground state
    spins, n_orb = ["up", "dn"], 2
    gf_struct = [(bl, n_orb) for bl in spins]
    bath_size = dict.fromkeys(spins, 3 * n_orb)
    off = 1 - np.eye(n_orb)
    h_int = h_int_kanamori(
        spins, n_orb, U=1.8 * off, Uprime=3 * np.eye(n_orb) + 1.8 * off, J_hund=0.6
    )
    h0_loc = dict.fromkeys(spins, np.diag([-0.1, 0.1]))
    solver = Block2ImpuritySolver(
        h_int,
        gf_struct,
        bond_dim=12,
        symmetries={"sz": 0},
        bath_size=bath_size,
        settings=EXACT,
    )

    def set_h_imp(t: float, dmu: float) -> None:
        levels = np.diag([-0.8, 0.0, 0.8]) + t * np.diag([0.3, -0.2, 0.1])
        hybridization = (1 + t) * np.array([[0.4], [0.7], [0.5]])
        solver.set_h_imp(
            dict.fromkeys(spins, np.kron(levels, np.eye(n_orb))),
            dict.fromkeys(spins, np.kron(hybridization, np.eye(n_orb))),
            {bl: h - dmu * np.eye(n_orb) for bl, h in h0_loc.items()},
        )

    def filling() -> float:
        solver.solve()
        return sum(float(np.trace(solver.rho_c[bl]).real) for bl in spins)

    predictor = ChargePredictor(solver)
    fillings = []
    for t in [0.0, 0.05, 0.1, 0.15]:
        set_h_imp(t, 0.0)
        fillings.append(filling())
        predictor.add_states()
    last = fillings[-1]
    predictor.set_h_imp_elements()
    assert predictor.charge(0.0) == pytest.approx(last, abs=1e-10)
    set_h_imp(0.2, 0.0)
    predictor.set_h_imp_elements()
    for dmu in [0.0, 0.05]:
        predicted = predictor.charge(dmu)
        set_h_imp(0.2, dmu)
        solved = filling()
        assert abs(solved - last) > 1e-2
        assert predicted == pytest.approx(solved, abs=1e-5)


@pytest.mark.parametrize("settings", [Block2Settings(), Block2Settings(tol=1e-6)])
def test_looser_convergence_settings_keep_the_exact_density_matrices(
    settings: Block2Settings,
) -> None:
    problem = ghost_problem(2, 3)
    h_int, gf_struct, bath_size = problem[:3]
    expected = solved(
        FockitImpuritySolver(h_int, gf_struct, bath_size=bath_size), problem
    )
    solver = solved(
        Block2ImpuritySolver(
            h_int,
            gf_struct,
            bond_dim=200,
            symmetries={"sz": 0},
            bath_size=bath_size,
            settings=settings,
        ),
        problem,
    )
    assert_same_rho(solver, expected)


@pytest.mark.parametrize("symmetries", [{}, {"sz": 0}, {"s": 0}])
def test_energy_variance_vanishes_for_the_ground_state_and_not_for_a_truncated_one(
    symmetries: dict[str, Any],
) -> None:
    problem = ghost_problem(2, 3)
    h_int, gf_struct, bath_size = problem[:3]
    variances = [
        solved(
            Block2ImpuritySolver(
                h_int,
                gf_struct,
                bond_dim=bond_dim,
                symmetries=symmetries,
                calculate_variance=True,
                bath_size=bath_size,
                settings=EXACT,
            ),
            problem,
        ).variance
        for bond_dim in (200, 8)
    ]
    assert variances[0] == pytest.approx(0, abs=1e-6)
    assert variances[1] > 1e-4


def test_energy_variance_is_not_calculated_by_default() -> None:
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size = problem[:3]
    solver = Block2ImpuritySolver(h_int, gf_struct, bath_size=bath_size)
    assert solved(solver, problem).variance is None


@pytest.mark.parametrize("method", ["ground", "lowest", "purification"])
def test_diagnostics_write_to_separate_files_and_can_be_disabled(
    method: str, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size = problem[:3]
    risb_path, block2_path = tmp_path / "risb.out", tmp_path / "block2.out"
    block2_path.write_text("previous run\n")
    reporter = Block2Diagnostics if method == "ground" else Block2ThermalDiagnostics
    with reporter(
        level="info", risb_output=risb_path, iprint=1, block2_output=block2_path
    ) as diagnostics:
        solver = (
            Block2ImpuritySolver(
                h_int, gf_struct, bath_size=bath_size, diagnostics=diagnostics
            )
            if method == "ground"
            else Block2ThermalImpuritySolver(
                h_int,
                gf_struct,
                10,
                method=method,
                eta=40,
                bath_size=bath_size,
                diagnostics=diagnostics,
            )
        )
        solved(solver, problem)
        Op = nc("up", 0) * nc("dn", 0)
        solver.overlap(Op)
        report, backend = risb_path.read_text(), block2_path.read_text()
        assert "solve.started" in report
        assert "solve.finished" in report
        summary = "ground_state.summary" if method == "ground" else "thermal.summary"
        assert summary in report
        assert "solve.started" not in backend
        assert backend.startswith("previous run\n")
        assert "Sweep" in backend
        assert capfd.readouterr().out == ""
        diagnostics.iprint = 0
        solved(solver, problem)
        assert block2_path.read_text() == backend
        report = risb_path.read_text()
        assert "solve=2" in report
        solver.diagnostics = None
        solved(solver, problem)
        assert risb_path.read_text() == report
        assert block2_path.read_text() == backend


def test_backend_failure_restores_streams_and_keeps_caller_outputs_open(
    monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    def fail(*_args: object, **_kwargs: object) -> None:
        sys.stdout.write("backend failure\n")
        os.write(1, b"native failure\n")
        raise RuntimeError

    monkeypatch.setattr("pyblock2.driver.core.DMRGDriver.dmrg", fail)
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size = problem[:3]
    report, backend = StringIO(), StringIO()
    stdout, stderr = sys.stdout, sys.stderr
    with (
        pytest.raises(RuntimeError),
        Block2Diagnostics(
            risb_output=report, iprint=1, block2_output=backend
        ) as diagnostics,
    ):
        solved(
            Block2ImpuritySolver(
                h_int, gf_struct, bath_size=bath_size, diagnostics=diagnostics
            ),
            problem,
        )
    assert sys.stdout is stdout
    assert sys.stderr is stderr
    assert not report.closed
    assert not backend.closed
    assert "solve.failed" in report.getvalue()
    assert "backend failure" in backend.getvalue()
    assert "native failure" in backend.getvalue()
    assert "backend failure" not in report.getvalue()
    assert capfd.readouterr().out == ""


def test_state_of_a_spin_multiplet_is_the_lowest_with_its_spin_projection() -> None:
    problem = ghost_problem(2, 1)
    h_int, gf_struct, bath_size = problem[:3]
    Sz = zero()
    for bl, i in product(("up", "bath_up"), range(2)):
        Sz += 0.5 * (nc(bl, i) - nc(bl.replace("up", "dn"), i))
    expected = solved(
        FockitImpuritySolver(
            h_int, gf_struct, diagonal_symmetries={Sz: 1}, bath_size=bath_size
        ),
        problem,
    )
    solver = solved(
        Block2ImpuritySolver(
            h_int,
            gf_struct,
            bond_dim=200,
            symmetries={"s": None, "sz": 1},
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    assert solver.sector == {"s": 1, "sz": 1}
    assert_same_state(solver, expected)


def test_spin_symmetry_of_a_spin_polarized_impurity_is_rejected() -> None:
    h_int, gf_struct, bath_size, Lambda_c, D, h0_loc = ghost_problem(2, 1)
    solver = Block2ImpuritySolver(
        h_int, gf_struct, symmetries={"s": 0}, bath_size=bath_size
    )
    solver.set_h_imp(
        Lambda_c, D, {"up": h0_loc["up"] + 0.1, "dn": h0_loc["dn"]}, mu=1.5
    )
    with pytest.raises(ValueError, match="spin-up and spin-down"):
        solver.solve()


@pytest.mark.parametrize("sz", [None, 1])
def test_total_spin_of_a_triplet_is_that_of_the_multiplet_or_of_its_state(
    sz: int | None,
) -> None:
    symmetries: dict[str, float | None] = {"s": 1} if sz is None else {"s": 1, "sz": sz}
    problem = ghost_problem(2, 1)
    h_int, gf_struct, bath_size = problem[:3]
    solver = solved(
        Block2ImpuritySolver(
            h_int,
            gf_struct,
            bond_dim=200,
            symmetries=symmetries,
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    S_plus, Sz = zero(), zero()
    for bl, i in product(("", "bath_"), range(2)):
        S_plus += cdag(bl + "up", i) * c(bl + "dn", i)
        Sz += 0.5 * (nc(bl + "up", i) - nc(bl + "dn", i))
    S2 = S_plus * hc(S_plus) + Sz * Sz - Sz
    assert solver.overlap(S2) == pytest.approx(2, abs=1e-8)
    assert solver.overlap(Sz) == pytest.approx(sz or 0, abs=1e-8)


@pytest.mark.parametrize(
    "h_int",
    [cdag("up", 0) * c("dn", 0), nc("up", 0) * nc("dn", 0) + 0.1j],
    ids=["spin flip", "imaginary constant"],
)
def test_non_hermitian_impurity_is_rejected(h_int: OpSum) -> None:
    gf_struct = [("up", 1), ("dn", 1)]
    one = {bl: np.array([[1.0]]) for bl, _ in gf_struct}

    def solve() -> None:
        solver = Block2ImpuritySolver(h_int, gf_struct)
        solver.set_h_imp(one, one)
        solver.solve()

    with pytest.raises(ValueError, match="not Hermitian"):
        solve()


@pytest.mark.parametrize(
    "reuse_states", [False, True], ids=["random start", "previous state"]
)
def test_two_orbital_kanamori_lattice_has_the_exact_quasiparticle_weight(
    reuse_states: bool,
) -> None:
    gf_struct = [("up", 2), ("dn", 2)]
    h0_k = build_cubic_h0_k(gf_struct=gf_struct, nkx=10, spatial_dim=3)
    Z = []
    for solver in (
        FockitImpuritySolver(kanamori(2, 3.0, 0.6), gf_struct),
        Block2ImpuritySolver(
            kanamori(2, 3.0, 0.6),
            gf_struct,
            bond_dim=100,
            symmetries={"sz": 0},
            settings=Block2Settings(cutoff=1e-20, tol=1e-12, reuse_states=reuse_states),
        ),
    ):
        band_integrator = BandKIntegrator(beta=40)
        S = LatticeSolver(
            h0_k=h0_k,
            gf_struct=gf_struct,
            impurity_solvers=solver,
            band_integrator=band_integrator,
            symmetrizers=[symmetrize_blocks],
            n_target=2,
        )
        assert S.solve(tol=1e-8).converged
        Z.append(np.linalg.eigvalsh(S.Z[0]["up"]))
    assert Z[1] == pytest.approx(Z[0], abs=1e-6)


# With the particle number only, already one orbital needs particles to move
# between spin orbitals that are not neighbours on the chain
@pytest.mark.parametrize(
    ("symmetries", "n_orb", "time_step"),
    [([], 1, 0.1), (["sz"], 2, 0.05), (["s"], 2, 0.05)],
)
def test_thermal_state_of_a_ghost_impurity_is_the_exact_one(
    symmetries: list[str], n_orb: int, time_step: float
) -> None:
    problem = ghost_problem(n_orb, 1)
    h_int, gf_struct, bath_size = problem[:3]
    expected = solved(
        FockitThermalImpuritySolver(
            h_int, gf_struct, 10, bath_size=bath_size, **EXACT_THERMAL
        ),
        problem,
    )
    solver = solved(
        Block2ThermalImpuritySolver(
            h_int,
            gf_struct,
            10,
            bond_dim=200,
            time_step=time_step,
            symmetries=symmetries,
            method="purification",
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    assert_same_rho(solver, expected)
    assert solver.energy == pytest.approx(expected.overlap(expected.h_imp), abs=1e-6)
    assert solver.grand_potential == pytest.approx(expected.grand_potential, abs=1e-6)
    assert solver.entropy == pytest.approx(expected.entropy, abs=1e-4)
    for Op in (N_op(["up", "dn"], n_orb), S2_op(["up", "dn"], n_orb)):
        assert solver.overlap(Op) == pytest.approx(expected.overlap(Op), abs=1e-6)


@pytest.mark.parametrize(
    ("symmetries", "method"),
    [([], "lowest"), (["sz"], "lowest"), (["s"], "lowest"), (["s"], "lowest-scan")],
)
def test_lowest_states_of_every_sector_give_the_exact_thermal_state(
    symmetries: list[str], method: str
) -> None:
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size = problem[:3]
    expected = solved(
        FockitThermalImpuritySolver(
            h_int, gf_struct, 10, bath_size=bath_size, **EXACT_THERMAL
        ),
        problem,
    )
    solver = solved(
        Block2ThermalImpuritySolver(
            h_int,
            gf_struct,
            10,
            bond_dim=50,
            symmetries=symmetries,
            method=method,
            eta=40,
            delta=2,
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    assert_same_rho(solver, expected)
    assert solver.energy == pytest.approx(expected.overlap(expected.h_imp), abs=1e-8)
    assert solver.grand_potential == pytest.approx(expected.grand_potential, abs=1e-8)
    assert solver.entropy == pytest.approx(expected.entropy, abs=1e-8)
    for Op in (N_op(["up", "dn"], 1), S2_op(["up", "dn"], 1)):
        assert solver.overlap(Op) == pytest.approx(expected.overlap(Op), abs=1e-8)


@pytest.mark.parametrize(
    ("symmetries", "method"),
    [([], "lowest"), (["sz"], "lowest"), (["s"], "lowest"), (["s"], "lowest-scan")],
)
def test_solve_from_the_previous_lowest_states_gives_the_exact_thermal_state(
    symmetries: list[str], method: str
) -> None:
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size, Lambda_c, D, h0_loc = problem
    expected = solved(
        FockitThermalImpuritySolver(
            h_int, gf_struct, 10, bath_size=bath_size, **EXACT_THERMAL
        ),
        problem,
    )
    solver = Block2ThermalImpuritySolver(
        h_int,
        gf_struct,
        10,
        bond_dim=50,
        symmetries=symmetries,
        method=method,
        eta=40,
        delta=2,
        bath_size=bath_size,
        settings=Block2Settings(cutoff=1e-20, tol=1e-12, reuse_states=True),
    )
    # A first solve at another chemical potential, with other fillings
    solver.set_h_imp(Lambda_c, D, h0_loc, mu=-1.0)
    solver.solve()
    solved(solver, problem)
    assert_same_rho(solver, expected)
    assert solver.grand_potential == pytest.approx(expected.grand_potential, abs=1e-8)
    for Op in (N_op(["up", "dn"], 1), S2_op(["up", "dn"], 1)):
        assert solver.overlap(Op) == pytest.approx(expected.overlap(Op), abs=1e-8)


@pytest.mark.parametrize(
    ("method", "eta", "delta", "match"),
    [("lowest", 40, 0, "delta"), ("lowest", 1, 2, "eta"), ("lowest-scan", 1, 0, "eta")],
)
def test_too_narrow_window_of_the_lowest_states_warns(
    method: str, eta: float, delta: int, match: str
) -> None:
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size = problem[:3]
    solver = Block2ThermalImpuritySolver(
        h_int,
        gf_struct,
        10,
        bond_dim=50,
        symmetries=["s"],
        method=method,
        eta=eta,
        delta=delta,
        bath_size=bath_size,
    )
    with pytest.warns(RuntimeWarning, match=match):
        solved(solver, problem)


def test_energy_variance_of_the_lowest_states_vanishes() -> None:
    problem = ghost_problem(1, 1)
    h_int, gf_struct, bath_size = problem[:3]
    solver = solved(
        Block2ThermalImpuritySolver(
            h_int,
            gf_struct,
            10,
            bond_dim=50,
            symmetries=["s"],
            method="lowest",
            eta=40,
            calculate_variance=True,
            bath_size=bath_size,
            settings=EXACT,
        ),
        problem,
    )
    assert solver.variance == pytest.approx(0, abs=1e-8)


def test_energy_variance_of_a_purified_state_is_rejected() -> None:
    h_int, gf_struct, bath_size = ghost_problem(1, 1)[:3]
    with pytest.raises(ValueError, match="calculate_variance"):
        Block2ThermalImpuritySolver(
            h_int,
            gf_struct,
            10,
            method="purification",
            calculate_variance=True,
            bath_size=bath_size,
        )


def test_thermal_state_with_both_spin_symmetries_is_rejected() -> None:
    h_int, gf_struct, bath_size = ghost_problem(2, 1)[:3]
    with pytest.raises(ValueError, match="symmetries"):
        Block2ThermalImpuritySolver(
            h_int, gf_struct, 10, symmetries=["sz", "s"], bath_size=bath_size
        )


def test_two_orbital_kanamori_lattice_at_finite_temperature_is_the_exact_one() -> None:
    gf_struct = [("up", 2), ("dn", 2)]
    h0_k = build_cubic_h0_k(gf_struct=gf_struct, nkx=10, spatial_dim=3)
    beta = 2.0
    results = []
    for solver in (
        FockitThermalImpuritySolver(
            kanamori(2, 3.0, 0.6), gf_struct, beta, **EXACT_THERMAL
        ),
        Block2ThermalImpuritySolver(
            kanamori(2, 3.0, 0.6),
            gf_struct,
            beta,
            bond_dim=200,
            time_step=0.1,
            symmetries=["s"],
            method="purification",
            settings=EXACT,
        ),
    ):
        S = ThermalLatticeSolver(
            h0_k=h0_k,
            gf_struct=gf_struct,
            impurity_solvers=solver,
            beta=beta,
            symmetrizers=[symmetrize_blocks],
            force_real=True,
            n_target=2,
        )
        assert S.solve(tol=1e-6, maxiter=100).converged
        docc = solver.overlap(nc("up", 0) * nc("dn", 0))
        results.append((np.linalg.eigvalsh(S.Z[0]["up"]), S.mu, docc))
    (Z, mu, docc), (Z_b2, mu_b2, docc_b2) = results
    assert Z_b2 == pytest.approx(Z, abs=1e-5)
    assert mu_b2 == pytest.approx(mu, abs=1e-6)
    assert docc_b2 == pytest.approx(docc, abs=1e-6)


def test_solvers_on_mpi_ranks_give_the_exact_states() -> None:
    assert_passes_on_two_ranks(Path(__file__).parent / "test_mpi_block2.py")
