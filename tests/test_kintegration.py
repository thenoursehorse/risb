# ruff: noqa: D100, D103
from collections.abc import Hashable
from functools import partial
from pathlib import Path

import numpy as np
import pytest
from numpy.typing import NDArray
from test_common import assert_passes_on_two_ranks

from risb.kintegration import (
    BandKIntegrator,
    Bands,
    extrapolate_band_integrals,
    fermi_function,
    gaussian_function,
    hole_function,
    max_occupation_slope,
    methfessel_paxton_function,
)
from risb.types import BlockMatrix, BlockRealArray, SmearFunction

eigenvalues = {
    block: np.linspace(-1, 1, 100).reshape(100, 1, 1) for block in ["first", "second"]
}


@pytest.mark.parametrize(
    "smearing", [fermi_function, gaussian_function, methfessel_paxton_function]
)
def test_band_filling_matches_the_target_with_nonuniform_k_weights(
    smearing: SmearFunction,
) -> None:
    band_integrator = BandKIntegrator(np.linspace(1, 2, 100), smearing=smearing)
    bands = band_integrator.diagonalize(eigenvalues)
    mu, dmu = band_integrator.find_mu(bands, 1.2, beta=10)
    assert band_integrator.electron_count(bands, mu, dmu, beta=10) == pytest.approx(1.2)


@pytest.mark.parametrize(
    ("smearing", "slope_per_beta"),
    [(fermi_function, 1 / 4), (gaussian_function, 1 / np.sqrt(np.pi))],
)
def test_max_occupation_slope_of_fermi_and_gaussian_smearing(
    smearing: SmearFunction, slope_per_beta: float
) -> None:
    assert max_occupation_slope(smearing, 800.0) == pytest.approx(
        800 * slope_per_beta, rel=1e-6
    )
    assert max_occupation_slope(smearing, np.inf) == np.inf


def _logistic(
    eigenvalues: NDArray[np.float64], beta: float, mu: float
) -> NDArray[np.float64]:
    # A smearing that hole_function does not know
    if np.isinf(beta):
        return np.heaviside(mu - eigenvalues, 0.5)
    return 1 / (1 + np.exp(beta * (eigenvalues - mu)))


@pytest.mark.parametrize(
    "smearing",
    [
        fermi_function,
        gaussian_function,
        methfessel_paxton_function,
        partial(methfessel_paxton_function, order=2),
        _logistic,
    ],
)
def test_hole_function_is_one_minus_the_occupation(smearing: SmearFunction) -> None:
    hole = hole_function(smearing)
    e = np.linspace(-3, 3, 61)
    assert smearing(e, 4.0, 0.5) + hole(e, 4.0, 0.5) == pytest.approx(1, abs=1e-14)
    assert hole(e, np.inf, 0.5) == pytest.approx(1 - smearing(e, np.inf, 0.5))


@pytest.mark.parametrize(
    ("smearing", "depths"),
    [
        (fermi_function, [40.0, 100.0]),
        (gaussian_function, [8.0, 20.0]),
        (methfessel_paxton_function, [8.0, 20.0]),
        (partial(methfessel_paxton_function, order=2), [8.0, 20.0]),
    ],
)
def test_hole_function_stays_accurate_where_the_occupation_rounds_to_one(
    smearing: SmearFunction, depths: list[float]
) -> None:
    # For all three, 1 - f(mu + x) = f(mu - x): the hole of a state below mu
    # is the occupation of its mirror image above mu
    beta, mu = 4.0, 0.5
    deep = mu - np.array(depths) / beta
    assert smearing(deep, beta, mu) == pytest.approx(1, abs=1e-16)
    holes = hole_function(smearing)(deep, beta, mu)
    assert np.all(holes != 0)
    assert holes == pytest.approx(smearing(2 * mu - deep, beta, mu), rel=1e-12)


def test_densities_of_the_occupied_and_empty_states_add_up_to_one() -> None:
    k = np.linspace(-1, 1, 50)
    u = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    hamiltonian = {"up": u @ np.diag([-1.0, 2.0])[None] * k[:, None, None] @ u.conj().T}
    band_integrator = BandKIntegrator(beta=10)
    bands = band_integrator.diagonalize(hamiltonian)
    mu, dmu = band_integrator.find_mu(bands, 1)
    density = bands.to_orbital_basis(band_integrator.occupations(bands, mu, dmu))
    holes = bands.to_orbital_basis(band_integrator.hole_occupations(bands, mu, dmu))
    assert density["up"] + holes["up"] == pytest.approx(
        np.broadcast_to(np.eye(2), (50, 2, 2)), abs=1e-14
    )


@pytest.mark.parametrize(
    "smearing", [fermi_function, gaussian_function, methfessel_paxton_function]
)
def test_band_filling_handles_partial_flat_levels_and_gaps(
    smearing: SmearFunction,
) -> None:
    flat = {block: np.zeros((100, 1, 1)) for block in ["first", "second"]}
    band_integrator = BandKIntegrator(smearing=smearing)
    bands = band_integrator.diagonalize(flat)
    for beta in (10, 1e12):
        mu, dmu = band_integrator.find_mu(bands, 1.5, beta=beta)
        assert band_integrator.electron_count(
            bands, mu, dmu, beta=beta
        ) == pytest.approx(1.5, abs=band_integrator.electron_count_atol)
        assert mu + dmu > 0
        if smearing is fermi_function:
            assert beta * (mu + dmu) == pytest.approx(np.log(3), abs=1e-10)

    if smearing is fermi_function:
        # Above the flat level at 1, the occupation 3/4 needs mu - 1 smaller
        # than the rounding error of 1
        shifted = band_integrator.diagonalize({bl: h + 1 for bl, h in flat.items()})
        mu, dmu = band_integrator.find_mu(shifted, 1.5, beta=1e16)
        occupations = band_integrator.occupations(shifted, mu, dmu, beta=1e16)
        density = shifted.to_orbital_basis(occupations)
        for block in occupations:
            assert occupations[block] == pytest.approx(
                np.full((100, 1), 0.75), abs=1e-10
            )
            assert density[block] == pytest.approx(
                np.full((100, 1, 1), 0.75), abs=1e-10
            )

        def densities(
            occupations: BlockRealArray, _holes: BlockRealArray
        ) -> dict[Hashable, NDArray[np.inexact]]:
            return {
                block: band_integrator.integrate(rho)
                for block, rho in shifted.to_orbital_basis(occupations).items()
            }

        fermi = BandKIntegrator()
        betas = [1e15, 2e15, 4e15, 8e15]
        zero = extrapolate_band_integrals(
            fermi, shifted, densities, betas=betas, atol=1e-8, rtol=0, n_target=1.5
        )
        assert zero.converged
        assert zero.mu == pytest.approx(1, abs=1e-10)
        assert zero.mu_error < 1e-27
        assert zero.n_electrons == pytest.approx(1.5, abs=1e-8)
        for extrapolated in shifted.to_orbital_basis(zero.occupations).values():
            assert extrapolated == pytest.approx(np.full((100, 1, 1), 0.75), abs=1e-8)
        finite = extrapolate_band_integrals(
            fermi,
            shifted,
            densities,
            betas=betas,
            atol=1e-8,
            rtol=0,
            beta=1.6e16,
            n_target=1.5,
        )
        assert finite.converged
        assert (finite.mu_reference - 1) + finite.mu_correction == pytest.approx(
            np.log(3) / 1.6e16, abs=1e-27
        )

    gapped = {"auxiliary": np.broadcast_to(np.diag([-2.0, 2.0, -0.2, 0.1]), (3, 4, 4))}
    expected = np.broadcast_to(np.diag([1.0, 0.0, 1.0, 0.0]), (3, 4, 4))
    for use_midgap in (True, False):
        mesh = BandKIntegrator(
            [0.2, 0.3, 0.5], smearing=smearing, beta=800, use_midgap=use_midgap
        )
        bands = mesh.diagonalize(gapped)
        mu, dmu = mesh.find_mu(bands, 2)
        if use_midgap:
            assert mu + dmu == pytest.approx(-0.05)
        assert mesh.electron_count(bands, mu, dmu) == pytest.approx(2, abs=1e-10)
        density = bands.to_orbital_basis(mesh.occupations(bands, mu, dmu))
        assert density["auxiliary"] == pytest.approx(expected, abs=1e-10)


def test_extrapolation_recovers_zero_temperature_integrals_of_a_complex_multiblock_metal() -> (
    None
):
    k = np.arange(8192) / 8192
    u = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2)
    diagonal = np.zeros((len(k), 2, 2))
    diagonal[:, 0, 0] = -2 * np.cos(2 * np.pi * k)
    diagonal[:, 1, 1] = 4
    hamiltonian: BlockMatrix = dict.fromkeys(
        ["alpha", "beta"], u @ diagonal @ u.conj().T
    )
    band_integrator = BandKIntegrator()
    bands: Bands = band_integrator.diagonalize(hamiltonian)

    def density_and_kinetic_energy(
        occupations: BlockRealArray, _holes: BlockRealArray
    ) -> dict[Hashable, NDArray[np.inexact]]:
        values: dict[Hashable, NDArray[np.inexact]] = {}
        for block, density in bands.to_orbital_basis(occupations).items():
            values["density", block] = band_integrator.integrate(density)
            values["kinetic", block] = band_integrator.integrate(
                hamiltonian[block] @ density
            )
        return values

    betas = [20, 35, 65, 120, 250, 500, 1000, 2000, 4000, 8000, 16000, 32000]
    result = extrapolate_band_integrals(
        band_integrator,
        bands,
        density_and_kinetic_energy,
        betas=betas,
        atol=1e-8,
        rtol=0,
        n_target=1.4,
    )
    expected_density = u @ np.diag([0.7, 0]) @ u.conj().T
    expected_ke = u @ np.diag([-2 / np.pi * np.sin(0.7 * np.pi), 0]) @ u.conj().T
    assert result.converged
    assert result.n_electrons == pytest.approx(1.4, abs=1e-10)
    levels = np.sort(-2 * np.cos(2 * np.pi * k))
    expected_mu = levels[int(0.7 * len(levels))]
    assert np.isfinite(result.mu_error)
    assert abs(result.mu - expected_mu) <= result.mu_error + 1e-10
    for block in ["alpha", "beta"]:
        assert result.values["density", block] == pytest.approx(
            expected_density, abs=1e-8
        )
        assert result.values["kinetic", block] == pytest.approx(expected_ke, abs=1e-8)
        for observable in ("density", "kinetic"):
            error = result.errors[observable, block]
            assert 0 <= error.max_abs <= error.norm <= 1e-8

    too_short = extrapolate_band_integrals(
        band_integrator,
        bands,
        density_and_kinetic_energy,
        betas=betas[-3:],
        atol=1e-8,
        rtol=0,
        n_target=1.4,
    )
    assert not too_short.converged


def test_lattice_solvers_on_kpoints_split_over_mpi_ranks_give_the_serial_solution() -> (
    None
):
    assert_passes_on_two_ranks(Path(__file__).parent / "test_mpi_kintegration.py")
