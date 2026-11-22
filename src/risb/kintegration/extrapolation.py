"""Richardson extrapolation of band integrals in temperature."""

from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import pairwise

import numpy as np
from numpy.typing import NDArray

from risb.diagnostics.output import DiagnosticObserver, stage
from risb.types import BlockRealArray

from .integrators import BandKIntegrator, Bands

type BandIntegrand = Callable[
    [BlockRealArray, BlockRealArray], Mapping[Hashable, NDArray[np.inexact]]
]


@dataclass
class ExtrapolationResult:
    """Extrapolated value and error estimates.

    coefficients contains the weights applied to the input values.
    absolute_error is the error estimate for each entry; error_norm
    is its Frobenius norm.
    """

    value: NDArray[np.inexact]
    error_norm: float
    coefficients: NDArray[np.float64]
    absolute_error: NDArray[np.float64]


@dataclass(frozen=True)
class KIntegralError:
    """Frobenius norm and largest absolute entry of a k-integral error estimate."""

    norm: float
    max_abs: float


@dataclass
class ExtrapolatedBandIntegrals:
    """
    Band integrals extrapolated in temperature to a target beta.

    Attributes
    ----------
    values : dict
        The extrapolated integrals, with the keys of the integrand.
    occupations : risb.types.BlockRealArray
        The band occupations, combined with the same coefficients as the
        integrals. They keep fractional occupations at degenerate levels,
        which the extrapolated chemical potential alone does not give.
    n_electrons : float
        The extrapolated number of electrons per cell.
    mu_reference, mu_correction : float
        The extrapolated chemical potential is their sum, kept apart so that
        a small correction is not rounded away.
    converged : bool
        Whether a colder sample confirmed the estimated accuracy.
    error : float
        Euclidean norm of the error estimate of the integrals and the
        electron count together.
    mu_error : float
        Error estimate of the chemical potential. It does not set
        `converged`.
    errors : dict of KIntegralError
        Norm and largest entry of the error estimate of each integral.
    betas : tuple of float
        The inverse temperatures that were sampled.

    """

    values: dict[Hashable, NDArray[np.inexact]]
    occupations: BlockRealArray
    n_electrons: float
    mu_reference: float
    mu_correction: float
    converged: bool
    error: float
    mu_error: float
    errors: dict[Hashable, KIntegralError]
    betas: tuple[float, ...]

    @property
    def mu(self) -> float:
        """The extrapolated chemical potential, ``mu_reference + mu_correction``."""
        return self.mu_reference + self.mu_correction


def extrapolate_band_integrals(
    integrator: BandKIntegrator,
    bands: Bands,
    integrand: BandIntegrand,
    *,
    betas: Sequence[float] | NDArray[np.float64],
    atol: float,
    rtol: float,
    beta: float = np.inf,
    mu: float | None = None,
    n_target: float | None = None,
    diagnostics: DiagnosticObserver | None = None,
) -> ExtrapolatedBandIntegrals:
    """
    Extrapolate band integrals from finite smearing to the target temperature.

    Parameters
    ----------
    integrator : BandKIntegrator
        Smearing and k-point weights of the bands.
    bands : Bands
        Eigenstates on the mesh, from :meth:`BandKIntegrator.diagonalize`.
    integrand : callable
        ``integrand(occupations, hole_occupations)`` returns the named
        integrals at one beta, e.g., sums from :meth:`BandKIntegrator.integrate`.
    betas : sequence of float
        Positive, finite, increasing inverse temperatures, all below the
        target beta. The spacing need not be uniform.
    atol, rtol : float
        Absolute and relative tolerances on the Euclidean norm of all
        integrated entries and electron count. These entries are not
        rescaled. Mu is extrapolated separately and does not set convergence.
    beta : float, optional
        Target inverse temperature. Default is infinity, T=0.
    mu : float, optional
        Fixed chemical potential at every beta.
    n_target : float, optional
        Number of electrons per cell; mu is solved for at every beta.
    diagnostics : risb.diagnostics.DiagnosticObserver, optional
        Reporter such as KIntegrationDiagnostics. Debug output includes each
        beta, error estimate and stopping tolerance.

    Returns
    -------
    ExtrapolatedBandIntegrals

    Notes
    -----
    For a regular metal the Sommerfeld expansion has even powers of 1/beta,
    but partially occupied flat bands can introduce linear terms in both mu
    and the integrals. The latest three samples are fitted as a quadratic in
    1/beta using richardson_extrapolate. A candidate must meet tolerance and
    agree with another extrapolation after a further cooling step, so at
    least four samples are needed for convergence. The error estimate
    includes the change between these extrapolations. It does not check the
    density matrix at each individual k-point: errors at different points
    can cancel in a sum. Too few k-points or a singular density of states
    can also make this estimate unreliable.

    Mu uses the same temperature dependence but is fitted separately. The
    fit keeps the reference and correction separate so that small changes in
    mu are not rounded away.

    Sampling stops after a colder sample confirms the estimated accuracy. If
    the sequence ends before confirmation, converged is False even when the
    last candidate meets tolerance.

    References
    ----------
    The use of Richardson extrapolation for T=0 band filling follows the
    `AutoBZ.jl electron-density example
    <https://lxvm.github.io/AutoBZ.jl/stable/pages/demo/density/#T0-electron-density>`__.
    Here the fit uses 1/beta rather than 1/beta**2 to allow linear terms.

    """
    with stage(diagnostics, "kextrapolation"):
        sample_betas = tuple(float(b) for b in betas)
        if not sample_betas or any(not np.isfinite(b) or b <= 0 for b in sample_betas):
            msg = "betas must be positive and finite."
            raise ValueError(msg)
        if any(a >= b for a, b in pairwise(sample_betas)):
            msg = "betas must be strictly increasing."
            raise ValueError(msg)
        if atol < 0 or rtol < 0 or not np.isfinite(atol + rtol):
            msg = "Extrapolation tolerances must be finite and nonnegative."
            raise ValueError(msg)
        if np.isnan(beta) or beta <= sample_betas[-1]:
            msg = "The target beta must exceed every sample beta."
            raise ValueError(msg)
        if (mu is None) == (n_target is None):
            msg = "Supply mu or n_target."
            raise ValueError(msg)
        samples_values: list[dict[Hashable, NDArray[np.inexact]]] = []
        samples_occupations: list[BlockRealArray] = []
        samples_n_electrons: list[float] = []
        samples_mu: list[tuple[float, float]] = []
        arrays: list[NDArray[np.inexact]] = []
        extrapolated: ExtrapolationResult
        converged = False
        mu_reference: float
        mu_correction: float
        mu_error: float
        previous_mu: tuple[float, float] | None = None
        previous: ExtrapolationResult | None = None
        previous_meets_tolerance = False
        errors: dict[Hashable, KIntegralError] = {}
        for sample_beta in sample_betas:
            if n_target is None:
                assert mu is not None
                sample_mu, sample_dmu = mu, 0.0
            else:
                sample_mu, sample_dmu = integrator.find_mu(
                    bands, n_target, beta=sample_beta
                )
            occupations = integrator.occupations(
                bands, sample_mu, sample_dmu, beta=sample_beta
            )
            holes = integrator.hole_occupations(
                bands, sample_mu, sample_dmu, beta=sample_beta
            )
            values = dict(integrand(occupations, holes))
            n_electrons = integrator.electron_count(
                bands, sample_mu, sample_dmu, beta=sample_beta
            )
            samples_values.append(values)
            samples_occupations.append(occupations)
            samples_n_electrons.append(n_electrons)
            samples_mu.append((sample_mu, sample_dmu))
            arrays.append(
                np.concatenate(
                    [
                        *(np.ravel(value) for value in values.values()),
                        np.asarray([n_electrons]),
                    ]
                )
            )
            window_size = min(3, len(arrays))
            temperatures = [
                1 / b for b in sample_betas[len(arrays) - window_size : len(arrays)]
            ]
            candidate = richardson_extrapolate(
                temperatures, arrays[-window_size:], target=1 / beta
            )
            mu_reference = sample_mu + sample_dmu
            mu_candidate = richardson_extrapolate(
                temperatures,
                [
                    np.asarray((reference - mu_reference) + correction)
                    for reference, correction in samples_mu[-window_size:]
                ],
                target=1 / beta,
            )
            mu_correction = float(mu_candidate.value)
            mu_error = (
                np.inf
                if previous_mu is None
                else max(
                    mu_candidate.error_norm,
                    abs(
                        (mu_reference - previous_mu[0])
                        + (mu_correction - previous_mu[1])
                    ),
                )
            )
            previous_mu = mu_reference, mu_correction
            candidate = replace(
                candidate,
                coefficients=np.pad(
                    candidate.coefficients, (len(arrays) - window_size, 0)
                ),
            )
            tolerance = max(atol, rtol * float(np.linalg.norm(candidate.value)))
            candidate_meets_tolerance = (
                len(arrays) >= 3 and candidate.error_norm <= tolerance
            )
            checked_error = (
                np.full_like(candidate.absolute_error, np.inf)
                if previous is None
                else np.maximum(
                    candidate.absolute_error,
                    np.abs(candidate.value - previous.value),
                )
            )
            extrapolated = replace(
                candidate,
                absolute_error=checked_error,
                error_norm=float(np.linalg.norm(checked_error)),
            )
            meets_tolerance = (
                candidate_meets_tolerance
                and previous_meets_tolerance
                and extrapolated.error_norm <= tolerance
            )
            previous = candidate
            previous_meets_tolerance = candidate_meets_tolerance
            errors = {}
            offset = 0
            for key, value in values.items():
                entry_errors = extrapolated.absolute_error[
                    offset : offset + np.size(value)
                ]
                errors[key] = KIntegralError(
                    norm=float(np.linalg.norm(entry_errors)),
                    max_abs=float(np.max(entry_errors)),
                )
                offset += np.size(value)
            if diagnostics is not None:
                for key, error in errors.items():
                    diagnostics.emit(
                        "kextrapolation.matrix_sample",
                        observable=key,
                        beta=sample_beta,
                        error_norm=error.norm,
                        error_max_abs=error.max_abs,
                    )
                diagnostics.emit(
                    "kextrapolation.sample",
                    beta=sample_beta,
                    smearing_width=1 / sample_beta,
                    target_beta=beta,
                    mu=sample_mu + sample_dmu,
                    extrapolated_mu=mu_reference + mu_correction,
                    extrapolated_mu_reference=mu_reference,
                    extrapolated_mu_correction=mu_correction,
                    n_electrons=n_electrons,
                    temperature_extrapolation_error=extrapolated.error_norm,
                    electron_count_error=float(extrapolated.absolute_error[-1]),
                    mu_extrapolation_error=mu_error,
                    tolerance=tolerance,
                    candidate_error=candidate.error_norm,
                    candidate_meets_tolerance=candidate_meets_tolerance,
                    confirmed=meets_tolerance,
                )
            if meets_tolerance:
                converged = True
                break
        coefficients = extrapolated.coefficients
        result = ExtrapolatedBandIntegrals(
            values={
                key: sum(
                    (
                        c * values[key]
                        for c, values in zip(coefficients, samples_values, strict=True)
                    ),
                    np.zeros_like(samples_values[0][key]),
                )
                for key in samples_values[0]
            },
            occupations={
                block: sum(
                    (
                        c * occupations[block]
                        for c, occupations in zip(
                            coefficients, samples_occupations, strict=True
                        )
                    ),
                    np.zeros_like(samples_occupations[0][block]),
                )
                for block in samples_occupations[0]
            },
            n_electrons=float(
                sum(
                    c * n
                    for c, n in zip(coefficients, samples_n_electrons, strict=True)
                )
            ),
            mu_reference=mu_reference,
            mu_correction=mu_correction,
            converged=converged,
            error=extrapolated.error_norm,
            mu_error=mu_error,
            errors=errors,
            betas=sample_betas[: len(arrays)],
        )
        if diagnostics is not None:
            for key, error in errors.items():
                diagnostics.emit(
                    "kextrapolation.matrix_error",
                    observable=key,
                    beta=beta,
                    error_norm=error.norm,
                    error_max_abs=error.max_abs,
                )
            diagnostics.emit(
                "kextrapolation.result",
                beta=beta,
                betas=result.betas,
                mu=result.mu,
                mu_reference=result.mu_reference,
                mu_correction=result.mu_correction,
                n_electrons=result.n_electrons,
                temperature_extrapolation_error=result.error,
                electron_count_error=float(extrapolated.absolute_error[-1]),
                mu_extrapolation_error=mu_error,
                converged=result.converged,
            )
        return result


def richardson_extrapolate(
    points: Sequence[float],
    values: Sequence[NDArray[np.inexact]],
    *,
    target: float = 0,
) -> ExtrapolationResult:
    """Estimate an array at target from values at decreasing points above it.

    Neville interpolation uses every supplied point. The error estimate
    compares the result with the extrapolation that omits the oldest point,
    with a roundoff floor. Its coefficients express the result as a weighted
    sum of the input values. A single point has an infinite error estimate.

    References
    ----------
    L. F. Richardson, Philos. Trans. R. Soc. A 210, 307-357 (1911),
    `doi:10.1098/rsta.1911.0009 <https://doi.org/10.1098/rsta.1911.0009>`__.

    The interpolation recurrence is also used by
    `Richardson.jl <https://github.com/JuliaMath/Richardson.jl/blob/master/src/Richardson.jl>`__.
    This NumPy implementation returns the extrapolation through all supplied
    points. The temperature wrapper chooses recent points and separately
    checks agreement with a colder extrapolation.

    """
    x = np.asarray(points, dtype=float) - target
    if len(x) != len(values) or len(x) == 0:
        msg = "Supply one point for each array value."
        raise ValueError(msg)
    if np.any(~np.isfinite(x)) or np.any(x <= 0) or np.any(np.diff(x) >= 0):
        msg = "Points must decrease strictly towards the target from above."
        raise ValueError(msg)
    if any(not np.all(np.isfinite(value)) for value in values):
        msg = "Cannot extrapolate nonfinite values."
        raise ValueError(msg)
    table = [np.array(value, copy=True) for value in values]
    coefficients = list(np.eye(len(x)))
    absolute_error = np.full(np.shape(values[0]), np.inf)
    for width in range(1, len(x)):
        for i in range(len(x) - width):
            j = i + width
            lower_order = table[i + 1].copy()
            ratio = x[i] / x[j]
            table[i] = table[i + 1] + (table[i + 1] - table[i]) / (ratio - 1)
            coefficients[i] = coefficients[i + 1] + (
                coefficients[i + 1] - coefficients[i]
            ) / (ratio - 1)
            if width == len(x) - 1:
                absolute_error = np.maximum(
                    np.abs(table[i] - lower_order),
                    np.finfo(float).eps
                    * np.abs(table[i])
                    * np.sum(abs(coefficients[i])),
                )
    return ExtrapolationResult(
        table[0],
        float(np.linalg.norm(absolute_error)),
        coefficients[0],
        np.asarray(absolute_error, dtype=float),
    )
