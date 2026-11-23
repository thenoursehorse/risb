"""Bands of quadratic Hamiltonians on a k-point mesh, their occupations and Brillouin-zone averages."""

from collections.abc import Mapping, Sequence
from copy import copy
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

from risb.diagnostics.output import DiagnosticObserver, stage
from risb.helpers_mpi import Comm, SerialComm, contiguous_slice
from risb.types import BlockMatrix, BlockMatrixLike, BlockRealArray, SmearFunction

from .smearing import fermi_function, hole_function

# For levels closer than this times 1/beta, (f_m - f_n) / (e_m - e_n) loses
# precision, and f' at their midpoint is used instead
_CLOSE_LEVELS = 1e-4


@dataclass(frozen=True)
class Bands:
    """
    Eigenstates of a quadratic Hamiltonian at each k-point of a mesh.

    Attributes
    ----------
    eigenvalues : risb.types.BlockRealArray
        Eigenvalues of each block, indexed as k, band.
    eigenvectors : risb.types.BlockMatrix
        Eigenvectors of each block, indexed as k, orbital, band.

    """

    eigenvalues: BlockRealArray
    eigenvectors: BlockMatrix

    def to_orbital_basis(self, band_values: BlockRealArray) -> BlockMatrix:
        """
        Return ``U(k) diag(band_values) U(k)^dagger`` in each block.

        It is the diagonal matrix of ``band_values`` in the band basis,
        written in the orbital basis. With the occupations it is the density
        matrix at each k-point.

        Parameters
        ----------
        band_values : risb.types.BlockRealArray
            A value for each band of each block, indexed as k, band.

        Returns
        -------
        risb.types.BlockMatrix
            Indexed as k, orbital, orbital.

        """
        return {
            block: (v * band_values[block][:, None, :]) @ v.conj().swapaxes(-1, -2)
            for block, v in self.eigenvectors.items()
        }


class BandKIntegrator:
    """
    Bands of a quadratic Hamiltonian on a k-point mesh: eigenstates, occupations, chemical potential and Brillouin-zone averages.

    Parameters
    ----------
    weights : sequence of float, optional
        Nonnegative k-point weights. They are normalized to sum to one;
        omitting them gives equal weights.
    smearing : callable, optional
        Occupation function f(eigenvalues, beta, mu). It must depend on
        eigenvalues and mu through their difference. One minus it is taken
        from :func:`~risb.kintegration.hole_function`.
    beta : float, optional
        Inverse temperature in inverse Hamiltonian-energy units. For Gaussian
        and Methfessel-Paxton smearing, 1/beta is the broadening width.
    use_midgap : bool, optional
        In :meth:`find_mu`, try the midpoint of the occupied and empty
        levels first. If its electron count misses the target, use Brent's
        method. All bands enter the count, including auxiliary bands with no
        physical spectral weight.
    electron_count_atol : float, optional
        Maximum absolute error in the electron count per cell in
        :meth:`find_mu`.
    diagnostics : risb.diagnostics.DiagnosticObserver, optional
        Reporter such as KIntegrationDiagnostics.

    Notes
    -----
    A gap between levels on the mesh need not be a bulk band gap.

    References
    ----------
    The midpoint-first search follows VASP's
    `EFERMI=MIDGAP policy
    <https://vasp.at/wiki/index.php/Smearing_technique#Calculation_of_the_Fermi_energy>`__.
    Brent's method is used for the fallback search.

    """

    def __init__(
        self,
        weights: Sequence[float] | NDArray[np.float64] | None = None,
        *,
        smearing: SmearFunction = fermi_function,
        beta: float = np.inf,
        use_midgap: bool = True,
        electron_count_atol: float = 1e-10,
        diagnostics: DiagnosticObserver | None = None,
    ) -> None:
        self.weights = None if weights is None else np.asarray(weights, dtype=float)
        if self.weights is not None and (
            self.weights.ndim != 1
            or not np.all(np.isfinite(self.weights))
            or np.any(self.weights < 0)
            or self.weights.sum() <= 0
        ):
            msg = "k-point weights must be finite, nonnegative and have a positive sum."
            raise ValueError(msg)
        if not np.isfinite(electron_count_atol) or electron_count_atol < 0:
            msg = "electron_count_atol must be finite and nonnegative."
            raise ValueError(msg)
        self.smearing = smearing
        self.beta = beta
        self.use_midgap = use_midgap
        self.electron_count_atol = electron_count_atol
        self.diagnostics = diagnostics
        # The ranks that share the mesh, and the weights of the k-points of
        # this rank, normalized over the whole mesh. Set by split
        self._comm: Comm = SerialComm()
        self._weights_of_rank: NDArray[np.float64] | None = None

    def split(self, n_k: int, comm: Comm) -> BandKIntegrator:
        """
        Return a copy for this rank's part of a mesh of ``n_k`` k-points split over the ranks.

        Each rank takes a contiguous part of the mesh, from
        :func:`risb.helpers_mpi.contiguous_slice`. The copy takes arrays at the
        k-points of this rank, and its Brillouin-zone averages, electron counts
        and chemical potentials are those of the whole mesh. Every rank must
        call the same methods.

        Parameters
        ----------
        n_k : int
            Number of k-points of the whole mesh.
        comm : risb.helpers_mpi.Comm
            Communicator of the ranks.

        Returns
        -------
        BandKIntegrator

        """
        part = copy(self)
        part._comm = comm
        part._weights_of_rank = self._mesh_weights(n_k)[contiguous_slice(comm, n_k)]
        return part

    def kpoint_weights(self, n_k: int) -> NDArray[np.float64]:
        """
        Return the normalized weights of a mesh of ``n_k`` k-points.

        For a copy from :meth:`split`, they are the weights of the ``n_k``
        k-points of this rank, normalized over the whole mesh.

        Parameters
        ----------
        n_k : int
            Number of k-points.

        Returns
        -------
        numpy.ndarray
            Weights that sum to one; equal weights when none were given.

        """
        if self._weights_of_rank is None:
            return self._mesh_weights(n_k)
        if len(self._weights_of_rank) != n_k:
            msg = "The k-point weights of this rank and sampled arrays have different lengths."
            raise ValueError(msg)
        return self._weights_of_rank

    def diagonalize(self, hamiltonian: BlockMatrixLike) -> Bands:
        """
        Return the eigenstates of each block at every k-point.

        Parameters
        ----------
        hamiltonian : risb.types.BlockMatrixLike
            Hermitian blocks indexed as k, orbital, orbital.

        Returns
        -------
        Bands

        """
        eigenvalues: BlockRealArray = {}
        eigenvectors: BlockMatrix = {}
        for block, matrix in hamiltonian.items():
            e, eigenvectors[block] = np.linalg.eigh(matrix)
            eigenvalues[block] = np.asarray(e, dtype=float)
        return Bands(eigenvalues, eigenvectors)

    def occupations(
        self, bands: Bands, mu: float, dmu: float = 0.0, *, beta: float | None = None
    ) -> BlockRealArray:
        """
        Return the occupation of each band at the chemical potential ``mu + dmu``.

        The occupations are ``smearing(eigenvalues - mu, beta, dmu)``, so that a
        ``dmu`` smaller than the rounding error of ``mu`` is kept.

        Parameters
        ----------
        bands : Bands
            Eigenstates on the mesh.
        mu : float
            Chemical potential.
        dmu : float, optional
            Small correction to ``mu``, e.g., from :meth:`find_mu`.
        beta : float, optional
            Inverse temperature. Default is that of this integrator.

        Returns
        -------
        risb.types.BlockRealArray
            Indexed as k, band.

        """
        beta = self.beta if beta is None else beta
        return {
            block: self.smearing(e - mu, beta, dmu)
            for block, e in bands.eigenvalues.items()
        }

    def hole_occupations(
        self, bands: Bands, mu: float, dmu: float = 0.0, *, beta: float | None = None
    ) -> BlockRealArray:
        """
        Return one minus the occupation of each band, as :meth:`occupations`.

        It is computed without subtracting from one where
        :func:`~risb.kintegration.hole_function` knows the smearing, so it
        stays accurate for nearly full bands.
        """
        beta = self.beta if beta is None else beta
        hole = hole_function(self.smearing)
        return {
            block: hole(e - mu, beta, dmu) for block, e in bands.eigenvalues.items()
        }

    def occupation_divided_differences(
        self, bands: Bands, mu: float, dmu: float = 0.0, *, beta: float | None = None
    ) -> BlockRealArray:
        """
        Return ``(f_m - f_n) / (e_m - e_n)`` for each pair of bands at each k-point.

        ``f_n`` is the occupation of the band of energy ``e_n``, as in
        :meth:`occupations`. For ``m = n``, and for bands closer than
        ``1e-4 / beta``, it is ``f'`` at their midpoint, which is zero at
        ``beta = inf``.

        Parameters
        ----------
        bands, mu, dmu, beta
            As in :meth:`occupations`.

        Returns
        -------
        risb.types.BlockRealArray
            Indexed as k, band, band.

        """
        beta = self.beta if beta is None else beta
        step = _CLOSE_LEVELS / beta
        differences: BlockRealArray = {}
        for block, eigenvalues in bands.eigenvalues.items():
            energies = eigenvalues - mu
            occupations = self.smearing(energies, beta, dmu)
            gaps = energies[:, :, None] - energies[:, None, :]
            close = np.abs(gaps) <= step
            ratio = np.divide(
                occupations[:, :, None] - occupations[:, None, :],
                gaps,
                out=np.zeros_like(gaps),
                where=~close,
            )
            if np.isfinite(beta):
                kpoint, row, column = np.nonzero(close)
                midpoints = (energies[kpoint, row] + energies[kpoint, column]) / 2
                ratio[close] = (
                    self.smearing(midpoints + step, beta, dmu)
                    - self.smearing(midpoints - step, beta, dmu)
                ) / (2 * step)
            differences[block] = ratio
        return differences

    def electron_count(
        self, bands: Bands, mu: float, dmu: float = 0.0, *, beta: float | None = None
    ) -> float:
        """Return the number of electrons per cell in the bands at ``mu + dmu``, as :meth:`occupations`."""
        occupations = self.occupations(bands, mu, dmu, beta=beta)
        count_k = sum(np.sum(f, axis=-1) for f in occupations.values())
        return float(self.integrate(np.asarray(count_k)))

    def find_mu(
        self, bands: Bands, n_target: float, *, beta: float | None = None
    ) -> tuple[float, float]:
        """
        Return the chemical potential at which the bands hold ``n_target`` electrons per cell.

        Parameters
        ----------
        bands : Bands
            Eigenstates on the mesh.
        n_target : float
            Number of electrons per cell, all bands included.
        beta : float, optional
            Inverse temperature. Default is that of this integrator.

        Returns
        -------
        mu, dmu : float
            The chemical potential and a correction smaller than its rounding
            error, for :meth:`occupations`. ``mu + dmu`` loses the correction.

        Raises
        ------
        RuntimeError
            If the electron count misses `n_target` by more than
            `electron_count_atol`.

        Notes
        -----
        If the electron count at the ``mu`` from Brent's method misses
        `electron_count_atol`, Brent's method solves for ``dmu`` as well.

        """
        with stage(self.diagnostics, "kintegration"):
            beta = self.beta if beta is None else beta
            if not np.isfinite(beta):
                msg = "Solving mu at beta=infinity requires temperature extrapolation."
                raise ValueError(msg)

            def residual(mu: float, dmu: float = 0.0) -> float:
                count = self.electron_count(bands, mu, dmu, beta=beta)
                if self.diagnostics is not None:
                    self.diagnostics.emit(
                        "kintegration.mu",
                        mu=mu + dmu,
                        mu_reference=mu,
                        mu_correction=dmu,
                        n_electrons=count,
                        n_target=n_target,
                        filling_residual=count - n_target,
                    )
                return count - n_target

            mu: float | None = None
            sampled_gap: float | None = None
            if self.use_midgap:
                # The levels of every rank
                eigenvalues = {
                    block: np.concatenate(self._comm.allgather(e))
                    for block, e in bands.eigenvalues.items()
                }
                n_k = next(iter(bands.eigenvalues.values())).shape[0]
                weights = np.concatenate(self._comm.allgather(self.kpoint_weights(n_k)))
                occupied_edge, empty_edge = get_filling_edges(
                    eigenvalues,
                    weights,
                    n_target,
                    electron_count_atol=self.electron_count_atol,
                )
                sampled_gap = empty_edge - occupied_edge
                midpoint = occupied_edge + (empty_edge - occupied_edge) / 2
                if abs(residual(midpoint)) <= self.electron_count_atol:
                    mu = midpoint
            midgap_accepted = mu is not None
            if mu is None:
                # The lowest and highest levels of every rank; a rank can
                # have no k-points
                lowest = min(
                    float(np.min(e, initial=np.inf)) for e in bands.eigenvalues.values()
                )
                highest = max(
                    float(np.max(e, initial=-np.inf))
                    for e in bands.eigenvalues.values()
                )
                low = min(self._comm.allgather(lowest)) - 50 / beta
                high = max(self._comm.allgather(highest)) + 50 / beta
                mu = float(brentq(residual, low, high, xtol=np.nextafter(0.0, 1.0)))
            dmu = 0.0
            if abs(residual(mu)) > self.electron_count_atol:
                margin = max(50 / beta, 16 * abs(np.spacing(mu)))
                reference = mu
                dmu = float(
                    brentq(
                        lambda x: residual(reference, x),
                        -margin,
                        margin,
                        xtol=np.nextafter(0.0, 1.0),
                    )
                )
            count = self.electron_count(bands, mu, dmu, beta=beta)
            if self.diagnostics is not None:
                self.diagnostics.emit(
                    "kintegration.result",
                    beta=beta,
                    mu=mu + dmu,
                    mu_reference=mu,
                    mu_correction=dmu,
                    n_electrons=count,
                    use_midgap=self.use_midgap,
                    midgap_accepted=midgap_accepted,
                    sampled_gap=sampled_gap,
                    filling_residual=count - n_target,
                    electron_count_atol=self.electron_count_atol,
                )
            if abs(count - n_target) > self.electron_count_atol:
                msg = (
                    "The band filling misses n_target by more than electron_count_atol."
                )
                raise RuntimeError(msg)
            return mu, dmu

    def integrate(self, array_k: NDArray[np.inexact]) -> NDArray[np.inexact]:
        """
        Return the Brillouin-zone average of an array whose first index is the k-point of the mesh.

        For a copy from :meth:`split`, the array is at the k-points of this
        rank, and the average is over the whole mesh.

        Parameters
        ----------
        array_k : numpy.ndarray
            Indexed as k, ...

        Returns
        -------
        numpy.ndarray

        """
        weights = self.kpoint_weights(array_k.shape[0])
        return np.asarray(
            self._comm.allreduce(np.tensordot(weights, array_k, axes=(0, 0)))
        )

    def _mesh_weights(self, n_k: int) -> NDArray[np.float64]:
        # The normalized weights of the whole mesh
        if self.weights is None:
            return np.full(n_k, 1 / n_k)
        if len(self.weights) != n_k:
            msg = "The k-point weights and sampled arrays have different lengths."
            raise ValueError(msg)
        weights: NDArray[np.float64] = self.weights / self.weights.sum()
        return weights


def get_filling_edges(
    eigenvalues: Mapping[str, NDArray[np.float64]],
    weights: Sequence[float] | NDArray[np.float64],
    n_target: float,
    *,
    electron_count_atol: float,
) -> tuple[float, float]:
    """Find the occupied and empty edges at the target weighted band filling.

    eigenvalues contains arrays of shape (n_k, n_bands), one for each block.
    weights are nonnegative k-point weights and are normalized here.
    electron_count_atol is the absolute tolerance on the number of occupied
    states per cell when locating the filling boundary.

    If the target requires partial occupation of a level, both returned
    edges equal that level. Zero-weight points are omitted. These edges
    describe the supplied mesh; they do not establish a bulk band gap.
    """
    k_weights = np.asarray(weights, dtype=float)
    k_weights = k_weights / k_weights.sum()
    all_eigenvalues = np.concatenate([e.ravel() for e in eigenvalues.values()])
    all_weights = np.concatenate(
        [
            np.broadcast_to(k_weights[:, None], e.shape).ravel()
            for e in eigenvalues.values()
        ]
    )
    positive = all_weights > 0
    all_eigenvalues, all_weights = all_eigenvalues[positive], all_weights[positive]
    order = np.argsort(all_eigenvalues, kind="stable")
    levels, level_weights = all_eigenvalues[order], all_weights[order]
    count = np.cumsum(level_weights, dtype=np.longdouble)
    roundoff = 64 * np.finfo(float).eps * max(1, np.max(abs(levels)))
    boundaries = np.flatnonzero(
        (np.diff(levels) > roundoff)
        & (abs(count[:-1] - n_target) <= electron_count_atol)
    )
    if len(boundaries):
        boundary = int(boundaries[0])
        return float(levels[boundary]), float(levels[boundary + 1])
    boundary = min(int(np.searchsorted(count, n_target)), len(levels) - 1)
    return float(levels[boundary]), float(levels[boundary])
