# Copyright (c) 2016-2023 H. L. Nourse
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

"""Helper functions to perform rotationally invariant slave-boson mean-field theory self-consistent loop."""

# from scipy.linalg import pinv
# from scipy.special import binom
import warnings
from collections.abc import Callable, Mapping, Sequence
from functools import cache, lru_cache
from itertools import product
from typing import Literal

import numpy as np
from numpy.linalg import inv
from numpy.typing import NDArray
from scipy.linalg import sqrtm
from scipy.optimize import brentq, least_squares
from scipy.special import expit

from risb.helpers_mpi import Comm, SerialComm
from risb.types import (
    BlockMatrix,
    BlockMatrixLike,
    BlockRealArray,
    DensityMatchingJacobian,
    DensityMatchingRegularization,
)

# Eigenvalues of rho (1 - rho) below this are a completely full or empty orbital
EDGE_TOL = 1e-12

type _MatchingFunction = Callable[[NDArray[np.float64]], NDArray[np.float64]]
type _SolverJacobian = Literal["2-point"] | _MatchingFunction

type _MatchingEvaluation = Callable[
    [NDArray[np.float64]],
    tuple[NDArray[np.float64], NDArray[np.float64]],
]

## Formula is (1-A)^{-1/2} = sum_r=0^{infty} (-1)^r * 1/2 choose r * A^r
# def one_sqrtm_inv(A, tol=np.finfo(float).eps, N=10000):
#    # Do r = 0 manually (it is just the identity)
#    A_r = np.eye(A.shape[0])
#    out = np.eye(A.shape[0])
#    for r in range(1,N+1):
#        old = out.copy()
#        A_r = A_r @ A
#        out += (-1)**r * binom(-1/2., r) * A_r
#        err = np.linalg.norm(out - old)
#        if err < tol:
#            break
#    print(r,err)
#    return out
#
# def get_K_sq_inv(pdensity, hdensity, tol=np.finfo(float).eps, N=10000):
#    return one_sqrtm_inv(A=pdensity, tol=tol, N=N) @ one_sqrtm_inv(A=hdensity, tol=tol, N=N)


def get_d(rho_qp: NDArray[np.inexact], ke: NDArray[np.inexact]) -> NDArray[np.inexact]:
    """
    Return hybridization matrix of impurity problem.

    Assumes the quasiparticle kinetic energy is lopsided as has not been multiplied
    by R on the left-hand side.

    Parameters
    ----------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    ke : numpy.ndarray
        Lopsided quasiparticle kinetic energy.

    Returns
    -------
    D : numpy.ndarray
        Hybridization coupling.

    Notes
    -----
    Eq. 35 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    D: NDArray[np.inexact] = _sqrt_k(rho_qp, inverse=True) @ ke.T
    return D


def get_d2(
    rho_qp: NDArray[np.inexact], ke: NDArray[np.inexact], R: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return hybridization matrix of impurity problem.

    This will invert R, so will not work in a Mott insulator when R is singular.

    Parameters
    ----------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    ke : numpy.ndarray
        Quasiparticle kinetic energy.
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.

    Returns
    -------
    D : numpy.ndarray
        Hybridization coupling.

    Notes
    -----
    Eq. 35 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    The singular nature of R might be fixed by using the pseudo-inverse (untested).

    """
    K = rho_qp - rho_qp @ rho_qp
    D: NDArray[np.inexact] = inv(sqrtm(K)) @ (inv(R) @ ke).T
    return D


def get_lambda_c(
    rho_qp: NDArray[np.inexact],
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    D: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    r"""
    Return bath matrix of impurity problem.

    Parameters
    ----------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.
    D : numpy.ndarray
        Hybridization coupling.

    Returns
    -------
    Lambda_c : numpy.ndarray
        Bath coupling.

    Notes
    -----
    Eq. 36 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__, with the matrix
    derivative of :math:`\sqrt{\rho (1 - \rho)}` evaluated with the
    Daleckii-Krein formula.
    ``Lambda_c`` is the transpose of the bath matrix there, because the bath
    term of the impurity problem is ``sum f_a Lambda_c[a, b] f^dag_b``.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    Lambda_c: NDArray[np.inexact] = -_sqrt_term_gradient(rho_qp, R, D).T - Lambda.T
    return Lambda_c


def get_lambda(
    R: NDArray[np.inexact],
    D: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    rho_f: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    """
    Return correlation potential matrix from impurity problem parameters and density matrices.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    D : numpy.ndarray
        Hybridization coupling.
    Lambda_c : numpy.ndarray
        Bath coupling.
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.

    Returns
    -------
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.

    Notes
    -----
    Derived from Eq. 36 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__ by
    replacing the quasipartice density matrix with the f-electron density
    matrix using Eq. 39. See :func:`get_lambda_c` for the conventions.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    Lambda: NDArray[np.inexact] = -_sqrt_term_gradient(rho_f, R, D) - Lambda_c.T
    return Lambda


def get_r(
    rho_cf: NDArray[np.inexact], rho_f: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return renormalization matrix from impurity problem density matrices.

    Parameters
    ----------
    rho_cf : numpy.ndarray
        c,f-electron hybridization density matrix from the impurity problem.
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.

    Returns
    -------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.

    Notes
    -----
    Derived from Eq. 38 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__ by
    replacing the quasiparticle density matrix with the f-electron density
    matrix using Eq. 39.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    R: NDArray[np.inexact] = (rho_cf @ _sqrt_k(rho_f, inverse=True)).T
    return R


def get_d_2(
    rho_qp: NDArray[np.inexact],
    hole_rho_qp: NDArray[np.inexact],
    ke: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    """
    Return the hybridization matrix of the impurity problem, as :func:`get_d`, accurate near full or empty.

    The occupations ``n`` and ``1 - n`` of the quasiparticle orbitals are
    taken from ``rho_qp`` and ``hole_rho_qp`` separately, so that the inverse
    of ``sqrt(n (1 - n))`` keeps its digits where ``n`` is close to 0 or 1.
    The row of an orbital with ``n (1 - n)`` exactly zero is zero.

    Parameters
    ----------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    hole_rho_qp : numpy.ndarray
        Density matrix of the empty quasiparticle states, ``1 - rho_qp``.
    ke : numpy.ndarray
        Lopsided quasiparticle kinetic energy.

    Returns
    -------
    D : numpy.ndarray
        Hybridization coupling.

    """
    # rho_qp is the transpose of the density matrix of the quasiparticles
    V, n, s = _occupations(rho_qp.T, hole_rho_qp.T)
    D: NDArray[np.inexact] = (ke @ (V * _inverse_sqrt(n, s)) @ V.conj().T).T
    return D


def get_lambda_c_2(
    rho_qp: NDArray[np.inexact],
    hole_rho_qp: NDArray[np.inexact],
    particle_energy_qp: NDArray[np.inexact],
    hole_energy_qp: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    r"""
    Return the bath matrix of the impurity problem, as :func:`get_lambda_c`, accurate near full or empty.

    In the eigenbasis of the density matrix of the quasiparticles, with
    occupations :math:`n_a`, :math:`s_a = 1 - n_a`, :math:`f_a = \sqrt{n_a s_a}`,
    and :math:`H^p`, :math:`H^h` the energy matrices of the occupied and the
    empty states, which add up to :math:`\Lambda`,

    .. math::
        [\Lambda^c]^T_{ab}
        = \frac{(n_a + n_b - 1) H^p_{ab} - n_a n_b \Lambda_{ab}}{f_a f_b}
        = \frac{(s_a + s_b - 1) H^h_{ab} - s_a s_b \Lambda_{ab}}{f_a f_b}.

    This is Eq. 36 of `10.1103/PhysRevX.5.011008 <PRX011008_>`__, rewritten
    with :math:`\sum_k h_{qp}(k) = \Lambda`. The first form is used where
    :math:`n_a + n_b < 1`, the second otherwise, so that nothing large
    cancels for an orbital close to empty or full. Where :math:`f_a f_b` is
    exactly zero the gradient term is left out, as in :func:`get_lambda_c`.

    Parameters
    ----------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    hole_rho_qp : numpy.ndarray
        Density matrix of the empty quasiparticle states, ``1 - rho_qp``.
    particle_energy_qp : numpy.ndarray
        Sum over k of h_qp(k) times the density matrix of the occupied
        states, transposed like ``rho_qp``.
    hole_energy_qp : numpy.ndarray
        The same over the empty states.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.

    Returns
    -------
    Lambda_c : numpy.ndarray
        Bath coupling, transposed as from :func:`get_lambda_c`.

    Notes
    -----
    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    levels = _levels_from_energies(
        rho_qp.T, hole_rho_qp.T, particle_energy_qp.T, hole_energy_qp.T, Lambda
    )
    Lambda_c: NDArray[np.inexact] = levels.T
    return Lambda_c


def get_r_2(
    rho_cf: NDArray[np.inexact],
    rho_f: NDArray[np.inexact],
    hole_rho_f: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    """
    Return the renormalization matrix, as :func:`get_r`, accurate near full or empty.

    The occupations of the auxiliary orbitals are taken from ``rho_f`` and
    ``hole_rho_f`` separately. The row of an orbital with ``n (1 - n)``
    exactly zero is zero.

    Parameters
    ----------
    rho_cf : numpy.ndarray
        Off-diagonal density matrix (c-f-electrons) from the impurity problem.
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.
    hole_rho_f : numpy.ndarray
        Bath-electron density matrix ``<f_a^dag f_b>``, ``1 - rho_f``.

    Returns
    -------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.

    """
    V, n, s = _occupations(rho_f, hole_rho_f)
    R: NDArray[np.inexact] = (rho_cf @ (V * _inverse_sqrt(n, s)) @ V.conj().T).T
    return R


def get_lambda_2(
    rho_f: NDArray[np.inexact],
    hole_rho_f: NDArray[np.inexact],
    particle_energy_f: NDArray[np.inexact],
    hole_energy_f: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    R: NDArray[np.inexact],
    D: NDArray[np.inexact],
    rho_cf: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    r"""
    Return the correlation potential, as :func:`get_lambda`, accurate near full or empty.

    :func:`get_lambda` is :math:`-T(R) - [\Lambda^c]^T`, with :math:`T(R)`
    the derivative of :math:`\mathrm{Tr}[D R^T \sqrt{\rho_f (1 - \rho_f)}]
    + \mathrm{c.c.}` with respect to :math:`\rho_f`, linear in :math:`R`.
    The energy matrices of the bath orbitals, ``<f_a (E - H) f_b^dag>`` and
    ``<f_b^dag (H - E) f_a>``, which add up to the transpose of
    ``Lambda_c``, give :math:`-T(R') - [\Lambda^c]^T` in the closed form of
    :func:`get_lambda_c_2`, with :math:`R'` the renormalization matrix of
    :func:`get_r_2` from these density matrices. This returns that plus
    :math:`-T(R - R')`, which is zero at a solution. Neither term subtracts
    numbers close to each other for an orbital close to full or empty.

    Parameters
    ----------
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.
    hole_rho_f : numpy.ndarray
        Bath-electron density matrix ``<f_a^dag f_b>``, ``1 - rho_f``.
    particle_energy_f : numpy.ndarray
        ``<f_a (E - H) f_b^dag>``.
    hole_energy_f : numpy.ndarray
        ``<f_b^dag (H - E) f_a>``.
    Lambda_c : numpy.ndarray
        Bath coupling.
    R : numpy.ndarray
        Renormalization matrix of the cycle, from electrons to quasiparticles.
    D : numpy.ndarray
        Hybridization coupling.
    rho_cf : numpy.ndarray
        Off-diagonal density matrix (c-f-electrons) from the impurity problem.

    Returns
    -------
    Lambda : numpy.ndarray
        Correlation potential matrix.

    """
    # T is formed in the eigenbasis of the transpose of rho_f, so the closed
    # form takes the energy matrices transposed, which add up to Lambda_c, and
    # transposes its result
    levels = _levels_from_energies(
        rho_f, hole_rho_f, particle_energy_f.T, hole_energy_f.T, Lambda_c
    )
    V, n, s = _occupations(rho_f, hole_rho_f)
    R_next = get_r_2(rho_cf, rho_f, hole_rho_f)
    Lambda: NDArray[np.inexact] = levels.T - _sqrt_term_gradient_2(
        V, n, s, D @ (R - R_next).T
    )
    return Lambda


def get_f1(
    rho_cf: NDArray[np.inexact], rho_qp: NDArray[np.inexact], R: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return the first self-consistent equation of RISB.

    Parameters
    ----------
    rho_cf : numpy.ndarray
        c,f-electron hybridization density matrix from the impurity problem.
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.

    Returns
    -------
    f1 : numpy.ndarray
        First self-consistency equation.

    Notes
    -----
    Eq. 38 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    f1: NDArray[np.inexact] = rho_cf - R.T @ _sqrt_k(rho_qp)
    return f1


def get_f2(
    rho_f: NDArray[np.inexact], rho_qp: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return the second self-consistent equation of RISB.

    Parameters
    ----------
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.

    Returns
    -------
    f2 : numpy.ndarray
        Second self-consistency equation.

    Notes
    -----
    Eq. 39 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    f2: NDArray[np.inexact] = rho_f - rho_qp
    return f2


def get_h0_emb(
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    D: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    mu: float = 0,
) -> NDArray[np.inexact]:
    r"""
    Return the one-body matrix of the quadratic embedding Hamiltonian.

    The quadratic embedding Hamiltonian couples the quasiparticles
    :math:`f_a` of a cluster to the bath orbitals :math:`b_a` of its impurity
    problem,

    .. math::

        \hat{H}_{0,\mathrm{emb}} = \sum_{ab} \lambda_{ab} f^{\dagger}_a f_b
        + \sum_{ab} \left( [\mathcal{D} \mathcal{R}^T]_{ab} f^{\dagger}_b b_a
        + \mathrm{h.c.} \right)
        + \sum_{ab} b_a [\lambda^c]_{ab} b^{\dagger}_b
        - \mu \sum_a \left( f^{\dagger}_a f_a + b^{\dagger}_a b_a \right),

    with the bath terms as in the impurity problem. It is
    :math:`\sum_{ij} \psi^{\dagger}_i h_{ij} \psi_j + \mathrm{Tr} \lambda^c`
    with :math:`\psi = (f_1, \dots, f_M, b_1, \dots, b_M)`.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.
    D : numpy.ndarray
        Hybridization coupling of the impurity problem.
    Lambda_c : numpy.ndarray
        Bath coupling of the impurity problem.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    h : numpy.ndarray
        The :math:`2M \times 2M` matrix :math:`h`.

    Notes
    -----
    Eq. 27 of `arXiv:2603.20559 <arXiv260320559_>`__, whose
    :math:`\lambda` and :math:`\lambda^c` include the chemical potential.
    At zero temperature its ground state reproduces the quasiparticle density
    matrix and the impurity problem at a solution of RISB (Eqs. 95-97 and
    45-46 there).

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """
    M = Lambda.shape[-1]
    W = R @ D.T
    h: NDArray[np.inexact] = np.block(
        [
            [Lambda - mu * np.eye(M), W],
            [_dagger(W), -Lambda_c.T - mu * np.eye(M)],
        ]
    )
    return h


def get_fermi_density_response(
    h: NDArray[np.inexact],
    dh: NDArray[np.inexact],
    beta: float,
) -> tuple[NDArray[np.inexact], NDArray[np.inexact]]:
    """
    Return the thermal density matrix and its response to changes in h.

    Parameters
    ----------
    h : numpy.ndarray
        Hermitian one-body Hamiltonian with the chemical potential subtracted.
    dh : numpy.ndarray
        Change in h: one Hermitian matrix or a stack with shape (..., n, n).
    beta : float
        Inverse temperature.

    Returns
    -------
    rho : numpy.ndarray
        Thermal averages rho[i, j] = <a_i^dag a_j>.
    response : numpy.ndarray
        Change in rho to first order in dh, with the same shape as dh.

    Notes
    -----
    The response is the Frechet derivative of the matrix Fermi function,
    evaluated with the Daleckii-Krein formula; see
    `Giuli et al., GEM, Appendix A, Eq. (A.3)
    <https://arxiv.org/html/2609.32633v2#A1>`_.

    """
    rho, eigenvalues, eigenvectors = _fermi_density(h, beta)
    distance = beta * np.abs(eigenvalues[:, None] - eigenvalues[None, :])
    ratio = np.divide(
        -np.expm1(-distance),
        distance,
        out=np.ones_like(distance),
        where=distance != 0,
    )
    low = np.minimum(eigenvalues[:, None], eigenvalues[None, :])
    high = np.maximum(eigenvalues[:, None], eigenvalues[None, :])
    divided = -beta * expit(-beta * low) * expit(beta * high) * ratio
    response = (
        eigenvectors
        @ (divided * (eigenvectors.conj().T @ dh @ eigenvectors))
        @ eigenvectors.conj().T
    ).swapaxes(-1, -2)
    return rho, response


def get_h0_emb_densities(
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    D: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    beta: float,
    mu: float = 0,
) -> tuple[NDArray[np.inexact], NDArray[np.inexact], NDArray[np.inexact]]:
    r"""
    Return the thermal density matrices of the quadratic embedding Hamiltonian.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.
    D : numpy.ndarray
        Hybridization coupling of the impurity problem.
    Lambda_c : numpy.ndarray
        Bath coupling of the impurity problem.
    beta : float
        Inverse temperature.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    rho_qp : numpy.ndarray
        ``rho_qp[a, b]`` is the thermal average of :math:`f^{\dagger}_a f_b`,
        as in :func:`get_rho_qp`.
    rho_qpf : numpy.ndarray
        ``rho_qpf[a, b]`` is the thermal average of :math:`f^{\dagger}_a b_b`.
    rho_f : numpy.ndarray
        ``rho_f[a, b]`` is the thermal average of :math:`b_b b^{\dagger}_a`,
        as the f-electron density matrix of the impurity problem.

    Notes
    -----
    See :func:`get_h0_emb` for the Hamiltonian.

    """
    h = get_h0_emb(R, Lambda, D, Lambda_c, mu)
    rho, _, _ = _fermi_density(h, beta)
    return _extract_embedding_densities(rho)


def get_h0_emb_grand_potential(
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    D: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    beta: float,
    mu: float = 0,
) -> float:
    r"""
    Return the grand potential of the quadratic embedding Hamiltonian.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.
    D : numpy.ndarray
        Hybridization coupling of the impurity problem.
    Lambda_c : numpy.ndarray
        Bath coupling of the impurity problem.
    beta : float
        Inverse temperature.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    float
        :math:`-\log \mathrm{Tr} \, e^{-\beta \hat{H}_{0,\mathrm{emb}}} / \beta`
        over all particle numbers, with the Hamiltonian of
        :func:`get_h0_emb`.

    Notes
    -----
    Eq. 199 of `arXiv:2603.20559 <arXiv260320559_>`__.

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """
    eigenvalues = np.linalg.eigvalsh(get_h0_emb(R, Lambda, D, Lambda_c, mu))
    omega = (
        np.trace(Lambda_c).real - np.sum(np.logaddexp(0, -beta * eigenvalues)) / beta
    )
    return float(omega)


def get_thermal_f1(
    rho_cf: NDArray[np.inexact], rho_qpf: NDArray[np.inexact], R: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return the first self-consistent equation of finite-temperature RISB.

    Parameters
    ----------
    rho_cf : numpy.ndarray
        c,f-electron hybridization density matrix from the impurity problem.
    rho_qpf : numpy.ndarray
        Quasiparticle-bath density matrix of the quadratic embedding
        Hamiltonian, from :func:`get_h0_emb_densities`.
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.

    Returns
    -------
    f1 : numpy.ndarray
        First self-consistency equation.

    Notes
    -----
    Eq. 203 of `arXiv:2603.20559 <arXiv260320559_>`__.

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """
    f1: NDArray[np.inexact] = rho_cf - R.T @ rho_qpf
    return f1


def get_thermal_f2(
    rho_f: NDArray[np.inexact], rho_f_emb: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return the second self-consistent equation of finite-temperature RISB.

    Parameters
    ----------
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.
    rho_f_emb : numpy.ndarray
        Bath density matrix of the quadratic embedding Hamiltonian, from
        :func:`get_h0_emb_densities`.

    Returns
    -------
    f2 : numpy.ndarray
        Second self-consistency equation.

    Notes
    -----
    Eq. 202 of `arXiv:2603.20559 <arXiv260320559_>`__.

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """
    f2: NDArray[np.inexact] = rho_f - rho_f_emb
    return f2


def get_thermal_d_lambda_c(
    rho_qp: NDArray[np.inexact],
    ke: NDArray[np.inexact],
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    beta: float,
    mu: float,
    D: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    *,
    anchor: tuple[NDArray[np.inexact], NDArray[np.inexact]] | None = None,
    alpha: float = 1e-8,
    jacobian: DensityMatchingJacobian = "2-point",
    regularization: DensityMatchingRegularization = "uniform",
    regularization_scale: float = 1e-3,
    force_real: bool = False,
    diagnostics: Callable[..., None] | None = None,
) -> tuple[NDArray[np.inexact], NDArray[np.inexact]]:
    """
    Return the hybridization and bath coupling of the impurity problem at finite temperature.

    They are fit, starting from ``D`` and ``Lambda_c``, so that the quadratic
    embedding Hamiltonian has the quasiparticle density matrix ``rho_qp``
    and ``rho_qpf @ D = ke.T``.

    Parameters
    ----------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix obtained from the mean-field.
    ke : numpy.ndarray
        Lopsided quasiparticle kinetic energy.
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.
    beta : float
        Inverse temperature.
    mu : float
        Chemical potential.
    D : numpy.ndarray
        Hybridization coupling to start the fit from.
    Lambda_c : numpy.ndarray
        Bath coupling to start the fit from.
    anchor : tuple of numpy.ndarray, optional
        Reference values for (D, Lambda_c). With positive alpha, the fit
        penalizes deviations from these values.
    alpha : float, optional
        Strength of ``anchor``.
    jacobian : {"2-point", "analytic"}, optional
        Use finite differences (``"2-point"``) or analytic
        derivatives (``"analytic"``) to match the density matrices.
    regularization : {"uniform", "response-weighted"}, optional
        Generalized Tikhonov regularization penalizes the squared distance
        from ``anchor``. ``"uniform"`` gives all parameter directions the same
        weight. ``"response-weighted"`` gives more weight to directions
        in which changes have little effect on the density matrices.
        Only used when an anchor is supplied.
    regularization_scale : float, optional
        Positive scale for weighting the singular values from an SVD of
        the matching Jacobian. Directions with singular values much smaller
        than this scale receive nearly the full anchor penalty; directions
        with larger values receive less. The value depends on the energy units.
    force_real : bool, optional
        Whether the matrices are real.
    diagnostics : callable, optional
        Receive fit statistics as an event name and keyword measurements.

    Returns
    -------
    D : numpy.ndarray
        Hybridization coupling of the impurity problem.
    Lambda_c : numpy.ndarray
        Bath coupling of the impurity problem.

    Notes
    -----
    Eqs. 200-201 of `arXiv:2603.20559 <arXiv260320559_>`__.

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """

    def unflatten(
        y: NDArray[np.float64],
    ) -> tuple[NDArray[np.inexact], NDArray[np.inexact]]:
        Lambda_c_y, offset = vector_to_matrix(y, Lambda_c.shape, True, force_real)
        D_y, _ = vector_to_matrix(y, D.shape, False, force_real, offset)
        return D_y, Lambda_c_y

    def flatten(
        D_y: NDArray[np.inexact], Lambda_c_y: NDArray[np.inexact]
    ) -> list[float]:
        return matrix_to_vector(Lambda_c_y, True, force_real) + matrix_to_vector(
            D_y, False, force_real
        )

    def get_matching_residual(
        D_y: NDArray[np.inexact],
        density: NDArray[np.inexact],
        cross: NDArray[np.inexact],
    ) -> NDArray[np.float64]:
        return _entries(density - rho_qp, cross @ D_y - ke.T)

    def residual(y: NDArray[np.float64]) -> NDArray[np.float64]:
        D_y, Lambda_c_y = unflatten(y)
        density, cross, _ = get_h0_emb_densities(R, Lambda, D_y, Lambda_c_y, beta, mu)
        return get_matching_residual(D_y, density, cross)

    y0 = flatten(D, Lambda_c)

    def analytic() -> _MatchingEvaluation:
        directions = [unflatten(v) for v in np.eye(len(y0))]
        zero = np.zeros_like(Lambda)
        dh = np.stack(
            [get_h0_emb(R, zero, dD, dLambda_c) for dD, dLambda_c in directions]
        )
        M = Lambda.shape[0]

        def evaluate(
            y: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            D_y, Lambda_c_y = unflatten(y)
            rho, drho = get_fermi_density_response(
                get_h0_emb(R, Lambda, D_y, Lambda_c_y, mu), dh, beta
            )
            density, cross, _ = _extract_embedding_densities(rho)
            value = get_matching_residual(D_y, density, cross)
            jac = np.stack(
                [
                    _entries(
                        change[:M, :M],
                        change[:M, M:] @ D_y + cross @ dD,
                    )
                    for change, (dD, _) in zip(drho, directions, strict=True)
                ],
                axis=1,
            )
            return value, jac

        return evaluate

    y_anchor = None if anchor is None else flatten(*anchor)
    return unflatten(
        _fit(
            residual,
            y0,
            y_anchor,
            alpha,
            diagnostics,
            analytic=analytic,
            jacobian=jacobian,
            regularization=regularization,
            regularization_scale=regularization_scale,
        )
    )


def get_thermal_r_lambda(
    rho_f: NDArray[np.inexact],
    rho_cf: NDArray[np.inexact],
    D: NDArray[np.inexact],
    Lambda_c: NDArray[np.inexact],
    beta: float,
    mu: float,
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    *,
    anchor: tuple[NDArray[np.inexact], NDArray[np.inexact]] | None = None,
    alpha: float = 1e-8,
    jacobian: DensityMatchingJacobian = "2-point",
    regularization: DensityMatchingRegularization = "uniform",
    regularization_scale: float = 1e-3,
    force_real: bool = False,
    diagnostics: Callable[..., None] | None = None,
) -> tuple[NDArray[np.inexact], NDArray[np.inexact]]:
    """
    Return the renormalization matrix and correlation potential of the quasiparticles at finite temperature.

    They are fit, starting from ``R`` and ``Lambda``, so that the quadratic
    embedding Hamiltonian has the density matrices ``rho_f`` and ``rho_cf``
    of the impurity problem.

    Parameters
    ----------
    rho_f : numpy.ndarray
        f-electron density matrix from the impurity problem.
    rho_cf : numpy.ndarray
        c,f-electron hybridization density matrix from the impurity problem.
    D : numpy.ndarray
        Hybridization coupling of the impurity problem.
    Lambda_c : numpy.ndarray
        Bath coupling of the impurity problem.
    beta : float
        Inverse temperature.
    mu : float
        Chemical potential.
    R : numpy.ndarray
        Renormalization matrix to start the fit from.
    Lambda : numpy.ndarray
        Correlation potential to start the fit from.
    anchor : tuple of numpy.ndarray, optional
        Reference values for (R, Lambda). With positive alpha, the fit
        penalizes deviations from these values.
    alpha : float, optional
        Strength of ``anchor``.
    jacobian : {"2-point", "analytic"}, optional
        Use finite differences (``"2-point"``) or analytic
        derivatives (``"analytic"``) to match the density matrices.
    regularization : {"uniform", "response-weighted"}, optional
        Generalized Tikhonov regularization penalizes the squared distance
        from ``anchor``. ``"uniform"`` gives all parameter directions the same
        weight. ``"response-weighted"`` gives more weight to directions
        in which changes have little effect on the density matrices.
        Only used when an anchor is supplied.
    regularization_scale : float, optional
        Positive scale for weighting the singular values from an SVD of
        the matching Jacobian. Directions with singular values much smaller
        than this scale receive nearly the full anchor penalty; directions
        with larger values receive less. The value depends on the energy units.
    force_real : bool, optional
        Whether the matrices are real.
    diagnostics : callable, optional
        Receive fit statistics as an event name and keyword measurements.

    Returns
    -------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles.

    Notes
    -----
    Eqs. 202-203 of `arXiv:2603.20559 <arXiv260320559_>`__.

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """

    def unflatten(
        y: NDArray[np.float64],
    ) -> tuple[NDArray[np.inexact], NDArray[np.inexact]]:
        Lambda_y, offset = vector_to_matrix(y, Lambda.shape, True, force_real)
        R_y, _ = vector_to_matrix(y, R.shape, False, force_real, offset)
        return R_y, Lambda_y

    def flatten(R_y: NDArray[np.inexact], Lambda_y: NDArray[np.inexact]) -> list[float]:
        return matrix_to_vector(Lambda_y, True, force_real) + matrix_to_vector(
            R_y, False, force_real
        )

    def get_matching_residual(
        R_y: NDArray[np.inexact],
        density: NDArray[np.inexact],
        cross: NDArray[np.inexact],
    ) -> NDArray[np.float64]:
        return _entries(density - rho_f, R_y.T @ cross - rho_cf)

    def residual(y: NDArray[np.float64]) -> NDArray[np.float64]:
        R_y, Lambda_y = unflatten(y)
        _, cross, density = get_h0_emb_densities(R_y, Lambda_y, D, Lambda_c, beta, mu)
        return get_matching_residual(R_y, density, cross)

    y0 = flatten(R, Lambda)

    def analytic() -> _MatchingEvaluation:
        directions = [unflatten(v) for v in np.eye(len(y0))]
        zero = np.zeros_like(Lambda_c)
        dh = np.stack([get_h0_emb(dR, dLambda, D, zero) for dR, dLambda in directions])
        M = Lambda.shape[0]

        def evaluate(
            y: NDArray[np.float64],
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
            R_y, Lambda_y = unflatten(y)
            rho, drho = get_fermi_density_response(
                get_h0_emb(R_y, Lambda_y, D, Lambda_c, mu), dh, beta
            )
            _, cross, density = _extract_embedding_densities(rho)
            value = get_matching_residual(R_y, density, cross)
            jac = np.stack(
                [
                    _entries(
                        -change[M:, M:],
                        dR.T @ cross + R_y.T @ change[:M, M:],
                    )
                    for change, (dR, _) in zip(drho, directions, strict=True)
                ],
                axis=1,
            )
            return value, jac

        return evaluate

    y_anchor = None if anchor is None else flatten(*anchor)
    return unflatten(
        _fit(
            residual,
            y0,
            y_anchor,
            alpha,
            diagnostics,
            analytic=analytic,
            jacobian=jacobian,
            regularization=regularization,
            regularization_scale=regularization_scale,
        )
    )


@cache
def get_hermitian_basis(
    N: int, is_real: bool = False
) -> tuple[NDArray[np.inexact], ...]:
    """
    Return an orthonormal basis of the Hermitian matrices of size ``N``.

    Parameters
    ----------
    N : int
        Size of the matrices.
    is_real : bool, optional
        Whether the basis spans only the real symmetric matrices.

    Returns
    -------
    tuple of numpy.ndarray
        The basis matrices, orthonormal in the inner product
        ``Tr(A^dag B)``. They are read-only.

    """
    basis: list[NDArray[np.inexact]] = []
    for r, s in product(range(N), range(N)):
        H = np.zeros((N, N), dtype=float if is_real else complex)
        if r == s:
            H[r, r] = 1
        elif r < s:
            H[r, s] = H[s, r] = 1
        elif not is_real:
            H[r, s], H[s, r] = 1j, -1j
        else:
            continue
        H = H / np.sqrt(np.einsum("ij,ji->", H.conj().T, H))
        H.flags.writeable = False
        basis.append(H)
    return tuple(basis)


def matrix_to_vector(
    A: NDArray[np.inexact], is_hermitian: bool, is_real: bool = False
) -> list[float]:
    """
    Return a matrix as a vector of real numbers.

    Hermitian and complex square matrices are given by their coefficients in
    :func:`get_hermitian_basis`. Real non-Hermitian matrices and rectangular
    matrices are given by their entries. The vector contains the real parts
    and, unless ``is_hermitian`` or ``is_real``, the imaginary parts.

    Parameters
    ----------
    A : numpy.ndarray
        The matrix.
    is_hermitian : bool
        Whether ``A`` is Hermitian, so that its coefficients are real.
    is_real : bool, optional
        Whether ``A`` is real.

    Returns
    -------
    list of float
        The real numbers, as :func:`vector_to_matrix` takes them.

    """
    if A.shape[0] != A.shape[1] or (is_real and not is_hermitian):
        coeffs = list(A.ravel())
    else:
        coeffs = [
            np.einsum("ij,ji->", h.conj().T, A)
            for h in get_hermitian_basis(A.shape[0], is_real)
        ]
    x: list[float] = []
    for coeff in coeffs:
        x.append(float(coeff.real))
        if not is_hermitian and not is_real:
            x.append(float(coeff.imag))
    return x


def vector_to_matrix(
    x: Sequence[float] | NDArray[np.float64],
    shape: tuple[int, ...],
    is_hermitian: bool,
    is_real: bool = False,
    offset: int = 0,
) -> tuple[NDArray[np.inexact], int]:
    """
    Return the matrix held by real numbers from :func:`matrix_to_vector`.

    Parameters
    ----------
    x : sequence of float
        The real numbers.
    shape : tuple of int
        Shape of the matrix.
    is_hermitian : bool
        Whether the matrix is Hermitian.
    is_real : bool, optional
        Whether the matrix is real.
    offset : int, optional
        Where the matrix starts in ``x``.

    Returns
    -------
    A : numpy.ndarray
        The matrix.
    offset : int
        Where the matrix ends in ``x``, e.g., where the next one starts.

    """
    if shape[0] != shape[1] or (is_real and not is_hermitian):
        basis: Sequence[NDArray[np.inexact]] = [
            np.eye(shape[0] * shape[1])[n].reshape(shape)
            for n in range(shape[0] * shape[1])
        ]
    else:
        basis = get_hermitian_basis(shape[0], is_real)
    A: NDArray[np.inexact] = np.zeros(shape, dtype=float if is_real else complex)
    for h in basis:
        if is_hermitian or is_real:
            A = A + x[offset] * h
            offset = offset + 1
        else:
            A = A + (x[offset] + 1j * x[offset + 1]) * h
            offset = offset + 2
    return A, offset


def get_lagrangian(
    *,
    h0_kin_k: BlockMatrixLike,
    R: Sequence[BlockMatrixLike],
    Lambda: Sequence[BlockMatrixLike],
    D: Sequence[BlockMatrixLike],
    Lambda_c: Sequence[BlockMatrixLike],
    Delta_p: Sequence[BlockMatrixLike],
    rho_f: Sequence[BlockMatrixLike],
    rho_cf: Sequence[BlockMatrixLike],
    h_loc_energy: Sequence[float],
    beta: float,
    mu: float,
    projectors: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
    impurity_entropy: Sequence[float] | None = None,
    comm: Comm | None = None,
) -> float:
    r"""
    Return the RISB Lagrangian.

    Its stationary points are the solutions of RISB, and its value at a
    solution is the grand potential of RISB, so minus its derivative with
    respect to the temperature at fixed chemical potential is the entropy of
    RISB. It is written with the expectation values of a fixed state (or
    thermal ensemble) of each impurity problem, so its derivatives with
    respect to ``D`` and ``Lambda_c`` are taken at fixed state. All arguments are keyword-only, and the matrices are lists with an
    entry for each cluster, as stored by :class:`risb.LatticeSolver`.

    Parameters
    ----------
    h0_kin_k : risb.types.BlockMatrixLike
        Single-particle dispersion without the local terms of the clusters,
        indexed as k, orb_i, orb_j.
    R : list of risb.types.BlockMatrixLike
        Renormalization matrix from electrons to quasiparticles.
    Lambda : list of risb.types.BlockMatrixLike
        Correlation potential of quasiparticles.
    D : list of risb.types.BlockMatrixLike
        Hybridization coupling of the impurity problem, indexed as
        ``D[i][bl][a, alpha]`` with ``a`` a bath orbital.
    Lambda_c : list of risb.types.BlockMatrixLike
        Bath coupling of the impurity problem.
    Delta_p : list of risb.types.BlockMatrixLike
        Quasiparticle density matrix, as a variable of the Lagrangian.
    rho_f : list of risb.types.BlockMatrixLike
        f-electron density matrix of the impurity problem.
    rho_cf : list of risb.types.BlockMatrixLike
        c,f-electron density matrix of the impurity problem.
    h_loc_energy : list of float
        Expectation value of the local Hamiltonian of the physical orbitals in
        the impurity problem.
    beta : float
        Inverse temperature of the Fermi-Dirac smearing of the quasiparticles.
    mu : float
        Chemical potential.
    projectors : list of risb.types.BlockMatrixLike, optional
        The projectors onto the subspace of each cluster, as in
        :class:`risb.LatticeSolver`, at the k-points of ``h0_kin_k`` if they
        depend on k.
    gf_struct_mapping : list of mapping, optional
        The mapping from the blocks of each cluster to the blocks of
        ``h0_kin_k``, as in :class:`risb.LatticeSolver`. Default assumes the
        blocks of every cluster are the blocks of ``h0_kin_k``.
    impurity_entropy : list of float, optional
        Entropy of the impurity problem of each cluster, in the order of the
        clusters, when its states are a thermal ensemble at the inverse
        temperature ``beta``, e.g.,
        :attr:`risb.impurity_solvers.FockitImpuritySolver.entropy`. The
        Lagrangian then has the free energy of each impurity problem instead of
        its energy. Default is zero, the ground state.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``h0_kin_k`` at
        the k-points of this rank, e.g., :attr:`risb.LatticeSolver.comm`.
        Default is a single process.

    Returns
    -------
    float
        The Lagrangian.

    Notes
    -----
    Eq. 40 in the supplemental of `10.1103/PhysRevLett.118.126401
    <PRL126401_>`__, with the zero-temperature limit replaced by Fermi-Dirac
    smearing, written in the conventions of risb:

    .. math::

        L = -\frac{1}{\beta N_k} \sum_k \mathrm{Tr} \log \left( 1 +
        e^{-\beta (\mathcal{R} \epsilon_k \mathcal{R}^{\dagger} + \lambda - \mu)}
        \right)
        + \sum_i \Big[ \langle \hat{H}^{\mathrm{loc}}_i \rangle
        + 2 \, \mathrm{Re} \, \mathrm{Tr} (\mathcal{D}_i \rho^{cf}_i)
        + \mathrm{Tr} (\lambda^c_i \rho^f_i)
        - \mathrm{Tr} (\lambda_i^T \Delta^p_i)
        - \mathrm{Tr} (\lambda^c_i \Delta^p_i)
        - 2 \, \mathrm{Re} \, \mathrm{Tr} \left( \mathcal{D}_i
        \mathcal{R}_i^T \sqrt{\Delta^p_i (1 - \Delta^p_i)} \right) \Big],

    summed over blocks, with :math:`\mathcal{R}` and :math:`\lambda` of the
    clusters in the blocks of ``h0_kin_k`` from :func:`upfold`, as in
    :class:`risb.LatticeSolver`. The terms with the
    normalization of the impurity ground states are zero and left out.

    With a thermal ensemble of each impurity problem (Gibbs weights at
    ``beta``) the expectation values are thermal averages and
    :math:`-S_i / \beta` is added for each cluster, with
    :math:`S_i = -\sum_n w_n \log w_n` over the Gibbs weights :math:`w_n` of
    the states of impurity problem :math:`i`, so the stationary points are
    the solutions with that ensemble.

    With ghosts, each block of ``R`` has a row for each of its :math:`M`
    quasiparticles and a column for each of its :math:`n` orbitals. The
    filling of the quasiparticle bands is then :math:`n_g = \sum (M - n) / 2`
    more than the physical filling, summed over the blocks of the clusters,
    so :math:`\mu n_g` is added for the value to be the grand potential.

    .. _PRL126401: https://doi.org/10.1103/PhysRevLett.118.126401

    """
    n_clusters = len(R)
    # With ghosts each block of R has more rows (quasiparticles) than columns
    bath_size = [{bl: R_bl.shape[0] for bl, R_bl in R_i.items()} for R_i in R]
    n_ghost_electrons = sum(
        (R_bl.shape[0] - R_bl.shape[1]) / 2 for R_i in R for R_bl in R_i.values()
    )
    projectors_qp = projectors
    if n_ghost_electrons > 0:
        projectors_qp = get_ghost_projectors(
            h0_kin_k, bath_size, projectors, gf_struct_mapping
        )
    R_full, Lambda_full = upfold_r_lambda(
        R, Lambda, h0_kin_k, projectors_qp, gf_struct_mapping
    )

    # The term of the quasiparticles has -mu n_g from the ghost electrons
    comm = SerialComm() if comm is None else comm
    lagrangian = mu * n_ghost_electrons
    for bl, h0 in h0_kin_k.items():
        eigenvalues = np.linalg.eigvalsh(get_h_qp(R_full[bl], Lambda_full[bl], h0, mu))
        n_k = comm.allreduce(eigenvalues.shape[0])
        lagrangian -= comm.allreduce(np.sum(np.logaddexp(0, -beta * eigenvalues))) / (
            beta * n_k
        )

    for i in range(n_clusters):
        lagrangian += h_loc_energy[i]
        if impurity_entropy is not None:
            lagrangian -= impurity_entropy[i] / beta
        for bl in R[i]:
            Dp = Delta_p[i][bl]
            sqrt_term = sqrtm(Dp - Dp @ Dp)
            lagrangian += 2 * np.real(np.trace(D[i][bl] @ rho_cf[i][bl]))
            lagrangian += np.real(np.trace(Lambda_c[i][bl] @ rho_f[i][bl]))
            lagrangian -= np.real(np.trace(Lambda[i][bl].T @ Dp))
            lagrangian -= np.real(np.trace(Lambda_c[i][bl] @ Dp))
            lagrangian -= 2 * np.real(np.trace(D[i][bl] @ R[i][bl].T @ sqrt_term))
    return float(lagrangian)


def get_entropy_qp(
    eigenvalues: BlockRealArray, beta: float, mu: float, *, comm: Comm | None = None
) -> float:
    """
    Return the entropy of the quasiparticles per unit cell.

    Parameters
    ----------
    eigenvalues : risb.types.BlockRealArray
        Energies of the quasiparticle bands in each block, indexed as k, band,
        e.g., :attr:`risb.LatticeSolver.eigenvalues_qp`.
    beta : float
        Inverse temperature of the Fermi-Dirac occupations.
    mu : float
        Chemical potential.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``eigenvalues`` at
        the k-points of this rank, e.g., :attr:`risb.LatticeSolver.comm`.
        Default is a single process.

    Returns
    -------
    float
        ``-sum(f log f + (1 - f) log(1 - f)) / n_k`` over every band and
        k-point, with ``f`` the Fermi-Dirac occupations, as in the
        quasiparticle term of :func:`get_lagrangian`.

    """
    comm = SerialComm() if comm is None else comm
    entropy = 0.0
    for e in eigenvalues.values():
        entropy += comm.allreduce(_fermi_entropy(beta * (e - mu))) / comm.allreduce(
            e.shape[0]
        )
    return float(entropy)


def get_entropy_impurity(weights: NDArray[np.float64]) -> float:
    """
    Return the entropy of the states of the impurity problem of a cluster.

    Parameters
    ----------
    weights : numpy.ndarray
        Weights of the states of the impurity problem, e.g., the Gibbs
        weights :attr:`risb.impurity_solvers.FockitImpuritySolver.weights`.

    Returns
    -------
    float
        ``-sum(weights * log(weights))``, zero for a single state.

    """
    w = np.asarray(weights)
    w = w[w > 0]
    return float(-np.sum(w * np.log(w)))


def get_entropy(
    *,
    eigenvalues: BlockRealArray,
    beta: float,
    mu: float,
    impurity_entropy: Sequence[float],
    comm: Comm | None = None,
) -> float:
    """
    Return the entropy of RISB per unit cell.

    It is minus the derivative of :func:`get_lagrangian` at a solution with
    respect to the temperature at fixed chemical potential. All arguments are
    keyword-only.

    Parameters
    ----------
    eigenvalues : risb.types.BlockRealArray
        Energies of the quasiparticle bands in each block, indexed as k, band,
        e.g., :attr:`risb.LatticeSolver.eigenvalues_qp`.
    beta : float
        Inverse temperature.
    mu : float
        Chemical potential.
    impurity_entropy : list of float
        Entropy of the impurity problem of each cluster, in the order of the
        clusters, from :func:`get_entropy_impurity`, e.g.,
        :attr:`risb.impurity_solvers.FockitImpuritySolver.entropy`.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``eigenvalues`` at
        the k-points of this rank, e.g., :attr:`risb.LatticeSolver.comm`.
        Default is a single process.

    Returns
    -------
    float
        :func:`get_entropy_qp` plus the sum of ``impurity_entropy``.

    """
    return get_entropy_qp(eigenvalues, beta, mu, comm=comm) + float(
        np.sum(impurity_entropy)
    )


def get_thermal_grand_potential(
    *,
    eigenvalues: BlockRealArray,
    R: Sequence[BlockMatrixLike],
    Lambda: Sequence[BlockMatrixLike],
    D: Sequence[BlockMatrixLike],
    Lambda_c: Sequence[BlockMatrixLike],
    beta: float,
    mu: float,
    impurity_grand_potential: Sequence[float],
    comm: Comm | None = None,
) -> float:
    r"""
    Return the grand potential per unit cell of finite-temperature ghost RISB.

    It is the value at a solution of :class:`risb.ThermalLatticeSolver`. All
    arguments are keyword-only, and the matrices are lists with an entry for
    each cluster, as stored by :class:`risb.ThermalLatticeSolver`.

    Parameters
    ----------
    eigenvalues : risb.types.BlockRealArray
        Energies of the quasiparticle bands in each block, indexed as k, band,
        e.g., :attr:`risb.ThermalLatticeSolver.eigenvalues_qp`.
    R : list of risb.types.BlockMatrixLike
        Renormalization matrix from electrons to quasiparticles.
    Lambda : list of risb.types.BlockMatrixLike
        Correlation potential of quasiparticles.
    D : list of risb.types.BlockMatrixLike
        Hybridization coupling of the impurity problem.
    Lambda_c : list of risb.types.BlockMatrixLike
        Bath coupling of the impurity problem.
    beta : float
        Inverse temperature.
    mu : float
        Chemical potential.
    impurity_grand_potential : list of float
        Grand potential of the impurity problem of each cluster, in the order
        of the clusters, e.g.,
        :attr:`risb.impurity_solvers.FockitThermalImpuritySolver.grand_potential`.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``eigenvalues`` at
        the k-points of this rank, e.g., :attr:`risb.ThermalLatticeSolver.comm`.
        Default is a single process.

    Returns
    -------
    float
        The grand potential.

    Notes
    -----
    Eq. 196 of `arXiv:2603.20559 <arXiv260320559_>`__,
    :math:`\Omega_{\mathrm{qp}} + \sum_i (\Omega_{\mathrm{emb}, i} -
    \Omega_{0\mathrm{emb}, i})`, with :math:`\Omega_{\mathrm{qp}}` of the
    quasiparticle bands, :math:`\Omega_{\mathrm{emb}, i}` of the impurity
    problem, and :math:`\Omega_{0\mathrm{emb}, i}` of the quadratic
    embedding Hamiltonian of each block from
    :func:`get_h0_emb_grand_potential`.

    .. _arXiv260320559: https://arxiv.org/abs/2603.20559

    """
    comm = SerialComm() if comm is None else comm
    omega = 0.0
    for e in eigenvalues.values():
        omega -= comm.allreduce(np.sum(np.logaddexp(0, -beta * (e - mu)))) / (
            beta * comm.allreduce(e.shape[0])
        )
    for i, R_i in enumerate(R):
        omega += impurity_grand_potential[i]
        for bl in R_i:
            omega -= get_h0_emb_grand_potential(
                R_i[bl], Lambda[i][bl], D[i][bl], Lambda_c[i][bl], beta, mu
            )
    return float(omega)


def get_thermal_entropy(
    *,
    eigenvalues: BlockRealArray,
    R: Sequence[BlockMatrixLike],
    Lambda: Sequence[BlockMatrixLike],
    D: Sequence[BlockMatrixLike],
    Lambda_c: Sequence[BlockMatrixLike],
    beta: float,
    mu: float,
    impurity_entropy: Sequence[float],
    comm: Comm | None = None,
) -> float:
    """
    Return the entropy per unit cell of finite-temperature ghost RISB.

    It is minus the derivative of :func:`get_thermal_grand_potential` at a
    solution with respect to the temperature at fixed chemical potential. All
    arguments are keyword-only, as in :func:`get_thermal_grand_potential`.

    Parameters
    ----------
    eigenvalues : risb.types.BlockRealArray
        Energies of the quasiparticle bands in each block, indexed as k, band,
        e.g., :attr:`risb.ThermalLatticeSolver.eigenvalues_qp`.
    R : list of risb.types.BlockMatrixLike
        Renormalization matrix from electrons to quasiparticles.
    Lambda : list of risb.types.BlockMatrixLike
        Correlation potential of quasiparticles.
    D : list of risb.types.BlockMatrixLike
        Hybridization coupling of the impurity problem.
    Lambda_c : list of risb.types.BlockMatrixLike
        Bath coupling of the impurity problem.
    beta : float
        Inverse temperature.
    mu : float
        Chemical potential.
    impurity_entropy : list of float
        Entropy of the impurity problem of each cluster, in the order of the
        clusters, e.g.,
        :attr:`risb.impurity_solvers.FockitImpuritySolver.entropy`.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``eigenvalues`` at
        the k-points of this rank, e.g., :attr:`risb.ThermalLatticeSolver.comm`.
        Default is a single process.

    Returns
    -------
    float
        :func:`get_entropy_qp` plus the entropy of each impurity problem, minus
        the entropy of the quadratic embedding Hamiltonian of each block.

    Notes
    -----
    At a solution the grand potential is stationary in every matrix, so its
    derivative with respect to the temperature is that of each of its terms
    at fixed matrices, minus the entropy of each state.

    """
    entropy = get_entropy_qp(eigenvalues, beta, mu, comm=comm) + float(
        np.sum(impurity_entropy)
    )
    for i, R_i in enumerate(R):
        for bl in R_i:
            h = get_h0_emb(R_i[bl], Lambda[i][bl], D[i][bl], Lambda_c[i][bl], mu)
            entropy -= _fermi_entropy(beta * np.linalg.eigvalsh(h))
    return float(entropy)


def get_density_matrix_k(
    *,
    R_full: BlockMatrixLike,
    density_qp_k: BlockMatrixLike | None,
    rho_c: Sequence[BlockMatrixLike],
    weights: NDArray[np.float64] | None = None,
    projectors: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
    comm: Comm | None = None,
) -> BlockMatrix:
    r"""
    Return the density matrix of the electrons at each k-point.

    It is in the basis of the dispersion of the lattice, as the matrix of the
    single-particle density operator, ``rho[k, a, b] = <c^dag_b c_a>``. This is
    the transpose of the convention of :attr:`risb.LatticeSolver.rho_c`. All
    arguments are keyword-only.

    Parameters
    ----------
    R_full : risb.types.BlockMatrixLike
        Renormalization matrix of the lattice in each block, with a row for
        each quasiparticle and a column for each orbital, e.g.,
        :attr:`risb.LatticeSolver.R_full` or from :func:`upfold_r_lambda`. It
        can depend on k.
    density_qp_k : risb.types.BlockMatrixLike
        Quasiparticle density matrices at the supplied k-points, e.g.,
        :attr:`risb.LatticeSolver.density_qp_k`.
    weights : numpy.ndarray, optional
        Relative k-point weights. Omitting them gives equal weights.
    rho_c : list of risb.types.BlockMatrixLike
        Density matrix of the physical orbitals in the impurity problem of
        each cluster, e.g., :attr:`risb.LatticeSolver.rho_c`, from the same
        cycle as the other arguments.
    projectors : list of risb.types.BlockMatrixLike, optional
        The projectors onto the subspace of each cluster, as in
        :class:`risb.LatticeSolver`.
    gf_struct_mapping : list of mapping, optional
        The mapping from the blocks of each cluster to the blocks of the
        lattice. Default assumes they are the same.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, e.g.,
        :attr:`risb.LatticeSolver.comm`. ``density_qp_k`` and ``weights`` are
        at the k-points of this rank, as are ``R_full`` and ``projectors`` if
        they depend on k. Default is a single process.

    Returns
    -------
    risb.types.BlockMatrix
        The density matrix at each k-point, indexed as k, orb_i, orb_j.

    Notes
    -----
    The quasiparticles give :math:`\mathcal{R}^{\dagger}(k) n^{\mathrm{qp}}(k)
    \mathcal{R}(k)`, with :math:`n^{\mathrm{qp}}(k)` their density matrix. On
    each cluster its local part is replaced by the density matrix of the
    impurity problem, which also has the weight that is not in the
    quasiparticles.

    """
    if density_qp_k is None:
        msg = "Supply quasiparticle densities on the CSC k-point mesh."
        raise ValueError(msg)
    comm = SerialComm() if comm is None else comm
    density: BlockMatrix = {}
    for bl, n_qp in density_qp_k.items():
        density[bl] = _dagger(R_full[bl]) @ n_qp @ R_full[bl]
    if gf_struct_mapping is None:
        gf_struct_mapping = [{bl: bl for bl in density_qp_k} for _ in range(len(rho_c))]
    for i, rho_c_i in enumerate(rho_c):
        for bl, rho in rho_c_i.items():
            bl_full = gf_struct_mapping[i][bl]
            P = np.eye(rho.shape[-1]) if projectors is None else projectors[i][bl]
            coherent = _average_over_k(P @ density[bl_full] @ _dagger(P), weights, comm)
            density[bl_full] = (
                density[bl_full] + _dagger(P) @ (np.transpose(rho) - coherent) @ P
            )
    return density


def project_charge_neutral_density_matrix_k(
    *,
    density_k: BlockMatrixLike,
    n_target: float,
    weights: NDArray[np.float64] | None = None,
    comm: Comm | None = None,
) -> BlockMatrix:
    """
    Return the nearest bounded density with the target total charge.

    Parameters
    ----------
    density_k : risb.types.BlockMatrixLike
        Hermitian physical density matrices, indexed as k, orbital, orbital,
        in the convention of :func:`get_density_matrix_k`.
    n_target : float
        Physical electrons per cell in the supplied band window, summed
        over blocks. Exclude ghost electrons. Matching the weighted DFT
        window occupations makes the exported charge correction neutral.
    weights : numpy.ndarray, optional
        Relative, nonnegative k-point weights, including IBZ multiplicities.
        They contain no occupations. Omitting them gives equal weights.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``density_k``
        and ``weights`` at the k-points of this rank, e.g.,
        :attr:`risb.LatticeSolver.comm`. Default is a single process.

    Returns
    -------
    risb.types.BlockMatrix
        New density matrices with eigenvalues in [0, 1] and the requested
        weighted trace. The input is unchanged.

    Notes
    -----
    Minimize the weighted sum of squared Frobenius distances to density_k,
    subject to the occupation bounds and one global electron count. The
    eigenvectors are retained; each eigenvalue n becomes clip(n + shift, 0, 1),
    with one shift shared by all k-points and blocks. No smearing is used.
    This changes only the exported density, not the RISB state or residuals.

    """
    if not density_k:
        msg = "Supply density matrices on the CSC k-point mesh."
        raise ValueError(msg)
    comm = SerialComm() if comm is None else comm
    n_k = next(iter(density_k.values())).shape[0]
    # A rank can have no k-points, but the whole mesh must have some
    n_k_mesh = comm.allreduce(n_k)
    eigenvalues: BlockRealArray = {}
    eigenvectors: BlockMatrix = {}
    for bl, rho in density_k.items():
        if (
            rho.ndim != 3
            or rho.shape[0] != n_k
            or n_k_mesh == 0
            or rho.shape[1] == 0
            or rho.shape[1] != rho.shape[2]
        ):
            msg = "Density blocks must be square matrices on the same nonempty k-point mesh."
            raise ValueError(msg)
        if not np.all(np.isfinite(rho)) or not np.allclose(
            rho, _dagger(rho), rtol=1e-10, atol=1e-12
        ):
            msg = "Density matrices must be finite and Hermitian."
            raise ValueError(msg)
        values, eigenvectors_bl = np.linalg.eigh(0.5 * (rho + _dagger(rho)))
        eigenvalues[bl] = np.asarray(values, dtype=float)
        eigenvectors[bl] = eigenvectors_bl

    mesh_weights = np.ones(n_k) if weights is None else np.asarray(weights, dtype=float)
    total_weight = comm.allreduce(mesh_weights.sum())
    if (
        mesh_weights.shape != (n_k,)
        or not np.all(np.isfinite(mesh_weights))
        or np.any(mesh_weights < 0)
        or not np.isfinite(total_weight)
        or total_weight <= 0
    ):
        msg = "Supply finite, nonnegative k-point weights with a positive sum."
        raise ValueError(msg)
    mesh_weights = mesh_weights / total_weight
    capacity = sum(values.shape[1] for values in eigenvalues.values())
    if not np.isfinite(n_target) or not 0 <= n_target <= capacity:
        msg = "n_target must lie between zero and the physical band-window capacity."
        raise ValueError(msg)

    if n_target == 0:
        return {bl: np.zeros_like(rho) for bl, rho in density_k.items()}
    if n_target == capacity:
        return {
            bl: np.broadcast_to(np.eye(rho.shape[1], dtype=rho.dtype), rho.shape).copy()
            for bl, rho in density_k.items()
        }

    def charge_error(shift: float) -> float:
        charge = sum(
            mesh_weights @ np.clip(values + shift, 0, 1).sum(axis=1)
            for values in eigenvalues.values()
        )
        return float(comm.allreduce(charge) - n_target)

    # The shifts that empty and fill every state on the whole mesh
    largest = max(
        float(np.max(values, initial=-np.inf)) for values in eigenvalues.values()
    )
    smallest = min(
        float(np.min(values, initial=np.inf)) for values in eigenvalues.values()
    )
    lower = -max(comm.allgather(largest))
    upper = 1 - min(comm.allgather(smallest))
    shift = brentq(charge_error, lower, upper, xtol=1e-14)
    return {
        bl: (eigenvectors_bl * np.clip(eigenvalues[bl] + shift, 0, 1)[:, None, :])
        @ _dagger(eigenvectors_bl)
        for bl, eigenvectors_bl in eigenvectors.items()
    }


def get_band_energy(
    h0_k: BlockMatrixLike,
    density_k: BlockMatrixLike,
    *,
    weights: NDArray[np.float64] | None = None,
    comm: Comm | None = None,
) -> float:
    """
    Return the energy of a dispersion with a density matrix at each k-point.

    Parameters
    ----------
    h0_k : risb.types.BlockMatrixLike
        Single-particle dispersion, indexed as k, orb_i, orb_j.
    density_k : risb.types.BlockMatrixLike
        Density matrix at each k-point in the convention of
        :func:`get_density_matrix_k`, e.g., its result, or the occupations of
        the bands of a DFT calculation on the diagonal.
    weights : numpy.ndarray, optional
        Relative k-point weights. Omitting them gives equal weights.
    comm : risb.helpers_mpi.Comm, optional
        Communicator of the ranks that split the k-points, with ``h0_k``,
        ``density_k`` and ``weights`` at the k-points of this rank, e.g.,
        :attr:`risb.LatticeSolver.comm`. Default is a single process.

    Returns
    -------
    float
        Weighted band energy summed over blocks.

    """
    comm = SerialComm() if comm is None else comm
    energy = 0.0
    for bl, h0 in h0_k.items():
        energy += float(
            _average_over_k(
                np.real(np.einsum("kab,kba->k", h0, density_k[bl])), weights, comm
            )
        )
    return float(energy)


def get_total_energy(
    *,
    dft_total_energy: float,
    dft_band_energy: float,
    band_energy: float,
    interaction_energy: float,
    double_counting_energy: float,
) -> float:
    """
    Return the total energy of DFT+RISB.

    All arguments are keyword-only.

    Parameters
    ----------
    dft_total_energy : float
        Total energy of the DFT calculation.
    dft_band_energy : float
        Energy of the DFT bands of the lattice dispersion with their DFT
        occupations, from :func:`get_band_energy`.
    band_energy : float
        Energy of the lattice dispersion with the density matrix of RISB,
        from :func:`get_band_energy` and :func:`get_density_matrix_k`.
    interaction_energy : float
        Expectation value of the interaction in the impurity problem of every
        cluster, summed.
    double_counting_energy : float
        Energy of the double counting, summed over clusters.

    Returns
    -------
    float
        ``dft_total_energy - dft_band_energy + band_energy +
        interaction_energy - double_counting_energy``.

    """
    return (
        dft_total_energy
        - dft_band_energy
        + band_energy
        + interaction_energy
        - double_counting_energy
    )


def upfold(
    A: Sequence[BlockMatrixLike],
    h0_k: BlockMatrixLike,
    projectors: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
    outside: float = 0.0,
) -> BlockMatrix:
    """
    Return the matrices of the clusters in the blocks of the lattice.

    Parameters
    ----------
    A : list of risb.types.BlockMatrixLike
        A matrix for each cluster, e.g., ``R`` or ``Lambda``.
    h0_k : risb.types.BlockMatrixLike
        Dispersion of the lattice, which sets its blocks and their size.
    projectors : list of risb.types.BlockMatrixLike, optional
        The projectors onto the subspace of each cluster, as in
        :class:`risb.LatticeSolver`. They can depend on k. Without them there
        is one cluster, the whole unit cell.
    gf_struct_mapping : list of mapping, optional
        The mapping from the blocks of each cluster to the blocks of ``h0_k``.
        Default assumes they are the same.
    outside : float, optional
        Multiple of the identity on the orbitals that are in no cluster, e.g.,
        1 for ``R`` and 0 for ``Lambda``.

    Returns
    -------
    risb.types.BlockMatrix
        ``sum_i P_i^dag A_i P_i + outside (1 - sum_i P_i^dag P_i)`` in each
        block of ``h0_k``, at each k-point if the projectors depend on k. A
        block has as many rows and columns as the projectors into it have
        columns (or as ``A`` has, without projectors), and otherwise the size
        of the block of ``h0_k``. With the projectors from
        :func:`get_ghost_projectors` this is the number of quasiparticles,
        ghosts included.

    """
    if gf_struct_mapping is None:
        gf_struct_mapping = [{bl: bl for bl in h0_k} for _ in range(len(A))]
    size = {bl: h0.shape[-1] for bl, h0 in h0_k.items()}
    for i, A_i in enumerate(A):
        for bl, A_bl in A_i.items():
            P = A_bl if projectors is None else projectors[i][bl]
            size[gf_struct_mapping[i][bl]] = P.shape[-1]
    A_full: BlockMatrix = {}
    covered: BlockMatrix = {}
    for bl, n in size.items():
        # Accumulated out of place, so it is only complex if needed
        A_full[bl] = np.zeros((n, n))
        covered[bl] = np.zeros((n, n))
    for i, A_i in enumerate(A):
        for bl, A_bl in A_i.items():
            bl_full = gf_struct_mapping[i][bl]
            if projectors is None:
                A_full[bl_full] = A_full[bl_full] + A_bl
                covered[bl_full] = covered[bl_full] + np.eye(A_bl.shape[-1])
            else:
                P = projectors[i][bl]
                A_full[bl_full] = A_full[bl_full] + _dagger(P) @ A_bl @ P
                covered[bl_full] = covered[bl_full] + _dagger(P) @ P
    for bl, n in size.items():
        A_full[bl] = A_full[bl] + outside * (np.eye(n) - covered[bl])
    return A_full


def upfold_r_lambda(
    R: Sequence[BlockMatrixLike],
    Lambda: Sequence[BlockMatrixLike],
    h0_kin_k: BlockMatrixLike,
    projectors_qp: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
) -> tuple[BlockMatrix, BlockMatrix]:
    """
    Return ``R`` and ``Lambda`` of the clusters in the blocks of the lattice, also with ghosts.

    Parameters
    ----------
    R : list of risb.types.BlockMatrixLike
        Renormalization matrix of each cluster, with a row for each
        quasiparticle and a column for each orbital.
    Lambda : list of risb.types.BlockMatrixLike
        Correlation potential of the quasiparticles of each cluster.
    h0_kin_k : risb.types.BlockMatrixLike
        Dispersion of the lattice, which sets its blocks and their size.
    projectors_qp : list of risb.types.BlockMatrixLike, optional
        The projectors onto the quasiparticles of each cluster, from
        :func:`get_ghost_projectors` with ghosts, and otherwise the projectors
        onto the subspace of each cluster, as in :class:`risb.LatticeSolver`.
    gf_struct_mapping : list of mapping, optional
        The mapping from the blocks of each cluster to the blocks of
        ``h0_kin_k``. Default assumes they are the same.

    Returns
    -------
    R_full : risb.types.BlockMatrix
        ``R`` in each block of ``h0_kin_k``, with a row for each quasiparticle
        and a column for each orbital, and ``R = 1`` on the orbitals in no
        cluster.
    Lambda_full : risb.types.BlockMatrix
        ``Lambda`` in each block of ``h0_kin_k``, a matrix on the
        quasiparticles, with ``Lambda = 0`` on the orbitals in no cluster.

    Notes
    -----
    With ghosts ``R`` has more rows than columns. It is padded with zero
    columns to be square and upfolded with :func:`upfold`, which leaves the
    columns after the orbitals of the block zero, so they are dropped.

    """
    R_padded = [
        {
            bl: np.hstack(
                [R_bl, np.zeros((R_bl.shape[0], R_bl.shape[0] - R_bl.shape[1]))]
            )
            for bl, R_bl in R_i.items()
        }
        for R_i in R
    ]
    R_full = upfold(R_padded, h0_kin_k, projectors_qp, gf_struct_mapping, outside=1)
    R_full = {bl: R_full[bl][..., : h0.shape[-1]] for bl, h0 in h0_kin_k.items()}
    Lambda_full = upfold(Lambda, h0_kin_k, projectors_qp, gf_struct_mapping)
    return R_full, Lambda_full


def get_ghost_projectors(
    h0_k: BlockMatrixLike,
    bath_size: Sequence[Mapping[str, int]],
    projectors: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
) -> list[BlockMatrix]:
    """
    Return the projectors onto the quasiparticles of each cluster in ghost RISB.

    The quasiparticle space of a block of ``h0_k`` is its orbitals followed by
    the ghost orbitals of the clusters, in the order of the clusters and their
    blocks. A cluster block with ``n`` orbitals and ``bath_size`` ``M`` has
    ``M`` quasiparticles: the first ``n`` are on its orbitals, as in
    ``projectors``, and the other ``M - n`` are its ghost orbitals.

    Parameters
    ----------
    h0_k : risb.types.BlockMatrixLike
        Dispersion of the lattice, which sets its blocks and their size.
    bath_size : list of mapping
        Number of quasiparticles (bath orbitals of the impurity problem) of
        each block of each cluster.
    projectors : list of risb.types.BlockMatrixLike, optional
        The projectors onto the subspace of each cluster, as in
        :class:`risb.LatticeSolver`. They can depend on k. Without them there
        is one cluster, the whole unit cell.
    gf_struct_mapping : list of mapping, optional
        The mapping from the blocks of each cluster to the blocks of ``h0_k``.
        Default assumes they are the same.

    Returns
    -------
    list of risb.types.BlockMatrix
        Projector onto the quasiparticles of each cluster, with a row for each
        quasiparticle of the cluster block and a column for each quasiparticle
        of the block of ``h0_k``, at each k-point if ``projectors`` depend on
        k.

    Notes
    -----
    :func:`upfold_r_lambda` uses these projectors to put ``R`` and ``Lambda``
    of the clusters in the blocks of ``h0_k``.

    """
    if gf_struct_mapping is None:
        gf_struct_mapping = [{bl: bl for bl in h0_k} for _ in range(len(bath_size))]
    if projectors is None:
        projectors = [{bl: np.eye(h0.shape[-1]) for bl, h0 in h0_k.items()}]
    # Index of the first ghost orbital of each cluster block
    first_ghost: list[dict[str, int]] = []
    size = {bl: h0.shape[-1] for bl, h0 in h0_k.items()}
    for i, sizes in enumerate(bath_size):
        first_ghost.append({})
        for bl, M in sizes.items():
            bl_full = gf_struct_mapping[i][bl]
            first_ghost[i][bl] = size[bl_full]
            size[bl_full] += M - projectors[i][bl].shape[-2]
    projectors_qp: list[BlockMatrix] = []
    for i, sizes in enumerate(bath_size):
        projectors_qp.append({})
        for bl, M in sizes.items():
            P = np.asarray(projectors[i][bl])
            n_orb, n_band = P.shape[-2:]
            P_qp = np.zeros((*P.shape[:-2], M, size[gf_struct_mapping[i][bl]]), P.dtype)
            P_qp[..., :n_orb, :n_band] = P
            start = first_ghost[i][bl]
            P_qp[..., n_orb:, start : start + M - n_orb] = np.eye(M - n_orb)
            projectors_qp[i][bl] = P_qp
    return projectors_qp


def get_sigma_w(
    omega: complex | NDArray[np.inexact],
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    mu: float = 0.0,
    h0_loc: NDArray[np.inexact] | None = None,
) -> NDArray[np.inexact]:
    """
    Return the local self-energy of RISB, also with ghosts.

    Parameters
    ----------
    omega : complex or numpy.ndarray
        Frequencies, relative to the chemical potential, e.g., ``w + 1j * eta``
        or Matsubara frequencies.
    R : numpy.ndarray
        Renormalization matrix of a block of a cluster, with a row for each
        quasiparticle and a column for each orbital.
    Lambda : numpy.ndarray
        Correlation potential of the quasiparticles of the block.
    mu : float, optional
        Chemical potential.
    h0_loc : numpy.ndarray, optional
        Local non-interacting terms of the orbitals of the block.

    Returns
    -------
    numpy.ndarray
        ``Sigma(omega)``, with the frequencies along the first axes.

    Notes
    -----
    The self-energy of the Green's function ``R^dag (w + mu - H_qp)^-1 R`` at
    every k-point is ``Sigma(w) = w + mu - h0_loc - [R^dag (w + mu -
    Lambda)^-1 R]^-1``, Eq. 11 of `arXiv:2601.16401
    <https://arxiv.org/abs/2601.16401>`__. It is evaluated in the form of its
    poles, Eq. B7 there (equivalently Eq. B10), with ``z = w + mu``, ``S =
    R^dag R`` and ``Q`` the projector onto the quasiparticles that ``R`` does
    not reach (the ghosts),

    ``Sigma(z) = (1 - S^-1) z + S^-1 R^dag Lambda R S^-1
    + S^-1 R^dag Lambda Q (z - Q Lambda Q)^-1 Q Lambda R S^-1 - h0_loc``,

    which is only singular at its poles, the eigenvalues of ``Q Lambda Q`` on
    the ghosts. The sign of its second term is printed as minus in Eq. B7
    there. Without ghosts it is ``(1 - Z^-1) z + R^-1 Lambda R^-dag -
    h0_loc`` with ``Z = R^dag R``. The derivation is in
    :doc:`/explanations/self_energy`.

    """
    z = (np.asarray(omega) + mu)[..., None, None]
    S, poles, B = _self_energy_poles(R, Lambda)
    S_inv = np.linalg.inv(S)
    residues = (B / (z - poles)) @ _dagger(B)
    sigma: NDArray[np.inexact] = (
        (np.eye(len(S)) - S_inv) * z
        + S_inv @ _dagger(R) @ Lambda @ R @ S_inv
        + S_inv @ residues @ S_inv
    )
    if h0_loc is not None:
        sigma = sigma - h0_loc
    return sigma


def get_z(
    R: NDArray[np.inexact], Lambda: NDArray[np.inexact], mu: float = 0.0
) -> NDArray[np.inexact]:
    """
    Return the quasiparticle weight of RISB, also with ghosts.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix of a block of a cluster, with a row for each
        quasiparticle and a column for each orbital.
    Lambda : numpy.ndarray
        Correlation potential of the quasiparticles of the block.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    numpy.ndarray
        ``Z = [1 - dSigma/dw (0)]^-1`` of :func:`get_sigma_w`. Without
        ghosts it is ``R^dag R``.

    Notes
    -----
    With the poles ``e_j`` of :func:`get_sigma_w`, the eigenvalues of ``Q
    Lambda Q`` on the ghosts with eigenvectors ``v_j``, and ``B`` the matrix
    with the columns ``R^dag Lambda v_j``, ``1 - dSigma/dw (0) = S^-1 (S
    + B diag(1 / (mu - e_j)^2) B^dag) S^-1``, so by the Woodbury identity
    ``Z = S - B [diag((mu - e_j)^2) + B^dag S^-1 B]^-1 B^dag``. It is finite
    when a pole is at ``mu``, e.g., ``Z = 0`` in a Mott insulator. The
    derivation is in :doc:`/explanations/self_energy`.

    """
    S, poles, B = _self_energy_poles(R, Lambda)
    middle = np.diag((mu - poles) ** 2) + _dagger(B) @ np.linalg.pinv(S) @ B
    Z: NDArray[np.inexact] = S - B @ np.linalg.pinv(middle) @ _dagger(B)
    return Z


def get_g0_k_w(
    omega: NDArray[np.inexact], h0_k: BlockMatrixLike, mu: float = 0.0
) -> BlockMatrix:
    """
    Return the non-interacting Green's function at each k-point and frequency.

    Parameters
    ----------
    omega : numpy.ndarray
        Frequencies, relative to the chemical potential, e.g., ``w + 1j * eta``
        or Matsubara frequencies.
    h0_k : risb.types.BlockMatrixLike
        Single-particle dispersion, indexed as k, orb_i, orb_j.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    risb.types.BlockMatrix
        ``[w + mu - h0_k]^-1`` in each block, indexed as k, frequency, orb_i,
        orb_j.

    """
    g0_k_w: BlockMatrix = {}
    for bl, h0 in h0_k.items():
        eigenvalues, eigenvectors = np.linalg.eigh(h0)
        g0_k_w[bl] = _resolvent(omega, mu, eigenvalues, eigenvectors, eigenvectors)
    return g0_k_w


def get_g_qp_k_w(
    omega: NDArray[np.inexact],
    R_full: BlockMatrixLike,
    Lambda_full: BlockMatrixLike,
    h0_kin_k: BlockMatrixLike,
    mu: float = 0.0,
) -> BlockMatrix:
    """
    Return the Green's function of the quasiparticles at each k-point and frequency.

    Parameters
    ----------
    omega : numpy.ndarray
        Frequencies, relative to the chemical potential, e.g., ``w + 1j * eta``
        or Matsubara frequencies.
    R_full : risb.types.BlockMatrixLike
        Renormalization matrix of the lattice in each block, with a row for
        each quasiparticle and a column for each orbital, e.g.,
        :attr:`risb.LatticeSolver.R_full`. It can depend on k.
    Lambda_full : risb.types.BlockMatrixLike
        Correlation potential of the quasiparticles of the lattice in each
        block, e.g., :attr:`risb.LatticeSolver.Lambda_full`.
    h0_kin_k : risb.types.BlockMatrixLike
        Single-particle dispersion without the local terms of the clusters,
        e.g., :attr:`risb.LatticeSolver.h0_kin_k`.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    risb.types.BlockMatrix
        ``[w + mu - H_qp(k)]^-1`` in each block, with ``H_qp(k) = R h0_kin_k
        R^dag + Lambda``, indexed as k, frequency, quasiparticle,
        quasiparticle.

    """
    g_qp_k_w: BlockMatrix = {}
    for bl, h0 in h0_kin_k.items():
        eigenvalues, eigenvectors = np.linalg.eigh(
            get_h_qp(R_full[bl], Lambda_full[bl], h0)
        )
        g_qp_k_w[bl] = _resolvent(omega, mu, eigenvalues, eigenvectors, eigenvectors)
    return g_qp_k_w


def get_g_k_w(
    omega: NDArray[np.inexact],
    R_full: BlockMatrixLike,
    Lambda_full: BlockMatrixLike,
    h0_kin_k: BlockMatrixLike,
    mu: float = 0.0,
) -> BlockMatrix:
    """
    Return the Green's function of RISB at each k-point and frequency.

    Parameters
    ----------
    omega : numpy.ndarray
        Frequencies, relative to the chemical potential, e.g., ``w + 1j * eta``
        or Matsubara frequencies.
    R_full : risb.types.BlockMatrixLike
        Renormalization matrix of the lattice in each block, with a row for
        each quasiparticle and a column for each orbital, e.g.,
        :attr:`risb.LatticeSolver.R_full`. It can depend on k.
    Lambda_full : risb.types.BlockMatrixLike
        Correlation potential of the quasiparticles of the lattice in each
        block, e.g., :attr:`risb.LatticeSolver.Lambda_full`.
    h0_kin_k : risb.types.BlockMatrixLike
        Single-particle dispersion without the local terms of the clusters,
        e.g., :attr:`risb.LatticeSolver.h0_kin_k`.
    mu : float, optional
        Chemical potential.

    Returns
    -------
    risb.types.BlockMatrix
        ``R^dag [w + mu - H_qp(k)]^-1 R`` in each block, indexed as k,
        frequency, orb_i, orb_j. It is also the Green's function from Dyson's
        equation with the self-energy :func:`get_sigma_w` of each cluster.

    """
    g_k_w: BlockMatrix = {}
    for bl, h0 in h0_kin_k.items():
        eigenvalues, eigenvectors = np.linalg.eigh(
            get_h_qp(R_full[bl], Lambda_full[bl], h0)
        )
        left = _dagger(R_full[bl]) @ eigenvectors
        g_k_w[bl] = _resolvent(omega, mu, eigenvalues, left, left)
    return g_k_w


def get_g_w_loc(
    g_k_w: BlockMatrixLike,
    projectors: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
) -> list[BlockMatrix]:
    """
    Return the local Green's function of each cluster.

    Parameters
    ----------
    g_k_w : risb.types.BlockMatrixLike
        Green's function in each block of the lattice, indexed as k,
        frequency, orb_i, orb_j, on a uniform mesh, e.g., from
        :func:`get_g_k_w`.
    projectors : list of risb.types.BlockMatrixLike, optional
        The projectors onto the subspace of each cluster, as in
        :class:`risb.LatticeSolver`. They can depend on k. Without them there
        is one cluster, the whole unit cell.
    gf_struct_mapping : list of mapping, optional
        The mapping from the blocks of each cluster to the blocks of
        ``g_k_w``. Default assumes they are the same.

    Returns
    -------
    list of risb.types.BlockMatrix
        The average over k of ``P g_k_w P^dag`` in each block of each cluster,
        indexed as frequency, orb_i, orb_j.

    """
    if projectors is None:
        return [{bl: np.mean(g, axis=0) for bl, g in g_k_w.items()}]
    if gf_struct_mapping is None:
        gf_struct_mapping = [{bl: bl for bl in g_k_w} for _ in range(len(projectors))]
    g_w_loc: list[BlockMatrix] = []
    for i, P_i in enumerate(projectors):
        g_w_loc.append({})
        for bl, P in P_i.items():
            # A frequency axis, after the k-points if P depends on k
            P_w = np.asarray(P)[..., None, :, :]
            g = g_k_w[gf_struct_mapping[i][bl]]
            g_w_loc[i][bl] = np.mean(P_w @ g @ _dagger(P_w), axis=0)
    return g_w_loc


def get_h_qp(
    R: NDArray[np.inexact],
    Lambda: NDArray[np.inexact],
    h0_kin_k: NDArray[np.inexact],
    mu: float = 0,
) -> NDArray[np.inexact]:
    r"""
    Construct the quasiparticle Hamiltonian :math:`\hat{H}^{\mathrm{qp}}`.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix from electrons to quasiparticles. It can
        depend on k, indexed as k, orb_i, orb_j.
    Lambda : numpy.ndarray
        Correlation potential of quasiparticles. It can depend on k.
    h0_kin_k : numpy.ndarray
        Single-particle dispersion between local clusters. Indexed as
        k, orb_i, orb_j
    mu : float, optional
        Chemical potential

    Return
    ------
    h_qp : numpy.ndarray
        Indexed as k, orb_i, orb_j

    Notes
    -----
    Eq. A34 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    # h_qp = np.einsum('ac,cdk,db->kab', R, h0_kin_k, R.conj().T, optimize='optimal') + (Lambda - mu*np.eye(Lambda.shape[0]))
    h_qp: NDArray[np.inexact] = R @ h0_kin_k @ _dagger(R) + (
        Lambda - mu * np.eye(Lambda.shape[-1])
    )
    if not np.allclose(h_qp, np.swapaxes(h_qp, 1, 2).conj()):
        warnings.warn("H_qp is not Hermitian !", RuntimeWarning, stacklevel=2)
    # eigenvalues, eigenvectors = np.linalg.eigh(h_qp)
    # return (eigenvalues, eigenvectors)
    return h_qp


def get_h0_kin_k_R(
    R: NDArray[np.inexact],
    h0_kin_k: NDArray[np.inexact],
    eigenvectors: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    """
    Return the matrix representation of the lopsided kinetic energy term in the quasiparticle Hamiltonian of RISB.

    Parameters
    ----------
    R : numpy.ndarray
        Rormalization matrix from electrons to quasiparticles.
    h0_kin_k : numpy.ndarray
        Single-particle dispersion between local clusters. Indexed as
        k, orb_i, orb_j.
    eigenvectors : numpy.ndarray
        Eigenvectors of quasiparticle Hamiltonian. Indexed as k, each column
        an eigenvector.

    Returns
    -------
    h0_kin_k_R : numpy.ndarray
        Matrix representation of lopsided quasiparticle Hamiltonian.

    Notes
    -----
    This is equivalent to the kinetic part of ``H^qp`` with the inverse of
    the renormalization matrix `R` multiplied on the left.

    """
    h0_kin_k_R: NDArray[np.inexact] = h0_kin_k @ _dagger(R) @ eigenvectors
    return h0_kin_k_R


def get_R_h0_kin_k_R(
    R: NDArray[np.inexact],
    h0_kin_k: NDArray[np.inexact],
    eigenvectors: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    """
    Return the matrix representation of the kinetic energy term in the quasiparticle Hamiltonian of RISB.

    Parameters
    ----------
    R : numpy.ndarray
        Renormalization matrix from quasiparticles to electrons.
    h0_kin_k : numpy.ndarray
        Single-particle dispersion between local clusters. Indexed as
        k, orb_i, orb_j.
    eigenvectors : numpy.ndarray
        Eigenvectors of quasiparticle Hamiltonian. Indexed as k, each column
        an eigenvector.

    Returns
    -------
    R_h0_kin_k_R : numpy.ndarray
        Matrix representation of kinetic part of quasiparticle
        Hamiltonian ``H^qp``.

    """
    R_h0_kin_k_R: NDArray[np.inexact] = np.einsum(
        "pa,kac,cd,kdb->kpb", R, h0_kin_k, R.conj().T, eigenvectors
    )
    return R_h0_kin_k_R


# \sum_n \sum_k [A_k P_k]_{an} [D_k]_n  [P_k^+ B_k]_{nb}
def get_rho_qp(
    eigenvectors: NDArray[np.inexact],
    weighted_occupations: NDArray[np.float64],
    P: NDArray[np.inexact] | None = None,
) -> NDArray[np.inexact]:
    r"""
    Return the single-particle density matrix of the quasiparticle Hamiltonian :math:`\hat{H}^{\mathrm{qp}}`.

    Parameters
    ----------
    eigenvectors : numpy.ndarray
        Eigenvectors of quasiparticle Hamiltonian.
    weighted_occupations : numpy.ndarray
        k-point weights times the quasiparticle occupations, indexed as k, band.
    P : numpy.ndarray, optional
        Projection matrix onto correlated subspace.

    Returns
    -------
    rho_qp : numpy.ndarray
        Quasiparticle density matrix from mean-field.

    Notes
    -----
    Eqs. 32 and 34 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__, but not in
    the natural-basis gauge. See Eq. 112 in the supplemental of
    `10.1103/PhysRevLett.118.126401 <PRL126401_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008
    .. _PRL126401: https://doi.org/10.1103/PhysRevLett.118.126401

    """
    eigenvectors_dag = np.swapaxes(eigenvectors.conj(), -1, -2)
    if P is None:
        rho_qp: NDArray[np.inexact] = np.einsum(
            "kan,kn,knb->ab", eigenvectors, weighted_occupations, eigenvectors_dag
        ).T
        return rho_qp
    P_dag = np.swapaxes(P.conj(), -2, -1)
    middle = np.einsum(
        "kan,kn,knb->kab", eigenvectors, weighted_occupations, eigenvectors_dag
    )
    return np.sum(P @ middle @ P_dag, axis=0).T


def get_outside_filling_k(
    eigenvectors: BlockMatrixLike,
    occupations: Mapping[str, NDArray[np.float64]],
    cluster_projector: BlockMatrixLike,
) -> NDArray[np.float64]:
    r"""
    Return the number of electrons on the orbitals in no cluster at each k-point.

    Parameters
    ----------
    eigenvectors : risb.types.BlockMatrixLike
        Eigenvectors :math:`v_n(k)` of the bands at each k-point, indexed as
        k, orbital, band.
    occupations : mapping of str to numpy.ndarray
        Occupations :math:`f_n(k)` of the bands, indexed as k, band.
    cluster_projector : risb.types.BlockMatrixLike
        Projector :math:`C` onto the quasiparticles of the clusters in each
        block, :math:`\sum_i P_i^\dagger P_i`. It can depend on k.

    Returns
    -------
    numpy.ndarray
        :math:`\sum_{\mathrm{blocks}} \sum_n f_n(k) (1 - v_n^\dagger(k) C v_n(k))`,
        which is :math:`\mathrm{Tr}[(1 - C) \rho(k)]`, indexed as k.

    """
    filling = np.zeros(next(iter(occupations.values())).shape[0])
    for bl, V in eigenvectors.items():
        in_clusters = np.sum(V.conj() * (cluster_projector[bl] @ V), axis=-2).real
        filling = filling + np.sum(occupations[bl] * (1 - in_clusters), axis=-1)
    return filling


def get_outside_filling_slope_k(
    eigenvectors: BlockMatrixLike,
    occupation_differences: Mapping[str, NDArray[np.float64]],
    cluster_projector: BlockMatrixLike,
) -> NDArray[np.float64]:
    r"""
    Return the derivative of :func:`get_outside_filling_k` at each k-point when the levels of the clusters move with the chemical potential.

    The bands are those of :math:`H(k) + s C` filled up to :math:`\mu + s`,
    and the derivative is at :math:`s = 0`. Relative to the chemical
    potential, only the orbitals in no cluster move.

    Parameters
    ----------
    eigenvectors : risb.types.BlockMatrixLike
        Eigenvectors :math:`v_n(k)` of :math:`H(k)`, indexed as k, orbital,
        band.
    occupation_differences : mapping of str to numpy.ndarray
        :math:`\Delta_{mn}(k) = (f_m - f_n) / (\epsilon_m - \epsilon_n)`, with
        :math:`f'(\epsilon_n)` for :math:`m = n`, from
        :meth:`~risb.kintegration.BandKIntegrator.occupation_divided_differences`,
        indexed as k, band, band.
    cluster_projector : risb.types.BlockMatrixLike
        As in :func:`get_outside_filling_k`.

    Returns
    -------
    numpy.ndarray
        :math:`-\sum_{\mathrm{blocks}} \sum_{mn} |W_{mn}(k)|^2 \Delta_{mn}(k)`,
        with :math:`W_{mn} = v_m^\dagger (1 - C) v_n`, indexed as k.

    Notes
    -----
    This is the Daleckii-Krein formula for the derivative of
    :math:`\mathrm{Tr}[(1 - C) f(H - \mu - s (1 - C))]`.

    """
    slope = np.zeros(next(iter(occupation_differences.values())).shape[0])
    for bl, V in eigenvectors.items():
        V_dag = V.conj().swapaxes(-1, -2)
        W = np.eye(V.shape[-1]) - V_dag @ (cluster_projector[bl] @ V)
        slope = slope - np.einsum(
            "kmn,kmn->k", np.abs(W) ** 2, occupation_differences[bl]
        )
    return slope


def get_rayleigh_ritz_impurity_charge(
    inner_products: NDArray[np.inexact],
    h_imp_elements: NDArray[np.inexact],
    N_c_elements: NDArray[np.inexact],
    dmu: float,
    tol: float,
) -> float:
    r"""
    Return :math:`N_c` of the lowest state of an impurity Hamiltonian in the span of some states, by the Rayleigh-Ritz method.

    Parameters
    ----------
    inner_products : numpy.ndarray
        :math:`\langle \psi_i | \psi_j \rangle` of the states.
    h_imp_elements : numpy.ndarray
        :math:`\langle \psi_i | H | \psi_j \rangle`, with :math:`H` the
        impurity Hamiltonian.
    N_c_elements : numpy.ndarray
        :math:`\langle \psi_i | N_c | \psi_j \rangle`, with :math:`N_c` the
        number of electrons on the physical orbitals.
    dmu : float
        :math:`-\delta\mu N_c` is added to :math:`H`, with
        :math:`\delta\mu` = ``dmu``.
    tol : float
        Combinations of the states with an eigenvalue of ``inner_products``
        below ``tol`` times the largest are dropped, as nearly linearly
        dependent.

    Returns
    -------
    float

    """
    values, vectors = np.linalg.eigh(inner_products)
    independent = values > tol * values[-1]
    orthonormal = vectors[:, independent] / np.sqrt(values[independent])
    h = orthonormal.conj().T @ (h_imp_elements - dmu * N_c_elements) @ orthonormal
    _, lowest = np.linalg.eigh((h + h.conj().T) / 2)
    coefficients = orthonormal @ lowest[:, 0]
    return float(np.vdot(coefficients, N_c_elements @ coefficients).real)


def get_ke(
    h0_kin_k_R: NDArray[np.inexact],
    eigenvectors: NDArray[np.inexact],
    weighted_occupations: NDArray[np.float64],
    P: NDArray[np.inexact] | None = None,
    projector_qp: NDArray[np.inexact] | None = None,
) -> NDArray[np.inexact]:
    """
    Return average lopsided kinetic energy matrix of the quasiparticle Hamiltonian in RISB.

    Parameters
    ----------
    h0_kin_k_R : numpy.ndarray
        Single-particle dispersion between local clusters with `R` matrix
        multiplied on the right.
    eigenvectors : numpy.ndarray
        Eigenvectors of quasiparticle Hamiltonian.
    weighted_occupations : numpy.ndarray
        k-point weights times the quasiparticle occupations, indexed as k, band.
    P : numpy.ndarray, optional
        Projection matrix onto correlated subspace.
    projector_qp : numpy.ndarray, optional
        Projection matrix onto the quasiparticles of the correlated subspace,
        from :func:`get_ghost_projectors`. Default is `P`.

    Returns
    -------
    ke : numpy.ndarray
        Lopsided quasiparticle kinetic energy from the mean-field.

    Notes
    -----
    Eq. 35 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    eigenvectors_dag = np.swapaxes(eigenvectors.conj(), -1, -2)
    if P is None and projector_qp is None:
        ke: NDArray[np.inexact] = np.einsum(
            "kan,kn,knb->ab", h0_kin_k_R, weighted_occupations, eigenvectors_dag
        )
        return ke
    middle = np.einsum(
        "kan,kn,knb->kab", h0_kin_k_R, weighted_occupations, eigenvectors_dag
    )
    if P is not None:
        middle = P @ middle
    projector_qp = P if projector_qp is None else projector_qp
    if projector_qp is not None:
        middle = middle @ _dagger(projector_qp)
    return np.sum(middle, axis=0)


def get_ke2(
    R_h0_kin_k_R: NDArray[np.inexact],
    eigenvectors: NDArray[np.inexact],
    weighted_occupations: NDArray[np.float64],
    P: NDArray[np.inexact] | None = None,
) -> NDArray[np.inexact]:
    """
    Return average kinetic energy matrix of the quasiparticle Hamiltonian in RISB.

    Parameters
    ----------
    R_h0_kin_k_R : numpy.ndarray
        Kinetic part of quasiparticle Hamiltonain.
    eigenvectors : numpy.ndarray
        Eigenvectors of quasiparticle Hamiltonian.
    weighted_occupations : numpy.ndarray
        k-point weights times the quasiparticle occupations, indexed as k, band.
    P : numpy.ndarray, optional
        Projection matrix onto correlated subspace.

    Returns
    -------
    ke : numpy.ndarray
        Quasiparticle kinetic energy from the mean-field.

    Notes
    -----
    Eq. 35 in `10.1103/PhysRevX.5.011008 <PRX011008_>`__.

    .. _PRX011008: https://doi.org/10.1103/PhysRevX.5.011008

    """
    eigenvectors_dag = np.swapaxes(eigenvectors.conj(), -1, -2)
    if P is None:
        ke: NDArray[np.inexact] = np.einsum(
            "kan,kn,knb->ab", R_h0_kin_k_R, weighted_occupations, eigenvectors_dag
        )
        return ke
    P_dag = np.swapaxes(P.conj(), -2, -1)
    middle = np.einsum(
        "kan,kn,knb->kab", R_h0_kin_k_R, weighted_occupations, eigenvectors_dag
    )
    return np.sum(P @ middle @ P_dag, axis=0)


def block_to_full(A: NDArray[np.inexact]) -> NDArray[np.inexact]:
    """
    Return a full block matrix from each block.

    Parameters
    ----------
    A : numpy.ndarray
        A block matrix indexed as ``A[...,block1,block2,orb1,orb2]``.

    Returns
    -------
    numpy.ndarray
        Matrix `A` of shape ``A[...,block * orb, block * orb]``.

    Notes
    -----
    FIXME this does not have to be a numpy array, it could be a ragged list of lists if each block has a different size.
    So we should not use shape and handle the ragged list differently.

    """
    if len(A.shape) < 4:
        msg = f"A.shape = {A.shape} must have at least ...,block,block,orb,orb structure !"
        raise ValueError(msg)
    na = A.shape[-4]
    nb = A.shape[-3]
    if na != nb:
        msg = f"Should be same number of blocks in i and j dimesnions, but got {na} and {nb} !"
        raise ValueError(msg)
    return np.block([[A[..., i, j, :, :] for j in range(na)] for i in range(na)])


def get_h0_loc_matrix(
    h0_k: NDArray[np.inexact], P: NDArray[np.inexact] | None = None
) -> NDArray[np.inexact]:
    """
    Return a matrix representation of the local terms in a non-interacting dispersion.

    If a projector ``P`` onto a local subspace is given the local terms are only in that subspace.

    Parameters
    ----------
    h0_k : numpy.ndarray
        Single-particle dispersion.
    P : numpy.ndarray, optional
        The projector onto a local cluster within the supercell.

    Returns
    -------
    numpy.ndarray
        The matrix of single-particle hopping/energies on a cluster defined by
        the projector.

    """
    n_k = h0_k.shape[0]
    if P is None:
        return np.sum(h0_k, axis=0) / float(n_k)
    return np.sum(P @ h0_k @ _dagger(P), axis=0) / float(n_k)


def get_h0_kin_k_mat(
    h0_k: NDArray[np.inexact], P: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return a matrix representation of the kinetic terms between clusters/local subspaces of a non-interacting dispersion.

    This function only subtracts off the local terms in a single subspace given by ``P``.

    Parameters
    ----------
    h0_k : numpy.ndarray
        Single-particle dispersion.
    P : numpy.ndarray
        The projector onto a local cluster within the supercell.

    Returns
    -------
    numpy.ndarray
        The single-particle hopping without the contribution from the cluster
        defined by the projector.

    """
    h0_loc_matrix = get_h0_loc_matrix(h0_k, P)
    return h0_k - P.conj().T @ h0_loc_matrix @ P


def get_h0_kin_k(
    h0_k: BlockMatrixLike,
    projectors: Sequence[BlockMatrixLike] | None = None,
    gf_struct_mapping: Sequence[Mapping[str, str]] | None = None,
    *,
    h0_loc_matrix: Sequence[BlockMatrixLike] | None = None,
) -> BlockMatrix:
    """
    Return a non-interacting dispersion without the local terms of the clusters.

    Parameters
    ----------
    h0_k : risb.types.BlockMatrixLike
        Single-particle dispersion in each block.
    projectors : sequence of risb.types.BlockMatrixLike, optional
        The projectors onto each subspace of a local cluster within
        the supercell organized into single-particle symmetry blocks. They
        can depend on k.
    gf_struct_mapping : sequence of mapping, optional
        The mapping from the symmetry blocks in the subspace to the
        symmetry blocks of h0_k. Default assumes the keys in `projectors`
        are the same as the keys in `h0_k`.
    h0_loc_matrix : sequence of risb.types.BlockMatrixLike, optional
        Local Hamiltonians to subtract from the dispersion. If omitted,
        calculate them by averaging over equally weighted k-points.

    Returns
    -------
    risb.types.BlockMatrix
        The single-particle dispersion without the local terms of the
        clusters defined by the projectors, so with the local terms of the
        orbitals that are in no cluster.

    """
    h0_kin_k = dict(h0_k)

    if projectors is not None:
        n_clusters = len(projectors)
        if gf_struct_mapping is None:
            gf_struct_mapping = [{bl: bl for bl in h0_k} for i in range(n_clusters)]
        for i, P in enumerate(projectors):
            for bl in P:
                bl_full = gf_struct_mapping[i][bl]
                local = (
                    get_h0_loc_matrix(h0_k[bl_full], P[bl])
                    if h0_loc_matrix is None
                    else h0_loc_matrix[i][bl]
                )
                h0_kin_k[bl_full] = h0_kin_k[bl_full] - _dagger(P[bl]) @ local @ P[bl]
                # h0_kin_k[bl_full] = get_h0_kin_k_mat(h0_kin_k[bl_full], P[bl])
    else:
        for bl, mat in h0_k.items():
            local = (
                get_h0_loc_matrix(mat)
                if h0_loc_matrix is None
                else h0_loc_matrix[0][bl]
            )
            h0_kin_k[bl] = h0_kin_k[bl] - local

    return h0_kin_k


def _sqrt_term_gradient(
    rho: NDArray[np.inexact], R: NDArray[np.inexact], D: NDArray[np.inexact]
) -> NDArray[np.inexact]:
    """
    Return the gradient of ``Tr[D R^T f(rho)] + c.c.`` with respect to ``rho``, with f(x) = sqrt(x (1 - x)).

    Element ``[a, b]`` is the derivative with respect to ``rho[a, b]``. The
    matrix derivative of f is evaluated with the Daleckii-Krein formula.
    """
    eigenvalues, V = np.linalg.eigh(rho)
    K = eigenvalues * (1 - eigenvalues)
    f = np.sqrt(np.clip(K, 0, None))
    # Between two completely full or empty orbitals the divided difference
    # diverges, but the entries of D R^T it multiplies vanish there
    edge = K < EDGE_TOL
    both_edge = edge[:, None] & edge[None, :]
    divided_differences = np.where(
        both_edge,
        0,
        (1 - eigenvalues[:, None] - eigenvalues[None, :])
        / np.where(both_edge, 1, f[:, None] + f[None, :]),
    )
    V_dag = V.conj().T
    W = V @ (divided_differences * (V_dag @ D @ R.T @ V)) @ V_dag
    gradient: NDArray[np.inexact] = W.T + W.conj()
    return gradient


def _occupations(
    rho: NDArray[np.inexact], hole_rho: NDArray[np.inexact]
) -> tuple[NDArray[np.inexact], NDArray[np.float64], NDArray[np.float64]]:
    # The eigenvectors of rho, and the weight of each in rho and in hole_rho,
    # which keep their digits where an eigenvalue of rho is close to 0 or 1
    _, V = np.linalg.eigh(rho)
    n = np.clip(np.real(np.einsum("an,ab,bn->n", V.conj(), rho, V)), 0, 1)
    s = np.clip(np.real(np.einsum("an,ab,bn->n", V.conj(), hole_rho, V)), 0, 1)
    return V, n, s


def _inverse_sqrt(
    n: NDArray[np.float64], s: NDArray[np.float64]
) -> NDArray[np.float64]:
    # 1 / sqrt(n s), zero for a completely full or empty orbital, n s below
    # EDGE_TOL, as in _sqrt_k
    edge = n * s < EDGE_TOL
    return np.where(edge, 0.0, 1 / np.sqrt(np.where(edge, 1, n * s)))


def _levels_from_energies(
    rho: NDArray[np.inexact],
    hole_rho: NDArray[np.inexact],
    particle_energy: NDArray[np.inexact],
    hole_energy: NDArray[np.inexact],
    levels: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    # The closed form of get_lambda_c_2, in the basis of rho, with the
    # particle and hole energy matrices adding up to levels
    V, n, s = _occupations(rho, hole_rho)
    V_dag = V.conj().T
    particle = V_dag @ particle_energy @ V
    hole = V_dag @ hole_energy @ V
    L = V_dag @ levels @ V
    numerator = np.where(
        n[:, None] + n[None, :] < 1,
        (n[:, None] + n[None, :] - 1) * particle - np.outer(n, n) * L,
        (s[:, None] + s[None, :] - 1) * hole - np.outer(s, s) * L,
    )
    ff = np.outer(np.sqrt(n * s), np.sqrt(n * s))
    # Where ff is exactly zero, the gradient term is left out
    result = np.where(ff > 0, numerator / np.where(ff > 0, ff, 1), -L)
    out: NDArray[np.inexact] = V @ result @ V_dag
    return out


def _sqrt_term_gradient_2(
    V: NDArray[np.inexact],
    n: NDArray[np.float64],
    s: NDArray[np.float64],
    X: NDArray[np.inexact],
) -> NDArray[np.inexact]:
    # As _sqrt_term_gradient, the gradient of Tr[X f(rho)] + c.c. with f(x) =
    # sqrt(x (1 - x)), in the eigenbasis V of rho with occupations n and
    # 1 - n = s taken separately; left out between two orbitals with n s
    # exactly zero
    f = np.sqrt(n * s)
    pair = f[:, None] + f[None, :]
    divided_differences = np.where(
        pair > 0, (s[:, None] + s[None, :] - 1) / np.where(pair > 0, pair, 1), 0.0
    )
    V_dag = V.conj().T
    W = V @ (divided_differences * (V_dag @ X @ V)) @ V_dag
    gradient: NDArray[np.inexact] = W.T + W.conj()
    return gradient


def _sqrt_k(rho: NDArray[np.inexact], inverse: bool = False) -> NDArray[np.inexact]:
    """
    Return the square root of ``rho (1 - rho)``, or its pseudo-inverse.

    The pseudo-inverse is zero for completely full or empty orbitals.
    """
    eigenvalues, V = np.linalg.eigh(rho)
    K = eigenvalues * (1 - eigenvalues)
    f = np.sqrt(np.clip(K, 0, None))
    if inverse:
        f = np.where(K < EDGE_TOL, 0, 1 / np.where(K < EDGE_TOL, 1, f))
    sqrt_k: NDArray[np.inexact] = (V * f) @ V.conj().T
    return sqrt_k


def _self_energy_poles(
    R: NDArray[np.inexact], Lambda: NDArray[np.inexact]
) -> tuple[NDArray[np.inexact], NDArray[np.float64], NDArray[np.inexact]]:
    # Returns S = R^dag R, the poles of the self-energy, and the matrix with
    # the residue vectors R^dag Lambda v_j as columns. The poles are the
    # eigenvalues of Lambda on the ghosts, the quasiparticles that R does not
    # reach, with eigenvectors v_j. The ghosts are the left singular vectors
    # of R beyond its rank, with the rank tolerance of scipy.linalg.null_space
    U, singular_values, _ = np.linalg.svd(R)
    tol = np.max(singular_values, initial=0) * max(R.shape) * np.finfo(float).eps
    ghosts = U[:, np.sum(singular_values > tol) :]
    poles, eigenvectors = np.linalg.eigh(_dagger(ghosts) @ Lambda @ ghosts)
    return _dagger(R) @ R, poles, _dagger(R) @ Lambda @ ghosts @ eigenvectors


def _resolvent(
    omega: NDArray[np.inexact],
    mu: float,
    eigenvalues: NDArray[np.floating],
    left: NDArray[np.inexact],
    right: NDArray[np.inexact],
) -> NDArray[np.complex128]:
    # sum_n left[k, a, n] right[k, b, n]^* / (w + mu - eigenvalues[k, n]), indexed
    # as k, frequency, a, b
    z = np.asarray(omega) + mu
    inverse = 1 / (z[None, :, None] - eigenvalues[:, None, :])
    resolvent: NDArray[np.complex128] = np.einsum(
        "kan,kwn,kbn->kwab", left, inverse, right.conj()
    )
    return resolvent


def _dagger(A: NDArray[np.inexact]) -> NDArray[np.inexact]:
    """Return the conjugate transpose of the last two axes, e.g., at each k-point."""
    return np.swapaxes(A.conj(), -1, -2)


def _fermi_entropy(x: NDArray[np.floating]) -> float:
    # Entropy of fermion modes at energies x in units of the temperature
    return float(np.sum(np.logaddexp(0, -x) + x * expit(-x)))


def _average_over_k(
    values_k: NDArray[np.inexact], weights: NDArray[np.float64] | None, comm: Comm
) -> NDArray[np.inexact]:
    # Weighted average over the k-points of every rank, with values_k and
    # weights at the k-points of this rank
    if weights is None:
        return np.asarray(
            comm.allreduce(values_k.sum(axis=0)) / comm.allreduce(values_k.shape[0])
        )
    weights = np.asarray(weights, dtype=float)
    weighted = values_k * weights.reshape((-1,) + (1,) * (values_k.ndim - 1))
    return np.asarray(
        comm.allreduce(weighted.sum(axis=0)) / comm.allreduce(weights.sum())
    )


def _entries(*arrays: NDArray[np.inexact]) -> NDArray[np.float64]:
    # The real and imaginary parts of every entry, as residuals to fit
    return np.concatenate(
        [np.concatenate([A.real.ravel(), A.imag.ravel()]) for A in arrays]
    )


def _fermi_density(
    h: NDArray[np.inexact], beta: float
) -> tuple[NDArray[np.inexact], NDArray[np.floating], NDArray[np.inexact]]:
    """Return the density matrix and the eigensystem used to calculate it."""
    eigenvalues, eigenvectors = np.linalg.eigh(h)
    rho: NDArray[np.inexact] = (
        (eigenvectors * expit(-beta * eigenvalues)) @ _dagger(eigenvectors)
    ).T
    return rho, eigenvalues, eigenvectors


def _extract_embedding_densities(
    rho: NDArray[np.inexact],
) -> tuple[NDArray[np.inexact], NDArray[np.inexact], NDArray[np.inexact]]:
    """Return the quasiparticle density, its bath correlations and the bath-hole density."""
    M = rho.shape[0] // 2
    return rho[:M, :M], rho[:M, M:], np.eye(M) - rho[M:, M:]


def _select_matching_derivatives(
    residual: _MatchingFunction,
    analytic: Callable[[], _MatchingEvaluation] | None,
    method: DensityMatchingJacobian,
) -> tuple[_MatchingFunction, _SolverJacobian, _MatchingFunction]:
    """Choose how to evaluate the matching residual and its Jacobian."""
    if method not in ("2-point", "analytic"):
        msg = f"Unknown density-matching Jacobian: {method}"
        raise ValueError(msg)
    if method == "2-point":

        def numerical(y: NDArray[np.float64]) -> NDArray[np.float64]:
            value = residual(y)
            steps = (
                np.sqrt(np.finfo(y.dtype).eps)
                * np.where(y >= 0, 1, -1)
                * np.maximum(1, np.abs(y))
            )
            columns = []
            for i, step in enumerate(steps):
                shifted = y.copy()
                shifted[i] += step
                columns.append((residual(shifted) - value) / (shifted[i] - y[i]))
            return np.stack(columns, axis=1)

        return residual, "2-point", numerical
    if analytic is None:
        msg = "Analytic derivatives are not available for this matching problem."
        raise ValueError(msg)

    evaluate = analytic()

    @lru_cache(maxsize=1)
    def cached(
        parameters: tuple[float, ...],
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        return evaluate(np.asarray(parameters))

    def value(y: NDArray[np.float64]) -> NDArray[np.float64]:
        return cached(tuple(y))[0]

    def derivative(y: NDArray[np.float64]) -> NDArray[np.float64]:
        return cached(tuple(y))[1]

    return value, derivative, derivative


def _fit(
    residual: Callable[[NDArray[np.float64]], NDArray[np.float64]],
    y0: list[float],
    anchor: list[float] | None,
    alpha: float,
    diagnostics: Callable[..., None] | None = None,
    *,
    analytic: Callable[[], _MatchingEvaluation] | None = None,
    jacobian: DensityMatchingJacobian = "2-point",
    regularization: DensityMatchingRegularization = "uniform",
    regularization_scale: float = 1e-3,
) -> NDArray[np.float64]:
    if regularization not in ("uniform", "response-weighted"):
        msg = f"Unknown density-matching regularization: {regularization}"
        raise ValueError(msg)
    if regularization == "response-weighted" and regularization_scale <= 0:
        msg = "regularization_scale must be positive."
        raise ValueError(msg)

    matching_residual, jac, derivative = _select_matching_derivatives(
        residual, analytic, jacobian
    )

    fun = matching_residual
    if anchor is not None:
        y_anchor = np.array(anchor)
        penalty = np.sqrt(alpha) * np.eye(len(y0))
        if regularization == "response-weighted":
            _, singular, vh = np.linalg.svd(
                derivative(np.asarray(y0)), full_matrices=False
            )
            weights = regularization_scale / np.sqrt(
                singular**2 + regularization_scale**2
            )
            penalty = np.sqrt(alpha) * (vh.T * weights) @ vh

        def fun(y: NDArray[np.float64]) -> NDArray[np.float64]:
            distance = y - y_anchor
            pull = (
                np.sqrt(alpha) * distance
                if regularization == "uniform"
                else penalty @ distance
            )
            return np.concatenate([matching_residual(y), pull])

        if callable(jac):
            unregularized_jacobian = jac

            def jac(y: NDArray[np.float64]) -> NDArray[np.float64]:
                return np.vstack([unregularized_jacobian(y), penalty])

    result = least_squares(fun, y0, jac=jac, xtol=1e-15, ftol=1e-15, gtol=1e-15)
    if diagnostics is not None:
        physical = residual(result.x)
        diagnostics(
            "fit.result",
            success=bool(result.success),
            status=int(result.status),
            evaluations=int(result.nfev),
            optimality=float(result.optimality),
            max_residual=float(np.max(np.abs(physical))),
            residual_norm=float(np.linalg.norm(physical)),
            total_cost=float(result.cost),
            anchored=anchor is not None,
            jacobian=jacobian,
            regularization=regularization,
            alpha=alpha,
            regularization_scale=regularization_scale,
        )
    y: NDArray[np.float64] = result.x
    return y
