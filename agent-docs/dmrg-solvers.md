# DMRG impurity solvers

Explore DMRG impurity solvers for d (5 orbitals) and f (7 orbitals) shells with
ghosts, past fockit ED. One step at a time; stop after each step for the user to
review. Plan: `~/.claude/plans/this-repo-currently-have-piped-star.md`.

Decided (user): block2, ITensor (juliacall), TeNPy prototypes; MPToolkit later;
yaqs and quimb dropped. Collinear first, SOC later. One solver per code
(`Block2ImpuritySolver`, `ITensorImpuritySolver`, `TeNPyImpuritySolver`), each an
optional dependency. Bond-dimension extrapolation inside each impurity solve
(against the variance), only when the truncation error at M_max is above a
tolerance; extrapolation of converged RISB results as a comparison.

## Steps

1. [x] Embedding Hamiltonian as integrals (see Step 1 notes).
2. [x] block2 prototype + validation vs fockit ED (see Step 2 notes).
3. [x] ITensor prototype + validation (see Step 3 notes).
4. [x] TeNPy prototype + validation (see Step 4 notes).
5. [x] d- and f-shell benchmark, B = 1 and 3 (see Step 5 notes).
6. [x] LatticeSolver test with the best candidate (no inner extrapolation; see Decisions after step 6).
7. [x] Implement the kept solvers, optional deps, tests.

## Step 1 notes

- Scratch code (not in the package): `integrals.py`, `check_integrals.py` in the
  session scratchpad `dmrg/` folder.
- `to_integrals(op, index)` -> `const, h1, V` with
  `op = const + sum h1[p,q] c_p^dag c_q + sum V[p,q,r,s] c_p^dag c_q^dag c_r c_s`,
  V antisymmetrized, spin-orbital modes in `FockitImpuritySolver` order
  (physical blocks, then `bath_` blocks). Round trip exact (<= 2.2e-16) for
  Kanamori n_orb = 2, 5, 7 with B = 1, 3 and random Lambda_c, D, h0_loc.
- The converter only reads fockit OpSum monomials (algebra, no basis). The test
  models build `h_imp` with fockit operators, same terms as `set_h_imp`.
- For step 7: the h_imp terms (h0_loc, bath, hybridization) are built inside
  `_FockitBase`; the DMRG solvers need the same terms, so make that a public
  function rather than duplicate it.

## Step 2 notes

- Scratch: `block2_solver.py`, `check_block2.py`, `probe_thrds.py`,
  `probe_extrapolation.py`. block2 0.5.4 (cp314 arm64 wheel) via
  `uv run --with block2==0.5.4`, pyproject untouched.
- SZ mode, spatial sites = physical orbitals then bath orbitals, N = n_sites,
  2Sz = 0. MPO from `expr_builder` with the `to_integrals` terms (c/d up, C/D
  down); constant added after. 1-RDM from `get_1pdm` (up, dn).
- vs fockit ED (Kanamori U = 4, J = 0.8, random Lambda_c, D, h0_loc): energy
  to <= 5e-14 for n_orb = 2 B = 1, 3; n_orb = 3 B = 1; d (n_orb = 5) B = 1
  (M = 1000, 1.5 s; ED 4.9 s).
- 1-RDM error scales as sqrt(Davidson thrd) (thrd 1e-10, 1e-12, 1e-14, 1e-16
  -> 6e-8, 1.6e-8, 2.2e-9, 2.3e-10), not with truncation. Need thrd ~1e-16.
- Truncation, d B = 1 (exact needs ~1000):

  | M | dE | discarded weight | variance | max 1-RDM error |
  |---|---|---|---|---|
  | 60 | 1.1e-1 | 3.5e-3 | 1.7 | 2.6e-2 |
  | 120 | 1.1e-2 | 2.8e-4 | 2.5e-1 | 4.2e-3 |
  | 240 | 3.8e-5 | 1.5e-6 | 1.2e-3 | 9.1e-5 |
  | 400 | 2.1e-7 | 7.5e-9 | 7.3e-6 | 3.3e-6 |

- Variance from |H psi> fitted at 4M or 8M: same to 2 digits.
- Reverse schedule (M_max x 1, 0.9, 0.8, 0.7, 2 sweeps each), linear fit:
  energy extrapolation helps (M_max 240: 3.8e-5 -> 9e-7 in discarded weight,
  -3.6e-5 in variance; 400: 2.1e-7 -> 7e-8). 1-RDM extrapolation does not
  (240: 9.1e-5 -> 1.2e-4 / 1.4e-4; 400: 3.3e-6 -> 6e-6 / 5e-6); the 1-RDM
  error is not smooth in M (400, 360, 320: 3.3e-6, 4.1e-6, 2.4e-5). With a
  wide schedule (down to 0.4 M_max) both get worse.

## Step 3 notes

- Scratch: `itensor_solver.py`, `check_itensor.py`, `probe_itensor.py`,
  `probe_itensor_threads.py`; shared `SPINS`, `Result`, `sites` moved to
  `integrals.py`. Julia 1.13.2, ITensors 0.9.32, ITensorMPS 0.4.2 via
  juliacall/juliapkg into the scratchpad (`julia_env/`, `juliapkg.json` next to
  the scripts, `PYTHON_JULIAPKG_PROJECT`). First resolve + precompile 9 min,
  load 2 s, first DMRG call (JIT) ~20 s per process.
- "Electron" sites with N, Sz conserved, OpSum from the `to_integrals` terms,
  random MPS in the Sz = 0 half-filled sector, `correlation_matrix` for the
  1-RDMs, exact variance `inner(H, psi, H, psi) - E^2`.
- vs fockit ED (same models as step 2): energy <= 3e-14, 1-RDMs 1e-12 to 1e-16
  at `eigsolve_tol` 1e-12 or 1e-14 (block2 needs thrd 1e-16 for 2e-10).
  Exception n_orb = 3 B = 1: 16 sweeps leave drho 6e-6 to 2e-5 (3 seeds), 40
  sweeps 1e-13. Fixed sweep counts are not enough; a solver needs a
  convergence test.
- Time, d B = 1, M = 1000, 16 sweeps: 17.9 s (1 Julia thread, BLAS 4); 26.5 s
  with threaded block-sparse (4 threads, Strided off). block2: 1.5 s, but its
  `dmrg` stops early on energy tol, so not the same sweeps; fair timing in
  step 5. Threads need `PYTHON_JULIACALL_HANDLE_SIGNALS=yes` (silent crash
  without).
- Truncation, d B = 1, exact variance: same picture as block2.

  | M | dE | variance | max 1-RDM error |
  |---|---|---|---|
  | 240 | 3.3e-5 | 9.4e-4 | 1.3e-4 |
  | 400 | 1.9e-7 | 5.3e-6 | 4.6e-6 |

  Reverse schedule (1, 0.9, 0.8, 0.7) M_max, linear in variance: energy
  240: 3.3e-5 -> -3.7e-5, 400: 1.9e-7 -> -7e-8; 1-RDM 240: 1.3e-4 -> 1.5e-4,
  400: 4.6e-6 -> 2.3e-6. 1-RDM error again not monotonic in M (400, 360:
  4.6e-6, 3.6e-6).

## Step 4 notes

- Scratch: `tenpy_solver.py`, `check_tenpy.py`. physics-tenpy 1.1.1 (cp314
  arm64 wheel) via `uv run --with physics-tenpy`.
- `SpinHalfFermionSite(cons_N, cons_Sz)` on a finite `Chain`, terms through
  `add_local_term` (handles Jordan-Wigner; `add_multi_coupling_term` does
  not), `TwoSiteDMRGEngine` with mixer, `chi_list`, and its own convergence
  test (`max_E_err`, `max_S_err`). 1-RDMs from `correlation_function`
  (Jordan-Wigner automatic). Exact variance from `H_MPO.variance`.
- vs fockit ED (same models): energy <= 4e-14, 1-RDMs 1e-11 to 1e-15 for every
  case, including n_orb = 3 B = 1 (where ITensor's fixed 16 sweeps fell short),
  at E_tol 1e-12 and 1e-14. Correct on the first run.
- Time, d B = 1, M = 1000: 37 s (E_tol 1e-12), 46 s (1e-14). Reverse schedule
  with exact variances: 92 s (M_max 240), 83 s (400).
- Truncation and extrapolation: same numbers as block2 to 2 digits (M = 240:
  dE 3.8e-5, drho 9.1e-5; 400: 2.1e-7, 3.8e-6). Extrapolated in variance: 1-RDM
  240: 9.1e-5 -> 1.3e-4, 400: 3.8e-6 -> 5.6e-6; energy 2.1e-7 -> -7.7e-8.

## Step 5 notes

- Scratch: `bench.py` (grid, one process per point, 30 min cap), `bench_one.py`,
  `analyze.py`, `check_gaps.py`; results in the scratchpad `bench/`.
  Rule per point: warm-up (M/4, M/2, then M; noise off after 6 sweeps), then
  sweeps at M until |dE| < 1e-12, max 40. 4 BLAS threads.
- Models (U = 4, J = 0.8): structured = per-orbital ghosts (particle-hole
  symmetric lambda, d = 0.5 / 1), crystal field; dense = random all-to-all
  Lambda_c, D, h0_loc. Reference: ED (d B = 1), else lowest block2 energy.
- Early timeout runs left the python under `uv` running (fixed: process group);
  block2 timings of dense d B = 3 fiedler 500 onward are inflated by that.
- block2, structured, interleaved ordering (physical orbital then its ghosts)
  is best everywhere:

  | size | converged at | discarded weight | time | max RSS |
  |---|---|---|---|---|
  | d B = 1 | 250 (ED: dE 3e-14, drho 3e-9) | 7e-20 | 0.3 s | 0.2 GB |
  | d B = 3 | 500 | 4e-11 | 4.5 s | 1.2 GB |
  | f B = 1 | 250 | 7e-14 | 3 s | 0.4 GB |
  | f B = 3 | 500 | 1e-10 | 49 s | 1.4 GB |

  Fiedler second (f B = 1 fine, d B = 3 needs 1000). Block ordering (all
  physical, then all ghosts) hits 40 sweeps from d B = 3 / f B = 1 on, dE
  1e-2 to 1 at M = 1000.
- Excited-state trap: 6 B = 3 runs (interleaved d 250, 2000, f 250, 1000;
  fiedler d 250, 2000) converged to E_0 + 1.2 (the first gap), with small
  discarded weight. Variance and discarded weight cannot catch it (eigenstate).
  For RISB: warm start from the previous iteration's MPS, or several starts and
  keep the lowest energy.
- Dense: only d B = 1 converges (M = 1000). d B = 3 and f B = 1 hit 40 sweeps at
  every M <= 1000 (f B = 1 fiedler converges at 2000, 9 sweeps, 516 s), with
  discarded weight 1e-3 to 1e-2. Random all-to-all Lambda_c, D is a worst
  case; symmetry usually makes them block diagonal per orbital. Dense f B = 3
  not run; ITensor and TeNPy on structured only.
- ITensor, TeNPy, structured, interleaved, M <= 1000 (time / sweeps, dE, max
  1-RDM error; block2 for comparison):

  | size, M | block2 | ITensor | TeNPy |
  |---|---|---|---|
  | d B = 1, 250 | 0.3 s / 8, 3e-9 | 17 s / 8, 3e-9 | 2.6 s / 9, 2e-11 |
  | d B = 3, 500 | 4.5 s / 9, 6e-9 | 64 s / 12, 3e-7 | 120 s / 18, 5e-9 |
  | f B = 1, 250 | 3 s / 9, 1e-9 | 24 s / 9, 2e-8 | 12 s / 12, 2e-9 |
  | f B = 3, 500 | 49 s / 11, ref | 209 s / 20, 2e-7 | 237 s / 14, 2e-9 |
  | f B = 3, 1000 | 546 s / 13, trapped | 1494 s / 40, trapped | 470 s / 17, 1.5e-8 |

  ITensor times include ~15 s JIT per process; its RSS starts at ~2 GB.
  TeNPy f B = 3 M = 1000 is 6e-9 below the block2 M = 500 reference.
- Trap by code: block2 and ITensor (random initial MPS) land on E_0 + 1.2 in
  4 and 3 B = 3 runs; TeNPy (alternating up/down product state + mixer) in
  none.
- ITensor 1-RDMs are 1e-7 to 1e-8 at the same energy rule (others 1e-9).

## Trap check (before step 6)

- Scratch: `check_trap.py`, `check_su2.py`. Structured d B = 3, interleaved,
  block2, M = 250, 4 seeds (block2's `rand_seed` does not make runs
  reproducible; seed 0 gave different states in two runs).
- Ground state: S = 0, N_a = 4 in every orbital block (orbital + its ghosts),
  all P_a = (-1)^N_a = +1. Stuck states: an electron moved between two blocks
  (N_a = 5, 3; P_a = -1 on both), S = 0 or 1 nearly degenerate (+1.219,
  +1.213 for blocks 0, 4; +1.23 for 1, 3 or 2, 3); two pairs moved, S = 2,
  +2.45. P_a is conserved because Lambda_c, D are orbital diagonal and
  Kanamori pair hopping moves 2 electrons.
- Hits on the ground state out of 4 starts: SZ default noise 1, SZ
  Wavefunction (random) noise 2, SZ `occs` hints 2, SU2 S = 0 0, SU2 S = 0 +
  parities 4 (9 sweeps, 1 s each; SZ needs M = 500, 4.5 s).
- Spin alone does not help: the low excitations are inter-block charge
  transfers with S = 0 and 1 almost degenerate. Unrestricted-parity SU2 S = 1
  also landed at +1.226, not the S = 1 minimum +1.213 (parity sector 0b10001).
- Parities in block2: `initialize_system(orb_sym=..., pg_irrep=...)` with site
  irrep 2^a for block a (XOR combination); works with 5 bits in SU2 mode, f
  (7 bits) untested. Hamiltonian through `get_qc_mpo(h1e, g2e)` with
  (ij|kl) = 4 V[i up, k dn, l dn, j up] (spin-free; checked equal to the
  expr_builder MPO).
- Which symmetries exist depends on the RISB problem (block structure of
  Lambda_c, D); per-orbital parity is the orbital-diagonal case.

## Step 6 notes (in progress)

- Symmetries (user): implied by the gf_struct blocks (N, Sz for up/dn blocks)
  are enforced and their sectors scanned (lowest kept, as ED). Value-based ones
  (SU2 from equal up and dn; per-orbital parities from orbital-diagonal
  Lambda_c, D) are opt-in only: enforcing them prevents spontaneous symmetry
  breaking.
- Literature: the trap is known for DMRG impurity solvers with a bath per
  orbital. F. A. Wolf, A. Go, I. P. McCulloch, A. J. Millis, U. Schollwoeck,
  Phys. Rev. X 5, 041032 (2015), Appendix A1 (arXiv:1507.08650): noise built
  from H cannot mix sectors H does not connect (e.g. three-band Kanamori);
  their fix, sweeps with extra symmetry-mixing hoppings of 10 %, then 1 %, then
  the exact H. Must be cited wherever it is used.
- Scratch `b2_mix.py` (copied to `b2_risb.py`): Wolf et al. warm-up, 6 sweeps
  at 10 %, 6 at 1 % of the largest one-body coupling, random hoppings between
  every pair of physical orbitals and between chain neighbours; spin dependent
  in SZ mode (breaks S^2), spin independent in SU2 mode, only within a group
  with parities enforced. Chain neighbours alone were not enough (d B = 3:
  charge transfer between distant orbitals stayed stuck, 2/4 to 3/4).
- Validation vs ED (Kanamori U = 3, J = 0.6, n_orb = 2, 3, B = 1, 3, risb
  ghost layout), all settings with mixing: right sector, dE <= 7e-9, drho
  <= 4e-8. Without mixing, n_orb = 3 B = 3 picks Sz = +1 (+1.0).
- d B = 3 (risb layout), ground state out of 4 seeds, M = 250:

  | setting | M_scan 60 | M_scan 100 |
  |---|---|---|
  | SZ, no mixing | 1 | |
  | SZ, mixing | 2 | 4 |
  | SU2, mixing | 2 | 4 |
  | SU2 + parities, mixing | 4 | |

  At M_scan = 60 the warm-up runs at M = 15, 30, too small (Sz = 0 alone: 2/4
  at M = 60, 4/4 at M = 100). Scan needs M_scan >= 100.
- SU2 mode averages up and dn one-body terms (LatticeSolver's differ beyond
  1e-8 at n_orb = 3 B = 3), warns above 1e-6.
- Case a (Kanamori J = 0.2U, Bethe, U = 1.5, block2 SU2 + parities, M = 200,
  RISB tol 1e-6), Z block2 / ED: 2 orb B = 1 0.7607156 / 0.7607156; B = 3
  0.96039622 / 0.96039622; 3 orb B = 1 0.6756161 / 0.6756163. 3 orb B = 3: no
  convergence with either solver (DIIS, 200 cycles, error 3e-4 block2, 1.4e-4
  ED in 99 min); block2 map deterministic there (repeat solves 2e-13, sector gap
  0.29), so a RISB-side problem.
- Case b (3 orb B = 1, U 1 -> 4 -> 1, warm started): same branches with ED and
  block2: metal up to U = 1.5, Z ~ 5e-5 at U = 2, Mott above; on the way down
  both stay at R = 0 (the atomic-limit fixed point of the iteration). In the
  Mott phase the bath decouples and many sectors are exactly degenerate: the
  rescan now keeps the current sector unless another is lower by > 1e-8.
- Case d (2 orb B = 3, SZ default, ED Z = 0.9603962208): no RISB run converged
  to 1e-6 at M = 20 to 50; the error stalls at the truncation level (fixed M:
  dZ 1.5e-3, 1.8e-3, 2.9e-4, 1.0e-4; stalled error 2e-4, 7e-4, 3e-4, 4e-5).
  Repeat solves agree to 1e-10, so not noise: the truncated map is not smooth.
  Inner extrapolation is worse (dZ 6.8e-3, 3.3e-3, 3.6e-4, 4.4e-5; stalled
  error 2 to 70 times larger). Outer (Z linear in the variance of unconverged
  fixed-M runs): 1.1e-4 (40, 50), 6.6e-5 (30 to 50). So the gate should raise
  M until the truncation is below the RISB tolerance, not extrapolate.
- Case c (d B = 3) with opt-in parities: Lambda_c, D acquire inter-orbital
  elements up to 8e-3 (degenerate orbitals: ghost rotations between orbitals
  are a gauge freedom), which the groups dropped. Opt-in parities need a
  matching LatticeSolver symmetrizer. Rerun with SU2 only, no extrapolation,
  M = 400.
  Result: not converged in 100 cycles (34 min, ~20 s per solve); error
  falls to ~4e-3 by cycle 33, then stalls at 3e-3 to 6e-3. Z = 0.9713, sector
  S = 0 every scan (gap 0.42 to S = 1), dw 6e-8. R off-diagonals ~1e-4 to 1e-3
  (no orbital symmetrizer). Same picture as case d (truncation floor) plus
  possibly the B = 3 RISB-side problem of 3 orb B = 3 ED; not separated.

## Decisions after step 6
- M as large as the machine allows; if that is not enough, extrapolate in an
  outer loop (several converged fixed-M RISB solves). No inner extrapolation.
- Symmetries are user supplied (opt-in), never detected automatically.
- block2 only; ITensor and TeNPy dropped.
- Later: 3 orb B = 3 RISB non-convergence (both solvers). Case c not rerun.

## Step 7 design (agreed)
- `Block2ImpuritySolver(h_int, gf_struct, bond_dim, symmetries={}, spin_blocks, mix=True, *, bath_size)`.
- N always half filling, never user-set.
- `symmetries: Mapping[str, float | None]`, keys "sz", "s" (SU2 mode), later
  "parities"; value targets that sector, None solves every sector of it and
  keeps the lowest (ties within 1e-8 keep the previous sector). "s" with "sz"
  is an error. `{}` conserves N only (block2 SGF).
- No walk-outwards heuristic: E_min(S) need not be monotone. Spin-rotation
  symmetric H: Sz = 0 (or 1/2) already holds the ground state.
- No n_threads (OMP_NUM_THREADS), no scratch arg (tempdir, follows TMPDIR),
  no scan bond dim, no rescan().
- All MPOs via get_qc_mpo (MPI later). helpers_fockit.get_integrals public.
- CI installs the block2 extra.
- N-only check (d B = 3, M = 500, mixing, 4 seeds): all reach the S = 0 energy
  (dE 3.7e-9 N only, 3.6e-9 Sz = 0, truncation level); time 18 s N only, 8 s
  Sz = 0, 6 s S = 0.
- Default `symmetries={}` (user). "s" with "sz" allowed: SU2 solve, then
  mps_change_to_sz (needs align_mps_center(ket, ref=0) first, and the
  projected state has norm 1/(2S+1)).
- Done: src/risb/impurity_solvers/block2.py, helpers_fockit.Op_to_tensors,
  lazy import, `block2` extra, mypy override, CI/CD `--extra block2`,
  tests/test_block2.py (8 tests, 5 s), how-to section, about and README.
  Package check vs ED (2 orb B 1 and 3, 3 orb B 1, Zeeman h = 0.3): every
  mode dE <= 4e-13, drho <= 8e-9 (2.2e-7 for the projected S = 1 state).
- Later: MPI (block2-mpi, mpi=True; single-rank speed unknown, Linux-only
  wheels), parities, finite T, SOC, outer extrapolation helper.

## Finite T prototype (block2, vs FockitThermalImpuritySolver)
Scripts: scratchpad/thermal/route_a.py, route_b.py. Ghost Kanamori impurity of
tests/test_block2.py (2 orbitals, U = 3, J = 0.6, mu = 1.5), grand canonical.
- Route B, purification: get_ancilla_mps (beta = 0, grand canonical), MPO with
  ancilla=True, td_dmrg rk4 to beta/2 with normalize_mps=True; ln Z = L ln 4 +
  sum ln(normsqs); 1-RDM from the MPS read as 2L sites (physical even) / norm
  (needs bket.save_data() and info.save_data under its tag).
  - B = 1: drho <= 2e-7, dOmega <= 1e-6, dS <= 5e-6 at beta 1, 10, 100;
    RK4 error ~ dt^4 (dt 0.05 -> 0.025: 15x); beta = 100 17 s (1000 steps).
  - B = 3: beta 1 M 200: drho 1.3e-4, dOmega 7.7e-4, dS 1.5e-3, 3.9 s;
    beta 10 M 200/500: drho 1.5e-5/1.2e-6, dS 9e-3/3e-3, 22/61 s;
    beta 100 M 200/500: drho 8e-8/2e-10, dS 1e-2/3e-3, 97/487 s.
    ln Z from the integral of <H> over beta gives the same error: the
    truncated purified state, not the norm bookkeeping.
- Route A, lowest states per (N, Sz) sector, excited states with proj_mpss
  (weight 20), until Boltzmann weight < 1e-14; fockit formulas.
  - B = 1: beta 10, 100: drho 4e-9, dOmega 1e-15, dS 1e-13; 2-6 s.
  - B = 3: beta 100: drho 2e-8, dS 0, 4.1 s (47 sectors, 1 state each);
    beta 10: drho 1.6e-7, dOmega 2e-8, dS 3e-6, 222 states, 110 s.
- FockitThermalImpuritySolver itself at B = 3, beta = 1: 2424 s.
- Route B stepping: block2's td_dmrg; "rk4" is time-step targeting with RK4,
  "tdvp" is worse here (B = 3, beta 1: dS 4e-2; slower). Graded RK4 steps
  (dt/4 to beta 1, dt/2 to beta 3, then dt) cut the error 60x at beta 1
  (dS 1.2e-5, M 500) and 20x at beta 10 (dS 1.5e-4); the rest at beta 10 is
  the bond dimension (M 1000: dS 3.5e-5, 390 s; dt/2 no change).
- Entropy: S = beta (<H> - Omega) with ln Z from the norm accumulated since
  beta = 0, so every error in the evolution enters S; the SVD at a bond gives
  entanglement entropy of a chain cut, not the physical-ancilla entropy.
- Route A Sz pruning (|Sz| outward, stop at negligible weight; exact for
  spin-rotation invariant H): 47 -> 23 sectors at B = 3, same result.
- User: both routes, user picks (method). d-shell benchmark running
  (scratchpad/thermal/dshell.sh, dshell.log, 1 h cap per run).
- User (finite T design): defaults target fast, accurate energies and density
  matrices for the RISB loop; the entropy is only needed after convergence (a
  final, more accurate solve). ThermalLatticeSolver's loop does not use the
  impurity entropy or grand potential. Goal: d and f shells, B = 3 (B = 5 if
  feasible), well below 30 min per iteration.
- Fast route B for density matrices (2 orb B = 3 vs fockit): beta 10: M 100
  dt 0.1 drho 2.4e-4 2.8 s; M 200 dt 0.1 3.9e-5 6.1 s; M 200 dt 0.2 1.5e-4
  3.1 s (M 500 dt 0.05: 1.2e-6). beta 100: M 100 dt 0.1 1.9e-6 25 s; M 200
  dt 0.2 6.8e-8 29 s. Low T washes out early errors; beta ~ 10 needs the bond
  dimension.

### d-shell finite-T benchmark (ghost_problem, mu = 1.5, 4 threads, no fockit reference)
| case | route A (eigenstates, M500) | route B (purification) |
|---|---|---|
| d B=1 beta=100 | 4.3 s, <N>=10.00004 (correct) | M200 dt0.2: 43 s, <N>=10.144 (wrong), S=-0.27 |
| d B=1 beta=10 | 2527 s, 427 states | M500 dt0.1: 65 s |
| d B=3 beta=100 | 3452 s, <N>=27 (wrong) | M200 dt0.2: 125 s, <N>=30, S=-11 |
| d B=3 beta=10 | timeout > 1 h | M500 dt0.1: 207 s |
- T=0 DMRG E_min(N): d B=1: N=9..12 -16.72, -18.45, -18.30, -17.67 (gap 0.154 -> N=11 weight ~1e-7 at beta=100, so route B's 10.144 is wrong).
  d B=3: N=26..31 -49.49, -50.33, -49.20, -51.99, -52.82, -51.54: E_min(N) not convex, so route A's outward N walk stopped at 28 and missed N=30.
- Route A: not viable at d B=3 (cost and the N walk). Route B: fast enough; low-T accuracy (sector weights) broken at d size.
- ghost_problem at mu=1.5 sits far from half filling for d (<N>=30/40): not RISB-like; benchmark at half filling next.

### Route B at half filling, d B=1 beta=100 (reference: lowest eigenstates, nondegenerate ground state, S=0)
| M | dt | max dw | max drho | S (exact 0) | time |
|---|---|---|---|---|---|
| 200 | 0.2 | 3.4e-1 | 7.2e-4 | -1.81 | 35 s |
| 200 | 0.1 | 5.3e-3 | 9.7e-4 | -0.26 | 87 s |
| 200 | 0.05 | 2.1e-4 | 7.0e-4 | -0.29 | 162 s |
| 500 | 0.2 | 2.4e-1 | 2.3e-4 | -1.03 | 199 s |
| 500 | 0.1 | 4.6e-3 | 2.5e-4 | -0.10 | 469 s |
| 1000 | 0.2 | 7.0e-2 | 8.1e-5 | -0.56 | 1090 s |
- rho error set by M, not dt; T=0 DMRG at M=500 gives 1e-8 for the same state.
- Cause: at low T the purification is |GS>_P |GS*>_A, and interleaved P/A sites make every cut carry both, so M_purif ~ M_GS^2.
- Fix candidate: ancilla disentangler (Hauschild et al., PRB 98, 235163 (2018)); not in block2 as far as known.

### Todo (finite T, later)
- [x] (closed: method="lowest" does this) Low T: switch to the T=0 ground-state multiplet average when beta * gap is large (gap from extra T=0 solves; heuristic). Purification only for now.
- [ ] Ancilla disentangler (Hauschild et al. 2018): not in block2; own two-site unitary optimizer on block-sparse tensors, non-neighbour ancillas.
- [ ] Graded time steps (dt/4 to beta=1, dt/2 to beta=3, then dt): fixes the entropy / grand potential time-step error; ~5% extra at beta=100, ~4x at beta=1.
- [x] N-only (SGF) purification, in Block2ThermalImpuritySolver as symmetries=[] (seeded first step; test: 1 orb B=1 beta 10 dt 0.1, 3 s, drho 1e-7 seeded vs 2e-2 unseeded; 2 orb B=1 dt 0.05 drho 1.3e-6, ~10x Sz time-step error). Once the full suite stalled >8 min in the thermal Kanamori lattice test (S mode); not reproduced in 6 reruns. Cause found: block2's infinite-T MPS has one N per bond between P/A pairs, and td_dmrg (cutoff 1e-20) drops zero-weight states, so a sector absent at a bond never appears (docstring: "When this MPS has a very low bond dimension, this implementation of td-DMRG may be inaccurate"). With spin orbitals 2j+s every same-spin hop crosses the opposite-spin pair, so no 2-site window seeds it; Sz mode (spatial sites) seeds through neighbouring hops. Not the start state itself (RDMs and overlap with a pair ground state correct) nor the ancilla MPO (explicit-ancilla MPO same result).
  - td_dmrg cutoff=0 fixes small cases (block2 start): 1 orb B=3 drho 0.33 -> 7e-7, 2 orb B=1 2.6e-6 (beta 10, dt 0.05). Sz unchanged by it (2 orb B=3 drho 7e-6, dOmega 5e-4 either way; ~25% slower).
  - 2 orb B=3 N only, cutoff 0: M300 drho 6e-4 dOmega 3.9e-3 (148 s); M600 drho 9e-4 dOmega 2.3e-3 (593 s). Not converging in M: zero-weight seeds are arbitrary SVD vectors, not a subspace expansion. Sz at M300: 7e-6 (63 s).
  - Pair-ground-state start (DMRG on -sum c+_P c_A, noise): 2.6e-3 with default cutoff; no help.
  - Fix (option 2, works): first step exp(-tau H) psi0 by a Taylor series of exact MPO applications (Horner, driver.addition fits onto a random full-sector MPS of bond dim M on a plain 2n-site SGF driver with the physical H embedded on even sites), then td_dmrg to beta/2 - tau with the default cutoff. ln Z gets ln <phi|phi>. Script scratchpad/thermal/seed.py. tau 0.01, K 4..8 equal.
    - 1 orb B=3: drho 8e-7 (12 s); 2 orb B=1: 1.2e-6 (10 s).
    - 2 orb B=3: M300 drho 1.0e-5 dE 1.1e-5 dOmega 4.3e-4 (94 s; Sz M300 7e-6, 5.5e-4, 63 s); M600 drho 1.1e-6 dOmega 3.0e-4 (364 s). Converges in M; dOmega is the time-step error, as in Sz.
- [ ] SOC (T=0 and finite T): N-only purification now works; still needs one block with both spins (no spin_blocks pairing), complex terms (block2 SGFCPX; _real rejects them now), and the seed/MPO in complex mode.
- [ ] Parity-only purification (block2 SAny, Z2 fermion parity): only for N-breaking (superconducting) impurities now; SOC uses N only.

### Block2ThermalImpuritySolver (done)
- Purification only; symmetries ["sz"] (default) or ["s"]; N-only rejected. Defaults bond_dim 500, time_step 0.1 (equal steps to beta/2).
- Outputs rho_*, energy, grand_potential, entropy; overlap (ancilla MPO on the Sz state; S state converted to Sz after the evolution).
- Shared code in _Block2Base (layout, set_h_int/set_h_imp, checks, rho, MPO).
- Tests: 2 orb B=1 beta=10 vs FockitThermalImpuritySolver (sz, s), N-only rejected; ~4-5 s each.
- [x] ThermalLatticeSolver run with Block2ThermalImpuritySolver (see Thermal RISB loop).

### Thermal RISB loop with Block2ThermalImpuritySolver
- block2 td_dmrg default n_sub_sweeps=2 leaves each rk4 step unconverged (drho 1e-5 at M exact, worse with smaller dt); 4 -> 4e-8. Solver now uses 4 (_SUB_SWEEPS). The d-shell M scans above used 2.
- [x] Recheck the d-shell finite-T M scan with 4 sub-sweeps (d B=1 beta=100 half filling, dt 0.1, 4 threads, vs route A reference; scratchpad/thermal/dscan.py, dscan1.log):

  | M | S drho | S entropy (0) | S time | Sz drho | Sz entropy | Sz time |
  |---|---|---|---|---|---|---|
  | 200 | 1.0e-4 | 1.11 | 125 s | 8.5e-4 | 2.30 | 142 s |
  | 500 | 6.4e-5 | 0.31 | 817 s | 1.5e-4 | 1.06 | 958 s |
  | 1000 | 1.2e-5 | 0.027 | 3251 s | 4.7e-5 | 0.46 | 3783 s |

  - Sz M200 same as the 2-sub-sweep run (7e-4..9.7e-4); M500 2.5e-4 -> 1.5e-4. The slow M convergence is real (low-T purification, M ~ M_GS^2), not the sub-sweep bug. S mode ~3-10x better at equal M.
  - drho 1e-5 at beta=100 needs M=1000 S, ~1 h per solve: low T needs the T=0 switch (or a disentangler).
- d B=3 beta=10 half filling, S mode, dt 0.1, 4 threads (dscan2.log; no reference):

  | M | N | E | Omega | S | time | max drho vs M1000 (f / cf / c) |
  |---|---|---|---|---|---|---|
  | 200 | 20.0026 | -39.3012 | -39.934 | 6.33 | 40 s | 5.1e-3 / 1.0e-3 / 1.9e-4 |
  | 500 | 20.0024 | -39.2980 | -39.643 | 3.46 | 285 s | 4.7e-3 / 9.2e-4 / 6.0e-5 |
  | 1000 | 20.0058 | -39.3026 | -39.522 | 2.19 | 1715 s | - |

  - Not converged at M=1000 (29 min per solve): rho_f moves 5e-3, N and E non-monotone, Omega/S still drifting by 0.1. Purification at d B=3 beta=10 is past the 30 min budget without reaching RISB accuracy.
- Kanamori 2 orb B=1 cubic, half filling (n_target=2): T=0.1 S/Sz M200 dt0.05: same 18 cycles as fockit, Z 1e-7, docc 2e-8, Omega 6e-7, mu 3e-7 (65/95 s). T=0.5 dt0.1: 7 s, ~1e-6. -> test.
- Bethe U=2 B=3 (ghosts): T=0.2 S M200 dt0.05 converges in 10 cycles (fockit 7), docc 3e-8, Z 4e-6. T=0.5: some runs converge, some stall at 1e-6..5e-5 for 600+ cycles; run-to-run variation (threads). At a stalled point err 8e-8, block2 impurity error 1e-7, yet lattice Omega off fockit by 1.4e-3: near-flat direction of the B=3 ghost solution (fockit itself does not reach tol 1e-12 at T=0.5; warm-started fockit moves 31 cycles). Map smooth at the solution (line scan error 7e-8, repeat spread 8e-9).
- Sz at M200 on Bethe B=3 (needs 256): truncation noise ~1e-5, DIIS stalls. Truncation sets the reachable tol.
- [ ] B=3 ghost soft direction at T~0.5: understand (gauge? redundant ghost?) and whether OnPlateau/anchoring should handle it.

### method="lowest" (LT-DMRG, Giordano et al.) in Block2ThermalImpuritySolver
- Sectors: N within delta of half filling, every S (S mode) / Sz (Sz mode); one root each, then state-averaged DMRG (block Davidson) with nroots doubled until the highest root is past eta/beta or the sector is exhausted (Weyl-Paldus size). Weights (2S+1) e^{-beta(E-E0)}, beta(E-E0) <= eta. Helpers: _lowest, _spin_sectors, _sector_size; _run/_driver/_sz_state/_state_expectation moved to the base with n_elec, nroots.
- Exact vs fockit with every sector (1 orb B=1, 2 orb B=1, eta 40): 1e-12. Defaults eta 8, delta 2, 2 orb B=1 beta 10: drho 2e-7.
- d B=3 beta 10 half filling, S mode, M 200 (4 threads): 1403 s. Spectrum: singlet ground state; N=21: 5 doublets at 0.48-0.49; N=19: 5 doublets at 0.60-0.62 (5 near-degenerate d orbitals); N=20 S=1 0.84, N=22 S=1 0.96 (outside eta=8). Projected one-at-a-time DMRG had found only 1 of each 5 (stuck), so block Davidson needed.
  - N 20.0506, E -39.2650, Omega -39.3211, S 0.56, 11 multiplets (21 states).
  - Purification vs this: rho_f 5.8e-3 / 7.5e-3 / 3.4e-3 at M 200 / 500 / 1000 (rho_cf 3e-3, rho_c 2e-4); purification N 20.003: truncation under-weights the excited sectors. Purification misses 1e-3 at d B=3 beta 10 even at M 1000 (29 min).
  - Time: ~900 s single-root solves of all ~50 (N, S) sectors (most far above the window), rest the 1->2->4->8-root reruns at N=19, 21.
- [x] Speed up "lowest" (d B=3 beta 10 M 200: 1403 -> 484 s, rho within 1-3e-4 of the earlier runs):
  - Screening (removed, user: heuristics with no guarantee; speed should come from running the sectors in parallel): every sector at M/4 (min 50), tol 1e-6: 51 sectors in 138 s. Kept sectors within 2 * window; counted states in the window by state-averaged screens; full M with count + 1 roots, still doubled while the highest is in the window.
  - Full-M state-averaged DMRG at tol 1e-8 (_ROOTS_TOL) instead of 1e-12: 6 roots 226 -> 65 s; in-window energies agree to 1e-4, rho of the 5 states to 8e-5. Single root at 1e-12 takes 6 s; 6 roots at 1e-12 took 50x that (slow convergence of the highest roots). Kept.
  - Without screening, with tol 1e-8: 943 s (single roots of all 51 sectors ~600 s, then N=19, 21 at 1 -> 2 -> 4 -> 8 roots ~160 s each). All 5 + 5 doublets found; rho vs the unscreened 1e-12 reference 2.9e-4 / 5e-5 / 9e-6.
- [ ] Recheck finding: the single-state solve of N=22 2S=2 lands at 0.949913 above E0 twice, while the 16-state solve finds a state at 0.946103 (a group of ~5 states within 0.012). So one solve can trap above a nearly degenerate state; harmless where the sector is rerun with more states (the rerun finds it), wrong where a sector has one state in the window. The refined states also come out unsorted (first state 0.953747 at N=22, 16 states; also N=20 8 states, N=21 16 states): refining state k does not always reach the lowest state left. The average does not depend on the order, only on finding every state. Cost: 16 states 1220-2037 s per sector vs 15 s for one.
- [ ] Robustness: state-averaged DMRG can skip members of a near-degenerate group, at random (block2's random MPS is not seeded). d B=3 b=10 N=19: 3 of the 5 doublets + states at 1.04 (screen M=50 4 roots; full M=100 with 4 and with 6 roots), while a standalone M=100 solve with 6, 8, 12 roots found all 5. Not a too-few-roots effect. Error at M=100 (9 of 11 multiplets) vs M=200 ref: N +5e-3, E -5e-3, rho_f 1e-3. Tried and removed: extra screen at double the roots (did not catch the M=100 skip; 484 -> 727 s); doubling until the count repeats (more roots at fixed M raise every energy, N=19 M=50 lowest -38.70 / -38.63 / -38.56 at 2 / 8 / 16 roots, so the count drifts; 36+ min). Left to the user (larger M, compare runs), as for a stuck ground-state DMRG.
- [x] Sectors over MPI ranks (comm=MPI.COMM_WORLD, SPMD; both block2 solvers). risb/helpers_mpi.py: Comm protocol, SerialComm (default), round_robin (static scheduling, one place to change), gather_tasks. Every result is an allreduce of rank-local contributions or gathered energies; states stay on their rank (node-local scratch), overlap = allreduce. Purification on rank 0. Threads from OMP_NUM_THREADS (block2 reads it). mpi4py allreduce bitwise identical on all ranks (3, 7 ranks). Tests: tests/test_mpi_block2.py (importorskip mpi4py; serial in the normal run) also run by test_block2.py via mpirun -n 2 python -m mpi4py -m pytest -x (mpi4py runner aborts all ranks on failure; plain pytest hung in MPI_Finalize); mutation checks fail fast. Extra mpi, [tool.uv] no-binary-package mpi4py; local build needs PATH=.venv/bin OMPI_CC=clang (conda openmpi without compiler); CI apt openmpi.
  - Thread scaling of one sector (N=20 2S=4 M=200): 1/2/4/8 threads 9.9/8.2/7.0/7.6 s.
  - d B=3 b=10 M=200 laptop: 1 rank x 10 threads 943 s; 8 x 1 972 s (round 1 292 s, round 2 ~680 s: multi-state solves do use threads); 2 x 5 589 s (round 1 264 s, round 2 ~325 s). rho same to 1e-8. Round 2 = sectors whose lowest is in the window, doubled until the highest is out; here N=19, 21 (5 doublets each, d degeneracy) to 8 states.
- [x] Warnings/logs of "lowest" (rank 0): E0 and sector, lowest beta (E - E0) per N, states in the average, weight of the found states outside the window (lower bound of the truncated weight; rho changes by up to twice it), largest discarded weight. RuntimeWarning if the edge sectors of delta have states in the window, or the truncated weight > 1e-4 (_EXCLUDED_WEIGHT_TOL). d B=3 b=10 eta=8: ~1e-3, would warn.
- [ ] block2-mpi inside the in-window sectors (sub-communicators), the remaining bound of "lowest" on many ranks.
  - Measured (stopped, user: < 1.5x on 4 ranks -> reassess). block2 v0.5.4 built from source with -DMPI=ON on macOS arm64 (AppleClang, libomp, Accelerate, Homebrew Open MPI 5.0.11; 262 s build; scratchpad b2build/). One sector d B=3 b=10 N=21 2S=1, DMRGDriver(mpi=True), same energies on every count. 1 state M=500: ranks x threads 1x8 25 s, 2x4 31 s, 4x2 75 s; 1x1 49 s, 2x1 55 s, 4x1 71 s. 8 states M=200: 1x8 235 s, 2x4 334 s, 4x2 504 s. MPI inside one sector is slower than threads here (and than 1 rank); 8 threads give only 2x over 1 at M=500.
  - block2 facts: driver always uses MPI_COMM_WORLD; ParallelCommunicator.split(group, rank) is exposed but replacing driver.mpi/prule is undocumented. block2-mpi wheels: Linux x86_64 only, link the system libmpi.so.40. Untested: Linux x86_64 + MKL at M >= 1000 on a cluster.
- [x] Pre-existing on dev (not from block2 work), fixed: mypy benchmarks/impurity_solvers.py:132 LatticeSolver.optimize; sphinx -n warnings error_fun, optimizer, FixedPointProblem.cycle (optimize refactor 10792fc).
- [x] eta check, d B=3 b=10 M=200 (2 ranks x 5 threads): eta 8 bound (weight of found states outside) 1.1e-3, would warn. eta 10: 1225 s, 54 states (21 at eta 8), bound 3.6e-4, rho vs eta 8 3.0e-4 / 1.4e-4 / 1.7e-5 (f/cf/c), delta warning (N=22 at beta (E-E0) 9.52). eta 12: killed after 4 h (window 1.2 takes in a dense group at ~1.15; N=19, 21 doubling to 16-32 states).
- [x] (closed: the per-state refinement fixes it. Recheck d B=3 b=10 M=200 S, energies above E0: N=20 singlet 0.000000 with 1/2/8 states; N=21 doublet 0.477369 with 1/8/16 states; no raised lowest energy) State-averaged DMRG with many states at fixed M degrades the lowest ones: eta 12 run, N=20 singlet 0.014 above its own single-state energy (weight error ~13% at beta 10); ~0.007 at eta 8 (8 states). Options: lowest energies (and rho?) from the smaller solves, or raise M with the number of states. Decide before relying on eta > 8.
- [ ] METTS prototype (scratchpad): grand canonical via purified ghost sites (Cao et al.), noise vs 1e-3.
- [x] (done: method="lowest" (eta, delta) and "lowest-scan" (eta) in both thermal solvers, default "lowest"; fockit's eigensolver param renamed; fockit thermal takes comm. 2 orb B=3 b=10: 1216 -> 9 states, rho 8.7e-5 off; d B=1 eta 8: 71 s, 201 states, while the old 1e-14 window ran > 77 min and was killed) fockit: a "lowest" feature for FockitThermalImpuritySolver (lowest states of the sectors near half filling with beta (E - E0) <= eta), as for block2. Its thermal solves take far too long at e.g. beta = 10.
- [ ] MPI everywhere, fockit included (fockit thermal sectors done; T=0 fockit has one sector, would need a distributed eigensolver; ThermalLatticeSolver / k-sums not yet): the target is a cluster with 30+ MPI tasks or cores, and the code uses MPI too little (now only the sectors of the block2 solvers).
- [ ] More symmetries in block2 (check its docs and examples first: user/basic.html, user/advanced.html, tutorial/qc-hamiltonians.html, developer/pg-mapping.html):
  - Point group: Abelian groups (D2h and subgroups) via `initialize_system(orb_sym=..., pg_irrep=...)`, combinable with N, Sz, S. Each spatial orbital needs an irrep; a ghost/bath orbital has its physical orbital's irrep only if Lambda_c and D keep the symmetry (they do when the lattice does). E.g. a d shell in a cubic/tetragonal crystal field. Smaller sectors, faster, and the sector picks the ground-state irrep (a trap like the S/parity ones otherwise).
  - Lz: `SymmetryTypes.LZ` (SAny with SU2/SZ/SGF), for orbitals with a definite angular momentum projection (linear molecules in block2); for an atomic shell without crystal field it needs complex spherical-harmonic orbitals, so check whether block2 takes complex integrals with it.
  - Translation (k): not found in block2's docs yet (search "translation", "k-point" gives only PG mapping/tools pages); check the GitHub source/issues. Mostly relevant to cluster impurities.
  - Same opt-in, user-supplied design as `symmetries` (never automatic).

## Solver survey
See agent-docs/impurity-solvers.md.

### Trapping in the sector of a nearly degenerate state (mix_schedule)
- d B=3 b=10, N=21 2S=1 (5 doublets, one per orbital, spacing 3.7e-3 from the h0_loc split -0.1..0.1): single-state solve at M=200 ended 7.4e-3 above the lowest (3rd member), 6/6 runs; also 2 and 3 states, and in S, Sz and N-only modes; 4 states found it. Single-state at M=400, 800: found.
- Cause: the mixing sweeps (the only stage that moves between the orbital-parity sectors Kanamori conserves) ran at M/4, M/2. There the truncation errors (M=50: 0.04-0.11; M=100: 0.007-0.02) exceed the spacing and reorder the group; without mixing the state never leaves the sector it picked. Not the strength (0.03-1.0 same), not more noise after mixing (to 1e-3).
- Fix: random start and mixing at the full M, strengths 0.1, 0.01, 0.001, 1e-4, 6 sweeps each (3 sweeps: 0/8 found; 6: 8/8). Public as mix_schedule ((strength, sweeps, noise) per stage, () off) on both block2 solvers; mix= removed.
- ED check, d B=1 (Sz mode, every (N, Sz) for N = 8..12): M=100 old traps N=12 (2Sz=0 +1.6e-2, 2Sz=2 +4e-3), new exact in all 10; M=40 old traps 4, new 2 (both N=12; there even 6 states miss the lowest by 2.6e-3, M too small); N=12 2Sz=0: new traps at M=60 3/3 (6 states resolve it to 2e-4), exact from M=80.
- No small half-filled model traps (96 cases: 3-5 orbitals B=1, 2-3 orbitals B=3, shell shifts -2..2, M=40-100), so no fast regression test. A lowest test (d B=1, M=100, S mode, mu=0.5 so N=12 is lowest, beta 1e4, vs ED of N=12) failed with the old schedule and passed with the new, but took ~95 s: not kept (user).
- Cost: lowest d B=3 b=10 M=200 round 1 1160 s (was ~600), N=19 doubling to 8 states 716 s (was ~160). Multi-state solves found the trapped state with old mixing at 4 states: they may not need the full mixing.
- No scheme guarantees the lowest state: check by bond dimension (M vs 2M) and with several states.

### Accuracy of the stored states (energies, variance, refinement, cutoff)
- block2's dmrg energy (src/dmrg/sweep_algorithm.hpp, update_two_dot): Davidson eigenvalue of the two-site problem before split_density_matrix truncates it; sweep energy = min over sites; solve returns the last sweep's. The solvers now report <H> of the stored MPS (energies and rho of the same states). N=21 M=200: 1 state <H> - E_dmrg 5e-5; 8 states (split from block Davidson) 2e-3 to 1e-2.
- Discarded weight is unreliable: lost quantum-number blocks give ~0 (2 orbitals B=1 M=4: 3e-13 with energy 4.7e-3 off; B=3 M=2: 1e-12, 1.8 off). Energy variance <H^2> - <H>^2 (expectation with stacked_mpo, MPO without the constant) catches them. S mode: segfaults in block2, so through the state of a fixed Sz (_sz_state), after the density matrices (it moves the stored MPS center). Cost <1 s/state at d B=3 M=200-500, no extra memory in Sz. Reported (Block2ImpuritySolver.variance, logged for lowest), no warning (user).
- Block Davidson states are poor: N=21 8 states variance 5e-2..1.3e-1 at M=200, 8e-3..1.8e-2 at M=500 (29 min). Sequential projected single-state solves: variance ~3e-5 but out of order (2nd state found 5th; the parity trap again). Fix used: block Davidson finds the set in order, then each state refined alone from its split state (no mixing, projected against refined lower ones, weight 1 + 2 * energy range, <= 20 sweeps): variances 3e-5..4e-4, energies 5e-5 below the 8-state M=400 reference; +~60 s per multi-state solve.
- Full lowest d B=3 b=10 M=200 with mixing at full M + <H> energies + refinement: 1959 s (2391 before refinement), largest variance 1.4e-4 (was ~0.1), rho moved 3.6e-4 / 9.8e-5 / 1.6e-5 vs before. Excluded weight still 1.1e-3 at eta 8.
- cutoff (block2 per-eigenvalue, bond_dim the maximum), N=21: 1 state bond_dim 500: 1e-12 no saving; 1e-10 49 s vs 90 s (bonds 393), energy 5e-7, variance 5e-6; 1e-8 trapped again (7.5e-3, bonds ~150 during mixing). 6 states bond_dim 200: 1e-10 171 vs 199 s, 3e-7. Default 1e-10 everywhere, mixing included (user). Purification loses ~1e-5 in rho at 1e-10 (truncation every step); exactness tests pass cutoff=1e-20.

### Crash at d-shell size: block2's stacked-MPO expectation (variance removed)
- Symptom: heap corruption (abort / segfault / SIGTRAP; glibc "double free or corruption (!prev)") after many sector solves; d B=3 b=10 eta=10 runs died after 7 min to 4 h; on macOS (conda env and a clean uv-only env) and in a native Linux arm64 container (libgomp + OpenBLAS), with and without MPI.
- Cause: driver.expectation(ket, mpo, ket, stacked_mpo=mpo) (used for <H^2>, undocumented in block2; segfaults at once in SU2). risb repro (2 orbitals B=3, Sz lowest, 4 solves): with it, aborts in the 1st-2nd solve (2/2); without it, 4/4 clean. block2-only repro (scratchpad/block2_issue/repro6.py: per (N, 2Sz) sector, 2-state block Davidson, split_mps, refine each by projected DMRG, then stacked expectation of each split state in a second driver) with it, 2 of 3 runs of 234 sectors crashed (SIGTRAP after 106 and 73 sectors), and once more in an earlier run; without it, 3 of 3 clean. Issue draft for block2: scratchpad/block2_issue/issue_draft.md (user posts it).
- Ruled out on the way: driver frame handling (fixed anyway: one driver per function, no del), Accelerate threading (VECLIB_MAXIMUM_THREADS=1), cutoff, full-M mixing, MPI, the conda env. The fast crashes with macOS MallocScribble/MallocGuardEdges in mixing sweeps also happen with the code before today (separate artifact of the checks).
- Variance removed (commit 0413cf2). Without the S -> Sz copies it needed, the small lowest case went 48 -> 18 s.
- Lesson: check block2's docs, pyblock2 modules and issues first (memory check-block2-first). block2 documents max discarded weight + reverse-schedule extrapolation, not the variance.

### block2's own LT-DMRG (pyblock2/ltdmrg.py) vs our lowest
- Theirs: one state-averaged MultiMPS over all (N, 2Sz) targets, fixed nroots, PartitionWeights; old LTDMRG/FCIDUMP API (Sz by default); energies are the pre-truncation ones; no refinement.
- 2 orbitals B=3, half filled, beta 10, M=200, vs fockit exact (max |rho - exact|): ours (Sz, eta 8) 8.7e-5 in 23 s (9 states; excluded-weight bound 2.8e-4); LT-DMRG nroots 10: 8.0e-5, 32 s; 20: 1.4e-4, 112 s; 40: 3.0e-4, 499 s. Accuracy falls and cost rises with nroots (shared basis), as in our block Davidson tests. Kept ours; d-shell comparison skipped (hours, expected worse).
- Feeding it the same Hamiltonian: write a FCIDUMP with DMRGDriver.write_fcidump from the integrals of our Sz MPO, read with init_hamiltonian_fcidump (passing arrays to init_hamiltonian gave a different Hamiltonian).
- Variance back as opt-in `calculate_variance` (default False), via driver.multiply: ||(H - <H>) psi||^2 with (H - <H>) psi fitted at the bond dimension of psi (underestimates: 0.92-0.95 x exact at 1x M, 0.98-0.99 at 2x M on d B=3; agrees with stacked to 3-4 digits on 8 orbitals). Only the T=0 ground state / the states in the "lowest" average; ValueError with purification. Cost: ~half a bare DMRG solve at d B=3; in lowest (2 orbitals B=3, b=10, M=200) 17 -> 18 s (Sz), 8 -> 8 s (S). Crash tests: block2-only 3/3 x 234 sectors clean; risb lowest 4/4 clean in Sz and S (stacked aborted in run 0-1). multiply supports block2's MPI; stacked raised NotImplementedError under it.

### eta 8 vs eta 10, d B=3 half filled, beta 10, M=200, S, 2 ranks x 5 threads (uv env, Homebrew Open MPI)
- eta 8: 21 states, excluded weight 1.1e-3 (warns), solve 1405 s. eta 10: 54 states, excluded 3.6e-4 (still warns), solve 2776 s by perf_counter (wall 12170 s: the laptop likely slept; perf_counter stops in sleep), discarded 1.7e-5, largest variance (multiply) 6.6e-4. eta 10 also warns on delta: N=22 has a state at beta (E - E0) = 9.54, so a strict eta 10 needs delta 3. No crash.
- rho change eta 8 -> 10: f 2.3e-4, cf 1.4e-4, c 8.9e-6. The warning's bound (twice the excluded weight, 2.2e-3) is ~10x pessimistic here. Purification (M=1000, dt 0.1) is 3.7e-3 off lowest eta 10.
- So eta 8 is good to ~2e-4 in rho here, at half the cost of eta 10.

### Todo (charge predictor)
- [x] (closed: no change) Cost of block2's `ChargePredictor.set_h_imp_elements`: it builds the MPO of the impurity Hamiltonian and takes up to 36 expectation values between the 8 kept states, once per `_predict_mu` and once per `add_states` (with match_last_solve). `charge(dmu)` costs 30 µs, two eighs of at most 8 × 8.
  - One orbital on ligands (metal_on_ligand, U = 6, N = 2.8, beta = 100, tol 1e-6, 30 cycles): 63 calls, 7.0 s of 22 s; impurity solves 9.7 s. The solves are cheap here (0.3 s).
  - d shell (5 orbitals, 2 bath orbitals each, Kanamori U = 4, J = 0.6, M = 300, Sz = 1/2, 8 kept states; `scratchpad/d/item7_costs.py`), per cycle: solve 29–56 s, charge response 9–12 s, rest of add_states 0.3–1.4 s, set_h_imp_elements 0.9 s twice, so about 3 %. In one call the MPO takes 5 ms and the 36 expectation values 0.83 s (the overlaps alone 0.42 s).
  - Alternatives on the same states: interaction elements kept from add_states and one-body MPO per call, 0.68 s; transition 1-RDMs, 113 ms per pair (15 new pairs per add_states, about 2 s), then no MPS work per call. The elements from the 1-RDMs match the expectation values to 3e-14, so their phase is consistent for states in one scratch folder. Shifting the old elements by the N_c elements after a step of mu saves about 0.5 s per cycle but ties the predictor to how the lattice solver changes the impurity Hamiltonian. None is worth it.
  - On the d shell the predictor's cost is the charge response, one linear solve of (H - E0) x = Q N_c |0> per solve at the solver's bond dimension (`response_sweeps`, `response_tol`), shared with `charge_susceptibility`.

### Warm start (`reuse_ground_state`)
- Each solve of `Block2ImpuritySolver` can start in each sector from a copy of that sector's ground state of the previous solve, then `warm_mix_schedule` (default 1e-1, 1e-2, 1e-3, 1e-4, 2 sweeps each, "V1b"), then the usual final DMRG. Off by default. `checkpoint()` saves and restores the copies, so the rerun of a rejected step starts where the original solve did. The thermal solver and the charge response always start cold.
- Prototypes (scratchpad `warm/warm_patch.py`): plain warm start (no mixing) is trapped on a Zeeman path through Sz crossings (only N imposed) by up to 1.2, and on a crystal-field path through Kanamori parity crossings (Sz=0) by up to 0.9; V1 (1e-2, 1e-3, 1e-4, 2 sweeps each) and V1b are exact on both. The trap needs the default cutoff 1e-10: with cutoff 1e-20 the bonds keep tiny weights of the other parities and plain warm escapes (test uses the default settings for this reason).
- Rejected: a discarded-weight rule (cold after a truncated solve) turns warm off on every d-shell solve (discarded weight 1e-7 to 4e-4 at M=500); a cold check every k solves made RISB worse (L2 converged elsewhere, L3 115 solves).
- Small lattices (2-3 orbitals, B=1-3, M=100-200), solves to converge, cold vs V1: L1 17 vs 17; L2 30-33 (14 runs) vs 29-34 (15 of 16 runs, one 118); L3 33-60 vs 28-37. Same Z.
- Replays of stored Bunya Hamiltonians (spincrossover, M=500, Sz=0; scratchpad `warm/replay*.py`), sweeps per solve after the first, cold / V1 / V1b: berlingreen Fe2 (12 CSC points) 39.2 / 17.6 / 24.5; Mn3Sn Mn2 (10 RISB iterations of CSC cycle 0) 55.2 / 38.9 / 38.9 (Mn2 final sweeps mostly at the 40 cap either way).
- History dependence (largest |rho_c - rho_c cold|, median): Fe2 cold seed 1 3.9e-7, V1 2.5e-5, V1b 1.8e-5 (max 4e-6, 2.7e-4, 7.4e-5); Mn2 V1 1.9e-4, V1b 9.0e-5. Energies: no variant systematically lower; on Mn2 V1 averages 2x further above the lowest than cold and V1b. Moments follow cold to 2e-3 through the Mn2 Sz sign flips. The M=12 predictor test fails with a warm start (filling 4e-5 off): it stays cold.

- Charge response from the previous response (dropped): 11 Fe2 replay points, warm ground states, same ground state for both guesses (scratchpad `warm/response_probe.py`, `replay_resp.py`, `resp_fe.jsonl`). After one sweep both guesses are equally far from the final value (up to 1.3e-4 short); all fits run all 20 `response_sweeps`; chi agrees to 1.4e-5. Nothing to save while the fit always hits the cap (next todo).

### Warm start of Block2ThermalImpuritySolver "lowest" (prototype)
- Prototype (scratchpad `warm/warm_thermal_patch.py`, `thermal_bench.py`): A, each single-state solve of a sector starts from that sector's lowest state of the previous solve, with warm_mix_schedule; B, the first rerun of a sector with more states uses the previous solve's number of states of that sector. Checkpoint keeps the states and counts. Two-orbital Kanamori U=3 J=0.6, cubic nkx=10, n_target=2, beta 10, S, M=200, eta 8, delta 2, RISB tol 1e-6.
- B=1, sweeps per solve (single / state-averaged x states / refinement), solves: cold 297/862/96 (45 solves), 297/1039/115 (29); A 127/979/109 (29); A+B 125/748/83 (43), 131/769/85 (17). Z and docc agree with cold to 2e-6 and 3e-7. Solve counts vary 17-45 in every mode. A first A run was killed after an hour without output; a traced rerun converged in 34 solves, 126/1085/120, Z 0.2553840, docc 0.0367662. Its slow middle (solves 15-25) is the RISB loop moving h_imp: every sector's lowest energy shifts together, particle-hole partner sectors agree to 1e-5.
- Patched (AB) test run: the 16 lowest/diagnostics tests of test_block2 pass (single solves, so warm path barely used); scratch `warm/test_warm_thermal.py` second solve after a solve at another mu matches fockit exact ([], sz, s lowest; s lowest-scan). Scratch lowest lattice test (B=1, beta 10, settings EXACT, vs fockit thermal): Z and mu within 1e-5 / 1e-6, docc 0.0367659 vs exact 0.0367682, cold the same (0.0367659), so the default eta window, not the warm start (warnings: excluded weight ~7e-4).
- B=3 (not run to convergence: the cold run drifted for 70+ solves, ~3.5 min per solve), sweeps over the first 10 / 20 / 30 solves: cold single 5670 / 11342 / 17040, state-averaged x states 14974 / 27240 / 39672; A+B single 2646 / 4996 / 7343 (-57 %), state-averaged 14228 / 25606 / 34114 (-14 % at 30). The trace of rho_f took different paths (cold 4.7-5.8, warm 6.0-6.5).

### Todo (warm start)
- [x] A warm start for `Block2ThermalImpuritySolver` (each state of "lowest" from the previous solve's; purification always starts at infinite temperature). Done as A+B under `Block2Settings.reuse_states` (renamed from `reuse_ground_state`, shared with the T=0 solver); test: second solve after one at another mu matches fockit exact.

### Todo (sweep cap)
- [ ] `test_two_orbital_kanamori_lattice_at_finite_temperature_is_the_exact_one` (purification, settings EXACT) fails some runs: the thermal RISB loop does not converge to 1e-7 and runs ~25 min (2 of 7 runs, 2026-11-26; passes in 20-45 s otherwise). It only calls td_dmrg, so not the DMRG tol.
- [x] Stopping rule of the charge response: default `response_tol` 1e-8 -> 1e-5 (suite passes, incl. chi vs exact at rel 1e-4). On the Fe2 replay (M=500) the value block2 checks, <0|N_c|x> = chi/2, is within ~1e-6 of its final value after 2-4 sweeps, then alternates between forward and backward sweeps by 6e-7 to 5e-6 (likely the truncation at M). block2 stops when 3 consecutive sweeps change it by less than `response_tol` (1e-8, absolute), which an alternating fit never meets, so every fit runs all 20 sweeps. Between sweeps in the same direction it changes by ~1e-9. The chi of the stored response differs from the last checked value by up to 6e-6 (the accuracy at this M). With `response_tol` 1e-5 the same 11 fits would stop after 5-7 sweeps, within 6e-6 of the final value; with 1e-6, 3 of 11 stop (sweep 8).
- [x] Why Mn3Sn Mn2 solves hit `max_sweeps` (40): default `tol` 1e-9 -> 1e-7 (suite passes; the looser-settings test now also runs 1e-6). Bunya CSC run (spincrossover `examples/Mn3Sn/vasp`, unrelaxed bilayer, B=3, M=500, Sz=0, cutoff 1e-10): every solve of cycle 0 stopped at 40 sweeps after mixing, discarded weight 6e-5 to 4e-4, 10-22 min per solve on 16 cores. Local replay of those 10 Hamiltonians: cold 4 of 10 and warm 6 of 9 at the cap; berlingreen Fe2 (same size) converges in 6-40. Check the sweep energies near the cap (converging slowly or oscillating at the 1e-9 tol), the effect of M, and the noise schedule.
  - The Bunya Mn3Sn run used risb before 45bb4c5, with DMRG tol 1e-12 (block2 log: "not converged to desired tolerance of 1e-12" on all 10), so the cap there is the old tol. Fe2 on Bunya already had 1e-9.
  - Final-stage sweep energies of the 10 Bunya Mn2 solves (scratchpad `warm/sweepcap.py`): within 1e-6-1e-5 of the 40th-sweep energy after 3 sweeps, then a slow drift of 1e-9-1e-8 per sweep with occasional drops of 1e-7-1e-6 (e.g. at sweep 20-28), energy sometimes rising by up to 2.6e-6 between sweeps. block2 stops at the first noiseless sweep that changes E by less than tol; applied to these logs, tol 1e-9 stops at 16-38 sweeps (2 of 10 never). Fe2 Bunya logs: within 3e-7 after 3 sweeps, stops at 7-11 (the rule reproduces the logged sweep counts).
  - Loose vs tight (scratchpad `warm/replay_mn_tol.py`, `mn_tol.jsonl`; Mn2 replay points 0-4, current risb): cold solve at tol 1e-7, then continued from that state at 1e-9 (no mixing, 40-sweep cap). Final sweeps loose 4, 4, 4, 23, 10; continuation 28, 40, 20, 27, 6. Continuing lowers E by 1e-7 to 2.2e-5 and changes rho_c by 1.5e-5, 1.3e-5, 1.5e-5, 3.3e-4, 4.9e-5 and the moment by 7e-5 to 2.3e-3 (point 3, moment -0.35). An independent cold solve at 1e-9 (`replay_mn_seed.jsonl`, final sweeps 35, 40, 14, 40, 15) differs from the tight state by 4e-6 to 2.5e-4 in rho_c (2.5e-4 at point 3), so the extra sweeps move rho_c by about the spread between independent solves at M=500.
  - Same at loose tol 1e-6 (`mn_tol6.jsonl`): final sweeps 3, 3, 3, 4, 3; continuing changes rho_c by 3.2e-5, 3.2e-5, 1.0e-4, 1.5e-3, 1.9e-4 and the moment by up to 1.1e-2 (point 3), several times the spread between independent solves. Kept 1e-7.
