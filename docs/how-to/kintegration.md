# K-space integration

Use equal weights for precomputed Hamiltonian arrays:

```python
from risb.kintegration import BandKIntegrator

band_integrator = BandKIntegrator(beta=200)
S = LatticeSolver(h0_k, gf_struct, impurity_solver, band_integrator, n_target=n_target)
```

Supply mesh weights or another smearing function:

```python
from risb.kintegration import gaussian_function

band_integrator = BandKIntegrator(weights, smearing=gaussian_function, beta=200)
```

Fill the bands of a Hamiltonian on the mesh and average their density matrix over the Brillouin zone:

```python
bands = band_integrator.diagonalize(h_k)
mu, dmu = band_integrator.find_mu(bands, n_target)
occupations = band_integrator.occupations(bands, mu, dmu)
density = {
    bl: band_integrator.integrate(rho)
    for bl, rho in bands.to_orbital_basis(occupations).items()
}
```

Extrapolate band integrals to T=0 using a supplied sequence of inverse temperatures:

```python
from risb.kintegration import extrapolate_band_integrals


def density(occupations, hole_occupations):
    return {
        bl: band_integrator.integrate(rho)
        for bl, rho in bands.to_orbital_basis(occupations).items()
    }


result = extrapolate_band_integrals(
    band_integrator,
    bands,
    density,
    betas=[20, 40, 80, 160, 320, 640],
    atol=1e-8,
    rtol=1e-6,
    n_target=n_target,
)
```
