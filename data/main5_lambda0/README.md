# Five-system lambda=0 paper data

This directory contains the latest compact numerical results for FeSe Fe and
Se vacancies, FeSe Cu substitution, and FeTe Fe and Te vacancies. All
plot-facing products are CSV files generated from the validated production
calculations on 2026-08-08.

Use these files directly:

- `dos/`: symmetric four-case full-BdG Nambu DOS from `-1` to `1 eV`;
- `cutoff/`: quasiparticle, counterterm, and total `U33-11` convergence;
- `impurity_gap_suppression/main5_impurity_gap_suppression.csv`: the five
  production results and their matched `s_a(r)=1` controls.

`EXPORT_SPEC.md` defines every quantity and unit. `manifest.csv` records the
row/column contract and SHA-256 for each data CSV. Verify the complete package
with:

```bash
sha256sum -c final_checksums.sha256
```

Paths in provenance columns are workspace-relative source identifiers, not
download locations. Their hashes bind this compact export to the validated
upstream calculations, which are too large or license-restricted for this
repository.
