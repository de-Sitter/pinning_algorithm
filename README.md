# Pinning Algorithm

[![CI](https://github.com/de-Sitter/pinning_algorithm/actions/workflows/ci.yml/badge.svg)](https://github.com/de-Sitter/pinning_algorithm/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21872387.svg)](https://doi.org/10.5281/zenodo.21872387)

Generic code for the first-principles quantum-spectral calculation of
elementary vortex pinning by an arbitrary point defect. The implementation is
material independent: vacancies, substitutions, interstitials, and defects
that change the local orbital count use the same mathematical workflow.

Version 2.1 implements the production conventions used by the revised paper:

- independent clean and defect DFT/Wannier bases connected by a PAW cross
  overlap and a generalized normal problem `H C = S C E`;
- one dense unitary defect gauge that minimizes only the clean/defect boundary
  Hamiltonian mismatch, with no lambda regularizer;
- full Born-von-Karman (BvK) smooth-grid pairing plus the PAW one-centre
  all-electron correction in the localized Wannier basis;
- the pairing congruence `Delta_new = Q^dagger Delta_local Q*`;
- an occupancy-derived chemical potential and one common physical cutoff over
  all vortex origins;
- exact projected BdG free energies, including
  `Omega_qp = -0.5 Tr|H_BdG|` and
  `Omega_ct = inv_g(Ec) ||Delta_projected||_F^2`;
- the four-position vortex-insertion subtraction and elementary pinning force.

No VASP source, POTCAR, or raw DFT/Wannier output is distributed in this
repository. Compact, plot-ready paper results are included as CSV files.

## Paper Data

The latest five-system results computed with the mismatch-only (`lambda=0`)
global gauge are in [`data/main5_lambda0`](data/main5_lambda0). The package
contains:

- one symmetric four-case Nambu DOS table for each system;
- quasiparticle, counterterm, and total pinning-energy convergence through
  `1 eV` for each system;
- production and `s_a(r)=1` impurity-gap-suppression controls;
- validation metrics, source hashes, a manifest, and file checksums.

Start with [`data/main5_lambda0/README.md`](data/main5_lambda0/README.md) and
[`EXPORT_SPEC.md`](data/main5_lambda0/EXPORT_SPEC.md). Verify the archived
files from that directory with:

```bash
sha256sum -c final_checksums.sha256
```

The CSVs are derived numerical products. They do not include licensed inputs
or the large raw VASP, Wannier90, UNK, PAW-projector, and BdG intermediates.

## Two Execution Levels

`pinning-production` is the strict post-VASP/Wannier entry point. It consumes a
validated manifest whose `H0`, `S`, vortex `Delta`, and no-vortex `Delta` all
carry the same final-basis identifier. It fails closed if PAW completion, BvK
coverage, gauge consistency, or basis provenance is missing.

`pinning-workflow` is a lightweight directory and stitching smoke test. Its
onsite pairing field and optional identity overlap are deliberately marked
`production_use_allowed: false`; its energies are not paper results.

## Install And Test

```bash
python -m pip install -e ".[test]"
pytest -q
```

Run the small FeSe Fe-vacancy-shaped numerical example outside the repository:

```bash
python examples/fese_fe_vacancy/run_projected_example.py \
  --output /tmp/pinning-fese-fevac-example
```

The example exercises the complete projected calculation and writes eight BdG
spectra, `origin_free_energies.csv`, and `summary.json`. It uses synthetic
matrices, so the summary remains explicitly non-production and does not claim
to reproduce the FeSe value in the paper.

## Production Run

Start from the annotated template:

```bash
cp examples/fese_fe_vacancy/production_manifest.template.yaml my_system.yaml
pinning-production validate my_system.yaml
pinning-production run my_system.yaml --output /scratch/my_system_pinning
```

The same example directory also contains templates for the strict PAW overlap
attestation, the boundary-polar/mismatch-only gauge, and all four FeSe
Fe-vacancy pairing profiles. Their coordinates illustrate the published 6x6
patch convention and must be regenerated when the cell or defect origin
changes.

The command performs the generalized normal diagonalization, solves the
projected occupation, chooses the common cutoff, projects both pairing
operators, diagonalizes every projected BdG matrix, evaluates quasiparticle and
counterterm components, and writes the pinning energy and force.

The basis-sensitive overlap, gauge, and defect-patch pairing ingredients can
be generated with the included generic stages:

```bash
# 1. Project strict PAW Bloch overlaps into the two Wannier bases.
pinning-cross-overlap \
  --m-dc M_defect_clean_k.npy \
  --paw-provenance M_defect_clean_provenance.json \
  --defect-u U_defect_k.npy \
  --defect-basis-id defect-localized-checkpoint-gauge \
  --clean-u U_clean_k.npy \
  --clean-basis-id clean-localized-checkpoint-gauge \
  --kpoints kpoints.npy \
  --translations bvk_translations.npy \
  --output-dir sdc

# 2. Initialize from the boundary overlap and minimize only boundary H mismatch.
pinning-production optimize-gauge \
  examples/fese_fe_vacancy/global_gauge.template.yaml \
  --output gauge

# 3. Run one independent PAW Delta shard per BvK translation.
pinning-paw-delta-translation \
  --checkpoint /vasp-defect/wannier90.chk \
  --unk-dir /vasp-defect/UNK \
  --cproj /vasp-defect/PIN_CPROJ_SET1.bin \
  --poscar /vasp-defect/POSCAR \
  --potcar /secure/POTCAR \
  --profiles profiles.json \
  --basis-id defect-localized-checkpoint-gauge \
  --translation-index 0 \
  --output delta_parts/translation_000.npz

# Repeat translation-index over the complete BvK set, then reduce and rotate.
pinning-paw-delta-reduce \
  --partial-dir delta_parts \
  --output-dir delta_localized

pinning-paw-delta-rotate \
  --input-dir delta_localized \
  --global-gauge gauge/global_gauge_q.npy \
  --gauge-summary gauge/gauge_summary.json \
  --output-dir delta_final
```

The translation shards are independent and should be submitted as a scheduler
array for a production supercell. The reducer checks exact translation
coverage, shared input provenance, PAW-completed Wannier orthonormality, and
pairing symmetry before setting `production_use_allowed: true`.

See [Production workflow](docs/production_workflow.md) for the complete input
contract and [UNK-to-Delta](docs/unk_to_delta.md) for grid, gauge, and memory
details.

## Required First-Principles Outputs

For each clean/defect calculation, retain:

- `POSCAR` or `CONTCAR`, Wannier90 `*_hr.dat`, `*_centres.xyz`, and `*.chk`;
- every same-gauge `UNK*` file over the Wannier k mesh;
- strict PAW clean-defect Bloch overlap matrices `M_dc(k)`;
- same-gauge PAW projector coefficients for the defect pairing calculation;
- the matching POTCAR, supplied locally and never committed.

Stock `hr.dat`, `UNK*`, and `WAVECAR` files do not by themselves contain the
PAW projector coefficients needed by the strict all-electron correction. A
site-local VASP exporter or an equivalent independently validated PAW backend
must provide the documented `PINCPR01` CPROJ interface. The repository reads
that interface but cannot distribute VASP or licensed pseudopotentials.

## Current Pairing Scope

The revised production results use a dense three-dimensional PAW-integrated
`Delta_ij` block inside the defect patch. The clean exterior retains the local
diagonal field, and real-space defect-clean cross-boundary pairing blocks are
zero. This scope is encoded in every strict manifest as
`paw_dense_defect_patch__diagonal_clean_exterior__zero_realspace_cross_pairing`.
It is not described as a full-finite-box PAW pairing calculation.

## Repository Layout

```text
src/pinning_algorithm/
  defects.py             generic point-defect classification
  stitching.py           finite H0 and generalized-S construction
  cross_overlap.py       PAW M_dc(k) to Wannier S_dc(k/R)
  gauge.py               mismatch-only global unitary optimization
  unk_delta.py           smooth UNK diagnostic and checkpoint parser
  paw_*.py               PAW CPROJ/POTCAR and all-electron Delta backend
  production.py          projected normal/BdG/free-energy mathematics
  production_runner.py   strict manifest runner and output validation
examples/fese_fe_vacancy/
data/main5_lambda0/    validated lambda=0 paper plotting data
tests/
docs/
```

## Citation And License

Citation metadata are in `CITATION.cff`. Release-specific metadata are in
`.zenodo.json`. The code is distributed under the MIT License; VASP, Wannier90,
and pseudopotential licenses remain separate.

Version 2.1.0 is archived at
[Zenodo DOI 10.5281/zenodo.21872387](https://doi.org/10.5281/zenodo.21872387).
The persistent concept DOI for all versions is
[10.5281/zenodo.20951165](https://doi.org/10.5281/zenodo.20951165).
