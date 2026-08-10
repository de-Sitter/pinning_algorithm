# Changelog

All notable changes to this project are documented here.

## 2.1.0 - 2026-08-10

### Added

- Validated, plot-ready CSV results for the five mainline `lambda=0` systems:
  FeSe Fe/Se vacancies, FeSe Cu substitution, and FeTe Fe/Te vacancies.
- Symmetric four-case Nambu DOS, cutoff convergence through `1 eV`, and
  impurity-gap-suppression controls with portable provenance hashes.
- Release-data tests for manifest/checksum integrity, private-path removal,
  DOS symmetry, energy-component closure, and validation status.

### Changed

- Release archives now contain compact derived paper data while continuing to
  exclude licensed and large raw VASP/Wannier/PAW/BdG artifacts.
- DOI-facing metadata uses the stable Zenodo concept DOI so it resolves to the
  latest published software version.

## 2.0.0 - 2026-08-04

### Added

- Parameter-free dense unitary optimization of clean/defect boundary
  Hamiltonian mismatch.
- Consistent final-basis transforms for Hamiltonian, overlap, cross overlap,
  and singlet pairing.
- Strict PAW Bloch-overlap projection into independent clean and defect
  Wannier subspaces.
- Full-BvK UNK pairing contraction with PAW one-centre all-electron correction,
  translation reduction, shared-input fingerprint validation, and fail-closed
  validation.
- Occupancy-derived chemical potentials, one common origin cutoff, exact
  projected BdG spectra, projected-pairing counterterms, and force extraction.
- Strict production manifest, FeSe Fe-vacancy-shaped synthetic example, CI,
  license, citation, and Zenodo metadata.
- SHA-256 linkage between the converged global-gauge summary and every rotated
  PAW pairing matrix.
- Tag-gated release automation that retests the source and attaches wheel and
  sdist artifacts to the GitHub Release.

### Changed

- The original directory workflow is explicitly classified as a smoke test and
  can no longer be mistaken for a paper-production calculation.
- Package metadata now follows the public release version.

## 1.0.0 - 2026-06-25

- Initial generic point-defect structure, stitching, overlap, BdG, and
  directory-workflow reference implementation.
