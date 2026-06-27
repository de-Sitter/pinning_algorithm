# Pinning Algorithm

This repository is a generic reference implementation of the point-defect
vortex-pinning workflow used in the accompanying paper.  It is not a data
archive for one material system.  The same code path is intended for vacancies,
substitutions, interstitials, and point defects that change the local orbital
count.

## What Is Included

- A material-independent Python package in `src/pinning_algorithm`.
- A patch builder that maps clean and defect structures into matched atoms,
  missing clean atoms, substitutions, and extra interstitial atoms.
- Finite-basis builders for the stitched normal Hamiltonian `H0` and the
  generalized overlap `S`.
- A BdG free-energy layer using `-0.5 * Tr|H_BdG| + E_cond`.
- A four-configuration pinning-energy cycle.
- A `pinning-workflow` command that reads VASP POSCAR/CONTCAR and
  Wannier90 `*_hr.dat`/`*_centres.xyz` directories.
- Minimal examples and tests using synthetic VASP/Wannier90-style directories.

No production VASP outputs, pseudopotentials, Wannier files, or paper result
tables are included.

## One-Command Workflow

For a new material and point defect:

1. Run the external DFT and Wannier90 workflow for the clean and defect cells.
2. Copy `examples/fese_fe_vacancy/config.yaml` and replace the four input
   directories with the local clean/defect VASP and Wannier90 paths.
3. Run:

```bash
pinning-workflow run config.yaml --output results/fese_fe_vacancy
```

The command reads POSCAR/CONTCAR and Wannier90 `*_hr.dat`/`*_centres.xyz`,
classifies the point defect, stitches finite `H0`, builds `S`, evaluates
vortex/no-vortex BdG free energies for the configured origins, and writes
`summary.json` plus `origin_free_energies.csv`.

The reported pinning energy is
   `U_pin = (F_v - F_n)_pinned - (F_v - F_n)_reference`.

The reported local force uses
`|(F_v - F_n)_pinned - (F_v - F_n)_near| / distance`, with the distance and
line length supplied in the YAML file.

## Overlap Modes

`overlap.mode: identity` is included so reviewers can check the full directory
plumbing from their own VASP/Wannier90 output.  It is not a strict PAW
generalized-S result.

For strict production use, provide PAW-corrected clean-defect overlap blocks:

```yaml
overlap:
  mode: npz-blocks
  path: /path/to/paw_sdc_blocks.npz
```

The `npz` file stores one `metadata_json` array plus named matrix arrays.  Each
metadata item contains `patch_atom_key`, `clean_relative_key`, and `array`.

## Minimal Example

```bash
python -m pip install -e ".[test]"
python examples/fese_fe_vacancy/run_toy_workflow.py
pytest
```

The example creates synthetic FeSe Fe-vacancy VASP/Wannier90-style directories
under `examples/fese_fe_vacancy/_toy_run/`, then runs the same workflow command
path used for reviewer-supplied directories.  It demonstrates the code path
without publishing production VASP/Wannier data.

## Repository Layout

```text
src/pinning_algorithm/
  structures.py     # clean/defect structure primitives
  models.py         # labelled tight-binding models
  defects.py        # generic point-defect patch classification
  stitching.py      # finite H0 and generalized-S builders
  bdg.py            # BdG spectrum and free-energy cycle
  workflow_runner.py # directory-based one-command workflow
  io_vasp.py        # POSCAR/CONTCAR reader
  io_wannier90.py   # Wannier90 hr/centre reader
examples/
  fese_fe_vacancy/
tests/
docs/
```

## External Requirements

The package does not run DFT by itself.  A production calculation still needs
an external first-principles workflow that provides:

- clean and defect structures,
- clean and defect Wannier Hamiltonians in a common physical convention,
- atom/orbital labels for the Wannier basis,
- PAW-corrected clean-defect overlap blocks when generalized `S` is required,
- pairing-model parameters and vortex/reference origins.

## Release Notes

Before public release, add the final project license and citation metadata
chosen by the authors.
