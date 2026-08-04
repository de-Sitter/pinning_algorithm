# Production Workflow

## Scope

`pinning-production` is the reproducible post-VASP/Wannier driver. It accepts
any point defect after the first-principles outputs have been adapted into four
final-basis matrix sets. This boundary is intentional: VASP launch commands,
scheduler topology, licensed POTCAR locations, and PAW exporter builds are site
specific and cannot be encoded safely in one portable command.

The material-independent numerical calculation after that boundary is one
command and one manifest.

## Basis Contract

Each origin provides four square arrays:

- normal Hamiltonian `H0` in eV;
- positive-definite generalized overlap `S`;
- vortex pairing `Delta_v` in eV;
- no-vortex pairing `Delta_n` in eV.

Every descriptor requires the same non-empty `basis_id` within one origin. The
identifier should change whenever the defect gauge, orbital ordering, patch
position, or finite-box assembly changes. Arrays can be dense `.npy`, a
single-key `.npz`, or SciPy sparse `.npz` files. Sparse matrices are converted
to dense for the exact generalized eigensolve.

The strict provenance block records all non-numerical invariants:

```yaml
provenance:
  localized_wannier_basis_orthonormal: true
  lowdin_applied: false
  paw_generalized_overlap: true
  paw_all_electron_pairing: true
  full_bvk_pairing_domain: true
  same_fixed_global_q_all_cases: true
  global_q_objective: boundary_hamiltonian_mismatch_only
  delta_transform: Q_dagger_Delta_Q_star
  pairing_scope: paw_dense_defect_patch__diagonal_clean_exterior__zero_realspace_cross_pairing
```

Changing a failed field to `true` does not repair an input. These declarations
must be backed by the summaries emitted by the PAW reducer, gauge optimizer,
rotation step, and finite-box assembler.

## Input Preparation

1. Use mutually compatible clean and defect VASP settings, including PAW
   datasets, plane-wave cutoff, k mesh, spin convention, and raw-band range.
2. Localize both systems independently with Wannier90. Preserve `*.chk`, `UNK*`,
   `*_hr.dat`, centres, and the exact wavefunction gauge used by the PAW export.
3. Build strict `M_dc(k)` in the common PAW Bloch Hilbert space and run
   `pinning-cross-overlap` to obtain `S_dc(k/R)`.
4. Determine matched host orbitals and boundary rows. Run
   `pinning-production optimize-gauge` with hopping NPZ keys `R_dx_dy_dz` and
   the matched-host `S_dc(R=0)` block. The latter fixes a boundary/core polar
   initialization but is absent from the mismatch-only objective.
5. Compute every BvK PAW pairing shard in the localized basis, reduce all
   shards, then rotate with the selected `Q` and its converged
   `gauge_summary.json`. The rotation stage verifies the unitary SHA-256 and
   the mismatch-only objective before accepting the transformed pairing.
6. Assemble four finite boxes with one translated defect patch. Transform H0,
   S, and Delta consistently and assign one `basis_id` to each resulting set.
7. Sample the clean Wannier Hamiltonian on the chosen coupling k mesh and save
   all physical eigenvalues in eV for the `g(Ec)` kernel.
8. Fill the production manifest, validate it, and run the workflow.

The cross-overlap command requires a small provenance JSON next to `M_dc(k)`:

```json
{
  "production_use_allowed": true,
  "paw_all_electron": true,
  "same_wavefunction_gauge": true,
  "matrix_definition": "M_dc(k)=<psi_defect(k)|psi_clean(k)>_PAW_all_electron"
}
```

This file is an assertion from the PAW export/validation stage, not a numerical
substitute for that stage. The command also verifies column orthonormality of
both supplied Wannier gauges.

## Commands

```bash
pinning-production validate production.yaml
pinning-production run production.yaml --output /scratch/run-name
```

Successful output contains:

- `summary.json` with the full method and input provenance;
- `origin_free_energies.csv` with all four vortex-insertion costs;
- eight lossless BdG eigenvalue arrays under `spectra/`;
- total, quasiparticle, and counterterm pinning energies;
- point force and force per unit vortex length.

`--allow-nonproduction` exists only for synthetic tests and method development.
It retains every failed provenance item and never changes
`production_use_allowed` to true.

## PAW Export Boundary

The package understands the documented `PINCPR01` projector binary used by the
validated workflow. A standard VASP distribution does not emit this file.
Compile a site-authorized exporter against the user's licensed VASP source, or
provide an independently validated backend with equivalent coefficients.
Never put VASP source, POTCAR files, credentials, or raw proprietary artifacts
in this repository or a public Zenodo record.

## HPC Execution

`pinning-paw-delta-translation` exposes an explicit translation index, so its
BvK shards can be submitted directly as a scheduler array and reduced only
after every dependency succeeds. The portable `pinning-production` reference
driver evaluates origins and BdG sectors in one process; it does not pretend to
be a multi-node launcher. Large installations can shard the pure functions in
`production.py` with a site workflow, but must preserve the common cutoff and
merge only validated cases. Select MPI ranks, BLAS threads, and memory from the
actual node shape. Cluster-specific `sbatch`, partition, and MPI launch files
are intentionally not distributed because those contracts are not portable.
