# Direct UNK-to-Delta Projection

## Purpose

`pinning-unk-delta` reconstructs the smooth pseudo-Wannier functions from a
Wannier90 checkpoint and VASP `UNK*` files.  The current `compute` and
`compute-buffered` paths integrate one DFT-cell FFT grid and are retained as
implementation diagnostics.  They do **not** produce a production PAW pairing
operator: a finite-k Wannier function requires the full Born-von-Karman (BvK)
translation domain, and `UNK` omits the PAW one-centre contribution.

For each k point, the code reproduces Wannier90's scalar `plot_wannier`
contraction:

```text
A(k) = Uopt(k) U(k)
W(r) = (1 / Nk) sum_k exp(+2 pi i k.r) UNK(k,r) A(k)
```

It then evaluates, for every requested profile,

```text
C_ij     = integral w_i*(r) w_j(r) dr
Delta_ij = integral w_i*(r) Delta(r) w_j*(r) dr
```

The second expression is a symmetric pairing congruence.  It is not the
Hermitian operator projection `W^dagger Delta W`.

The localized checkpoint basis is already orthonormal.  For each k point,
`A(k)^dagger A(k) = I` up to Wannier90 numerical precision.  Do not infer a
new basis metric from an incomplete `UNK` integral and do not use Löwdin
normalization to compensate for a missing BvK domain or PAW augmentation.

The complete PAW representation is a smooth grid part plus atom-centred
projector/radial data.  Before a pairing matrix can enter BdG, its implementation
must evaluate

```text
Delta_AE = Delta_smooth,BvK
         + sum_atom P^dagger (D_AE[Delta] - D_PS[Delta]) P^*
```

in the same checkpoint gauge.  For the ordinary norm, the corresponding
formula is `S_AE = S_pseudo + P^dagger QION P`, which must recover the identity.

## Required Inputs

- A completed scalar Wannier90 checkpoint, normally `wannier90.chk`.
- Matching `UNK00001.1`, ..., `UNKnnnnn.1` files from the exact same VASP
  wavefunction object, band order, phase, and degenerate-subspace gauge used
  to generate the checkpoint's `amn/mmn/eig` files.  A repeated DAV step is a
  different provenance even when most eigenvalues are unchanged.
- For the included production PAW path, matching `PINCPR01` CPROJ plus
  POSCAR/POTCAR radial data exported in that same VASP invocation. Run
  `pinning-paw-delta-translation` over every BvK translation and finish with
  `pinning-paw-delta-reduce`; do not use the diagnostic reducer below as a
  substitute.
- A JSON profile file.  A no-vortex and vortex example is:

```json
{
  "profiles": [
    {
      "name": "no_vortex",
      "mode": "no_vortex",
      "delta0_ev": 0.0055,
      "impurity_center_xy_angstrom": [12.0, 12.0],
      "impurity_strength": 1.0,
      "impurity_length_angstrom": 3.9
    },
    {
      "name": "pinned_vortex",
      "mode": "vortex",
      "delta0_ev": 0.0055,
      "impurity_center_xy_angstrom": [12.0, 12.0],
      "impurity_strength": 1.0,
      "impurity_length_angstrom": 3.9,
      "vortex_center_xy_angstrom": [12.0, 12.0],
      "coherence_length_angstrom": 20.0
    }
  ]
}
```

Any number of profiles can be accumulated during the same UNK scan.

## Execution Modes

### Band-major buffered diagnostic

`compute-buffered` is the fastest diagnostic path when one node can hold the complete
Wannier grid.  It follows the physical layout of a scalar UNK file: retained
bands are read sequentially for one k point, one BLAS contraction produces all
Wannier functions, and the result is accumulated into the full `W(r,i)` array.
After all k points, the code integrates the overlap and all pairing profiles in
real-space blocks.

Use one process and threaded BLAS.  On a 64-core NUMA node:

```bash
export OPENBLAS_NUM_THREADS=32
export OMP_NUM_THREADS=32
export MKL_NUM_THREADS=32

srun --nodes=1 --ntasks=1 --cpus-per-task=64 --cpu-bind=cores \
  numactl --interleave=all \
  pinning-unk-delta compute-buffered \
  --checkpoint /path/to/wannier90.chk \
  --unk-dir /path/to/UNK_directory \
  --profiles profiles.json \
  --partial-dir results/partials \
  --io-backend pread \
  --matrix-workers 2 \
  --chunk-points 65536

pinning-unk-delta reduce \
  --partial-dir results/partials \
  --output-dir results/delta \
  --basis-gauge checkpoint \
  --allow-incomplete-pseudo-grid-diagnostic
```

Omit `--kpoint-indices` when comparing all checkpoint k points.  The reducer
fails closed unless the explicit diagnostic flag is present.  Even with all k
points, its summary sets `production_use_allowed: false` because the real-space
domain is one DFT cell and the PAW operator augmentation is absent.

`--matrix-workers` issues independent overlap/pairing products concurrently.
BLAS thread settings are process-wide, so the workers share that thread pool;
they do not each own a separate team.  Benchmark both values because concurrent
BLAS-call behavior and NUMA scaling depend on the library and node architecture.

The leading working set in bytes is approximately

```text
Ngrid * (Nincluded,max + 2 * Nwann) * sizeof(complex128)
```

plus coordinates and small matrices.  The exact estimate is recorded in each
partial's metadata.  Request full-node memory when this is a substantial
fraction of available RAM.

### Grid-sharded diagnostic fallback

`compute` reads `SLURM_PROCID` and `SLURM_NTASKS`, or explicit `--rank` and
`--world-size` values.  Rank `q` owns the balanced contiguous subrange

```text
[floor(N q / P), floor(N (q + 1) / P)).
```

Every partial contains its exact input fingerprints, grid range, profile hash,
matrix sums, phase anchor, timing, and thread environment.  `reduce` rejects
missing, duplicate, overlapping, or incompatible shards.

The algorithm communicates no Wannier grids between ranks.  Its total logical
UNK payload is one pass through the bands retained by `lwindow`, independent
of the number of Wannier functions.  Rank partial files scale as
`O(number_of_profiles * number_of_wannier^2)`.

This mode lowers memory per rank, but UNK is band-major while each rank asks
for a spatial slice from every band.  On storage where those offset reads are
expensive, increasing the rank count does not guarantee speedup.  Benchmark it
on the target filesystem before choosing it over `compute-buffered`.

## Basis Contract

The checkpoint matrices define the same complex Wannier gauge as
`wannier90_hr.dat`.  This is the default reducer output and is the correct
basis for combining `Delta` with that normal Hamiltonian.

Wannier90 applies an additional per-function phase only inside
`plot_wannier`, then writes `Re(W)` to XSF.  The command records those phase
anchors.  `--basis-gauge wannier90-plot-complex` applies the unitary phase
change, but the normal Hamiltonian must then receive the same transformation.
Taking only `Re(W)` is not a gauge transformation when the imaginary part is
nonzero, so it is deliberately not an implicit production mode.

With the explicit diagnostic override, raw and Löwdin-transformed matrices are
saved only to compare implementations.  They are labelled
`incomplete_pseudo_grid_diagnostic_only`.  Neither matrix may be combined with
`H0` for BdG: Löwdin changes the basis and cannot reconstruct omitted spatial
cells or PAW matrix elements.

For a spatially constant scalar pairing field, the checkpoint-gauge result is
`Delta0 * (integral W^T W)^*`, not generally `Delta0 * I`.  Identity follows
only when the orthonormal Wannier functions are represented in a real gauge.
The reported distance of this constant-profile congruence from identity is
therefore a gauge diagnostic, not an overlap-normalization acceptance test.

## Validation

Run the package tests:

```bash
pytest tests/test_unk_delta.py
```

They verify the binary checkpoint reader, UNK record layout, Wannier90 grid
permutation and phase, equality of one-rank and sharded matrix sums, and
equality of buffered and grid-sharded contractions.  They also verify that the
reducer rejects incomplete pseudo-grid operators by default.

Use the BvK overlap audit to distinguish checkpoint orthonormality from the
smooth pseudo-grid metric:

```bash
pinning-unk-delta validate-bvk-overlap \
  --checkpoint /path/to/wannier90.chk \
  --unk-dir /path/to/matching_UNK_directory \
  --output-dir results/bvk_overlap
```

`checkpoint_metric_overlap.npy` should be the identity.  The UNK-only overlap
need not be the identity for PAW data; it is not a valid reason to rotate the
Wannier basis.

When saved XSF values are available, an external pointwise check is:

```bash
pinning-unk-delta validate-xsf \
  --checkpoint /path/to/wannier90.chk \
  --unk-dir /path/to/UNK_directory \
  --xsf-values-npy /path/to/wannier_xsf_values_float32.npy \
  --wannier-indices 1-3 \
  --output-json results/xsf_validation.json
```

Agreement is limited by Wannier90's XSF text format, `6e13.5`.
