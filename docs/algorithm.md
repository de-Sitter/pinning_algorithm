# Algorithm

The clean and defective supercells are independent first-principles
calculations. Their localized Wannier functions do not have to span identical
subspaces. The required clean-defect inner product is defined in the common PAW
Bloch Hilbert space and then projected as

```text
S_dc(k) = U_defect(k)^dagger M_dc(k) U_clean(k).
```

This cross metric is assembled with the clean and defect blocks into the
finite-box overlap `S`. The normal states follow from

```text
H0 C = S C epsilon,        C^dagger S C = I.
```

## Final Defect Gauge

Starting from orthonormal localized Wannier functions, one dense unitary `Q`
is optimized over the defect patch. Its objective is only

```text
sum_R || [Q^dagger H_defect(R) Q - H_clean,host(R)]_boundary ||_F^2.
```

There is no overlap or locality regularizer. The same fixed `Q` is used for
every vortex position and for vortex/no-vortex configurations. For
`W_final = W_local Q`, the operators transform as

```text
H_final       = Q^dagger H_local Q
S_dc,final    = Q^dagger S_dc,local
Delta_final   = Q^dagger Delta_local Q*.
```

`Delta` uses a congruence, not a similarity transform, because it couples two
creation/annihilation sectors in the singlet pairing convention.

The deterministic production initialization first takes the column polar
isometry of the co-located boundary `S_dc` block, then aligns the core columns
inside its orthogonal complement. This overlap is an initialization only: it
does not enter the mismatch objective, and its exact input and output hashes
are recorded in `gauge_summary.json`.

## PAW Pairing

In the original localized orthonormal basis,

```text
Delta_ij = integral w_i*(r) Delta(r) w_j*(r) dr.
```

The smooth contribution is accumulated over every BvK translation represented
by the Wannier k mesh. The PAW one-centre correction adds the all-electron minus
pseudo partial-wave operator at each atom. No XSF real-part projection and no
Loewdin normalization are used. Translation reduction must recover the identity
Wannier overlap within tolerance before the pairing matrices are accepted.

The current production approximation uses this dense PAW matrix in the defect
patch, a diagonal local field in the clean exterior, and zero real-space
defect-clean cross pairing.

## Projected Free Energy

For each origin, the chemical potential solves the projected per-spin
occupation with a small Fermi-Dirac smearing. A target number of states is
ranked by `|epsilon - mu|`. The common physical cutoff is the minimum of the
target-count extents over all origins, so every subtraction uses one `Ec`.

With the selected normal eigenvectors `C_Ec`,

```text
xi       = epsilon - mu
Delta_p  = C_Ec^dagger Delta C_Ec*

H_BdG = [ diag(xi)       Delta_p       ]
        [ Delta_p^dagger -diag(xi)*    ].
```

At zero temperature the reduced spin-singlet one-block free energy is

```text
F = -0.5 Tr|H_BdG| + inv_g(Ec) ||Delta_p||_F^2.
```

`inv_g(Ec)` is evaluated from the clean BCS gap kernel with the same chemical
potential, gap scale, and physical cutoff.

For each defect-vortex separation `R`, define the insertion cost
`DeltaF(R) = F_vortex(R) - F_no-vortex(R)`. The reported binding energy and
local finite-difference force use

```text
U_pin       = DeltaF(pinned) - DeltaF(reference)
f_point     = |DeltaF(pinned) - DeltaF(near)| / distance
f_per_len   = f_point / c_axis_length.
```
