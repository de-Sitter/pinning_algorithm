# Five-system CSV export specification

## Scope

This package is the plot-facing CSV export for the five lambda=0 mainline
systems: FeSe Fe vacancy, FeSe Se vacancy, FeSe Cu substitution, FeTe Fe
vacancy, and FeTe Te vacancy. Numerical data are exported directly from the
validated CSV/NPZ/JSON source products; the earlier Markdown table is not an
input.

Schema version: `main5_lambda0_csv_v1`.

## File format

- Encoding: UTF-8.
- Delimiter: comma.
- Line ending: LF.
- Header: exactly one header row; no index column.
- Numeric format: decimal point with the shortest round-trip representation.
- Missing value token: `NA`; empty cells, `NaN`, and infinities are forbidden.
- Units are encoded in column names (`eV`, `meV`, `N_per_m`, `states_per_eV`).
- Row order is deterministic and must not be changed in a release artifact.

## Directory contract

- `dos/<system>_four_case_legacy_symmetric_nambu_dos.csv`: one file per
  system, 2,001 rows over -1 to 1 eV in 1 meV steps.
- `cutoff/<system>_cutoff_qp_ct_upin_curves_to_1eV.csv`: one plot-ready file
  per system, 21 rows ordered by cutoff energy.
- `cutoff/<system>_cutoff_selection_audit_to_1eV.csv`: selected-state counts,
  cutoff provenance, and the source summary for the same 21 rows.
- `impurity_gap_suppression/main5_impurity_gap_suppression.csv`: ten rows,
  ordered by system and then production / `s_a(r)=1`.
- `impurity_gap_suppression/main5_impurity_gap_suppression_change.csv`: five
  signed `s_a(r)=1 minus production` rows.
- `validation_summary.csv`: compact source-validation metrics.
- `source_provenance.csv`: portable source identifiers and SHA-256 digests.
- `manifest.csv`: exported CSV inventory, row/column counts, and SHA-256.
- `final_checksums.sha256`: checksums for every packaged file except itself.

## Stable plotting interfaces

The DOS header is byte-for-byte identical to the latest symmetric paper DOS
export:

```text
energy_eV,energy_meV,R3_origin_3_3_vortex_symmetrized_Nambu_DOS_states_per_eV,Rref_origin_1_1_vortex_symmetrized_Nambu_DOS_states_per_eV,R3_origin_3_3_no_vortex_symmetrized_Nambu_DOS_states_per_eV,Rref_origin_1_1_no_vortex_symmetrized_Nambu_DOS_states_per_eV
```

The cutoff header is byte-for-byte identical to the latest Fig. 3a
QP/counterterm/total plotting file:

```text
E_cutoff_eV,target_count,U_qp_meV,U_cond_meV,U_ct_meV,U_pin_meV,DeltaOmega_qp_v_minus_n_pin_origin_3_3_meV,DeltaOmega_qp_v_minus_n_ref_origin_1_1_meV,DeltaE_ct_v_minus_n_pin_origin_3_3_meV,DeltaE_ct_v_minus_n_ref_origin_1_1_meV,DeltaF_v_minus_n_pin_origin_3_3_meV,DeltaF_v_minus_n_ref_origin_1_1_meV,curve_definition,coverage_note,source_summary_json
```

The suppression-control header follows the established parameter-scan rule:
`System`, the varied parameter, `U_pin_meV`, and `f_p_loc_N_per_m` are the
leading columns:

```text
System,s_a_mode,U_pin_meV,f_p_loc_N_per_m,U_pin_qp_meV,U_pin_ct_meV,U33_22_qp_meV,U33_22_ct_meV,U33_22_total_meV,impurity_strength,U_pin_definition,force_definition,source_summary_json
```

Existing columns must not be renamed, reordered, or redefined. New audit
fields belong in a companion CSV or require a schema-version increment.

All `source_path` and `source_summary_json` values are workspace-relative
provenance identifiers. They document the validated source hierarchy without
requiring or exposing the original cluster filesystem. The corresponding
large or license-restricted source artifacts are not part of this archive.

## Physical definitions

- `R` or `pin` means `origin_3_3`; `Rref` or `ref` means `origin_1_1`.
- `U_pin_meV` is U33-11: the vortex-minus-no-vortex free-energy response at
  `origin_3_3` minus that at `origin_1_1`.
- `U_pin_meV = U_qp_meV + U_ct_meV`.
- `U_cond_meV` is retained only as an exact legacy alias of `U_ct_meV`.
- `f_p_loc_N_per_m` is the magnitude of the local U33-22 finite-difference
  slope divided by the physical c-axis length.
- DOS values are the explicitly symmetrized, unweighted full-BdG Nambu
  state-count DOS. They are not electron-projected tunnelling DOS or STM LDOS.
- In cutoff audit files, `target_count=5200` identifies the authoritative
  target-5200 row. Fixed physical-cutoff rows use `target_count=NA`.
- `selected_count_R` and `selected_count_Rref` are actual selected-state
  counts and can differ from the nominal target.
- `production_impurity_suppressed` uses the production local suppression
  profile; `s_a_equals_1` disables the impurity-induced gap suppression.

## Validation requirements

An export is valid only when all conditions hold:

1. Every source validation reports `status=passed` and
   `production_use_allowed=true`.
2. DOS has 2,001 rows per system and is exactly symmetric about zero energy.
3. Cutoff tables have 21 rows per system and replay all source values exactly.
4. `U_pin = U_qp + U_ct` and `U_cond = U_ct` hold exactly as exported.
5. Suppression tables replay all U33-11, U33-22, and line-force components.
6. All package checksums pass and no unlisted CSV is present.
7. The independent validator reports zero maximum absolute replay error.
