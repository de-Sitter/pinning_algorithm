# Algorithm Notes

This release exposes the material-independent part of the vortex-pinning
workflow.  The external DFT code is responsible for producing clean and defect
Wannier Hamiltonians and, when needed, PAW-corrected cross-overlap blocks.

The core data flow is:

1. Describe the clean local structure and the point-defect structure.
2. Convert clean and defect Wannier outputs into labelled tight-binding models
   using POSCAR/CONTCAR plus Wannier90 `*_hr.dat` and `*_centres.xyz`.
3. Classify the defect patch into matched atoms, substitutions, missing clean
   atoms, and extra interstitial atoms.
4. Stitch a finite normal-state Hamiltonian from the clean background and the
   defect patch.
5. Build the generalized overlap matrix.  Identity is the default; PAW
   cross-overlap blocks can be installed around the defect patch.
6. Build vortex and no-vortex pairing matrices in the same finite basis.
7. Solve the BdG spectrum and evaluate `-0.5 * Tr|H_BdG| + E_cond`.
8. Form the four-configuration thermodynamic cycle:
   `U_pin = (Fv - Fn)_pinned - (Fv - Fn)_reference`.

The patch representation supports vacancies, substitutions, interstitials, and
changed orbital counts.  The finite builder keeps clean boundary hoppings when
the matched patch atom has the same number of orbitals as the clean atom.  For
changed orbital counts, production workflows should provide explicit
defect-clean boundary metric/Hamiltonian information from the first-principles
export path.

The command-line driver is `pinning-workflow run config.yaml --output results/`.
It is complete for directory validation, finite-H0 assembly, overlap assembly
from either identity or supplied blocks, BdG free-energy evaluation, pinning
energy, and local-force postprocessing.  Strict paper-level generalized-S
physics requires PAW-corrected `S_dc` blocks; ordinary Wannier90 `hr.dat` files
alone do not contain that information.
