"""Generic point-defect vortex-pinning workflow primitives.

The package is intentionally material agnostic.  Material-specific DFT,
Wannier, and scheduler steps should adapt their outputs into the structures
and tight-binding models defined here.
"""

__version__ = "2.1.0"

from .bdg import (
    BdGFreeEnergy,
    PinningCycle,
    bdg_free_energy,
    build_bdg_hamiltonian,
    pinning_energy_cycle,
)
from .defects import DefectPatch, PatchAtom, build_defect_patch
from .gauge import (
    GaugeOptimizationResult,
    boundary_overlap_initial_unitary,
    optimize_boundary_gauge,
    transform_cross_overlap_defect_rows,
    transform_hamiltonian,
    transform_overlap,
    transform_pairing,
)
from .models import Orbital, TightBindingModel, make_atom_orbital_model, make_orbitals_for_atoms
from .production import (
    ChemicalPotentialResult,
    NormalEigensystem,
    OriginFreeEnergy,
    ProjectedFreeEnergy,
    common_projected_cutoff_ev,
    evaluate_projected_free_energy,
    project_pairing,
    solve_chemical_potential,
    solve_generalized_normal_eigensystem,
)
from .production_runner import run_production_workflow
from .stitching import FiniteBasis, FiniteHamiltonian, FiniteOverlap, build_finite_hamiltonian, build_finite_overlap
from .structures import CrystalStructure, PointDefect, apply_point_defect, build_supercell
from .workflow_runner import run_workflow

__all__ = [
    "__version__",
    "BdGFreeEnergy",
    "CrystalStructure",
    "DefectPatch",
    "FiniteBasis",
    "FiniteHamiltonian",
    "FiniteOverlap",
    "GaugeOptimizationResult",
    "ChemicalPotentialResult",
    "NormalEigensystem",
    "Orbital",
    "OriginFreeEnergy",
    "PatchAtom",
    "PinningCycle",
    "PointDefect",
    "ProjectedFreeEnergy",
    "TightBindingModel",
    "apply_point_defect",
    "bdg_free_energy",
    "build_bdg_hamiltonian",
    "build_defect_patch",
    "build_finite_hamiltonian",
    "build_finite_overlap",
    "build_supercell",
    "boundary_overlap_initial_unitary",
    "common_projected_cutoff_ev",
    "evaluate_projected_free_energy",
    "make_atom_orbital_model",
    "make_orbitals_for_atoms",
    "optimize_boundary_gauge",
    "pinning_energy_cycle",
    "project_pairing",
    "run_production_workflow",
    "run_workflow",
    "solve_chemical_potential",
    "solve_generalized_normal_eigensystem",
    "transform_cross_overlap_defect_rows",
    "transform_hamiltonian",
    "transform_overlap",
    "transform_pairing",
]
