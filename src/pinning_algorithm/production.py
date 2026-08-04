from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
from scipy import linalg
from scipy.optimize import brentq
from scipy.special import expit


REDUCED_SPIN_SINGLET_TRACE_CONVENTION = (
    "reduced spin-singlet one-block BdG: Omega_qp = -0.5 * Tr|H_BdG|"
)
CUTOFF_INCLUSION_TOLERANCE_EV = 1.0e-12


@dataclass(frozen=True)
class NormalEigensystem:
    eigenvalues_ev: np.ndarray
    eigenvectors: np.ndarray
    metric_orthonormality_max_abs: float
    residual_max_abs_ev: float


@dataclass(frozen=True)
class ChemicalPotentialResult:
    mu_ev: float
    target_occupied_per_spin: float
    occupation_check: float
    residual: float
    smearing_ev: float


@dataclass(frozen=True)
class SelectedSubspace:
    xi_ev: np.ndarray
    eigenvectors: np.ndarray
    source_indices: np.ndarray
    chemical_potential: ChemicalPotentialResult
    cutoff_ev: float

    @property
    def count(self) -> int:
        return int(self.xi_ev.size)


@dataclass(frozen=True)
class ProjectedFreeEnergy:
    eigenvalues_ev: np.ndarray
    trace_abs_ev: float
    quasiparticle_energy_ev: float
    counterterm_energy_ev: float
    total_free_energy_ev: float
    projected_pairing_frobenius_sq_ev2: float
    particle_hole_max_abs_ev: float
    pairing_symmetry_max_abs_ev: float
    selected_count: int
    cutoff_ev: float
    inv_g_ev_inv: float


@dataclass(frozen=True)
class OriginFreeEnergy:
    label: str
    vortex: ProjectedFreeEnergy
    no_vortex: ProjectedFreeEnergy
    chemical_potential: ChemicalPotentialResult

    @property
    def delta_quasiparticle_ev(self) -> float:
        return float(
            self.vortex.quasiparticle_energy_ev - self.no_vortex.quasiparticle_energy_ev
        )

    @property
    def delta_counterterm_ev(self) -> float:
        return float(
            self.vortex.counterterm_energy_ev - self.no_vortex.counterterm_energy_ev
        )

    @property
    def delta_total_ev(self) -> float:
        return float(self.vortex.total_free_energy_ev - self.no_vortex.total_free_energy_ev)


def _square_complex(matrix: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f"{name} must be square, got {value.shape}.")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains non-finite values.")
    return value


def _assert_hermitian(matrix: np.ndarray, name: str, tolerance: float) -> np.ndarray:
    value = _square_complex(matrix, name)
    error = float(np.max(np.abs(value - value.conjugate().T))) if value.size else 0.0
    if error > tolerance:
        raise ValueError(
            f"{name} is not Hermitian: max error={error:.6e}, tolerance={tolerance:.6e}."
        )
    return np.asarray(0.5 * (value + value.conjugate().T), dtype=np.complex128)


def _assert_symmetric(matrix: np.ndarray, name: str, tolerance: float) -> np.ndarray:
    value = _square_complex(matrix, name)
    error = float(np.max(np.abs(value - value.T))) if value.size else 0.0
    if error > tolerance:
        raise ValueError(
            f"{name} is not complex symmetric: max error={error:.6e}, "
            f"tolerance={tolerance:.6e}."
        )
    return np.asarray(0.5 * (value + value.T), dtype=np.complex128)


def solve_generalized_normal_eigensystem(
    hamiltonian_ev: np.ndarray,
    overlap: np.ndarray,
    *,
    hermiticity_tolerance: float = 1.0e-10,
    positive_metric_tolerance: float = 1.0e-10,
) -> NormalEigensystem:
    """Solve H C = S C E and audit C^dagger S C = I."""

    h0 = _assert_hermitian(hamiltonian_ev, "hamiltonian_ev", hermiticity_tolerance)
    metric = _assert_hermitian(overlap, "overlap", hermiticity_tolerance)
    if h0.shape != metric.shape:
        raise ValueError("hamiltonian_ev and overlap dimensions differ.")
    metric_eigenvalues = linalg.eigvalsh(metric, check_finite=False)
    minimum_metric = float(np.min(metric_eigenvalues))
    if minimum_metric <= positive_metric_tolerance:
        raise ValueError(
            "overlap is not safely positive definite: "
            f"minimum eigenvalue={minimum_metric:.6e}."
        )
    eigenvalues, eigenvectors = linalg.eigh(
        h0,
        metric,
        check_finite=False,
        driver="gvd",
    )
    identity = np.eye(eigenvalues.size, dtype=np.complex128)
    orthonormality = float(
        np.max(np.abs(eigenvectors.conjugate().T @ metric @ eigenvectors - identity))
    )
    residual = h0 @ eigenvectors - (metric @ eigenvectors) * eigenvalues[None, :]
    residual_max = float(np.max(np.abs(residual)))
    if orthonormality > 1.0e-8:
        raise RuntimeError(
            "Generalized eigensolver returned a non-orthonormal basis: "
            f"max error={orthonormality:.6e}."
        )
    return NormalEigensystem(
        eigenvalues_ev=np.asarray(eigenvalues, dtype=float),
        eigenvectors=np.asarray(eigenvectors, dtype=np.complex128),
        metric_orthonormality_max_abs=orthonormality,
        residual_max_abs_ev=residual_max,
    )


def solve_chemical_potential(
    eigenvalues_ev: np.ndarray,
    *,
    target_occupied_per_spin: float,
    smearing_ev: float = 1.0e-4,
) -> ChemicalPotentialResult:
    """Solve sum_i f_FD(epsilon_i - mu) = N_target."""

    eigenvalues = np.asarray(eigenvalues_ev, dtype=float).ravel()
    if eigenvalues.size == 0 or not np.all(np.isfinite(eigenvalues)):
        raise ValueError("eigenvalues_ev must contain finite values.")
    target = float(target_occupied_per_spin)
    sigma = float(smearing_ev)
    if not 0.0 < target < float(eigenvalues.size):
        raise ValueError(
            f"target_occupied_per_spin must lie in (0,{eigenvalues.size}), got {target}."
        )
    if sigma <= 0.0:
        raise ValueError("smearing_ev must be positive.")

    def occupation(mu: float) -> float:
        values = expit((float(mu) - eigenvalues) / sigma)
        return float(np.sum(values, dtype=np.longdouble))

    def residual(mu: float) -> float:
        return occupation(mu) - target

    width = max(1.0, 100.0 * sigma)
    lower = float(np.min(eigenvalues) - width)
    upper = float(np.max(eigenvalues) + width)
    mu = float(brentq(residual, lower, upper, xtol=1.0e-14, rtol=1.0e-14, maxiter=400))
    for _ in range(4):
        occupations = expit((mu - eigenvalues) / sigma)
        derivative = float(
            np.sum(occupations * (1.0 - occupations), dtype=np.longdouble) / sigma
        )
        if derivative == 0.0:
            break
        candidate = float(mu - residual(mu) / derivative)
        if candidate == mu:
            break
        mu = candidate
    candidates = (np.nextafter(mu, -np.inf), mu, np.nextafter(mu, np.inf))
    mu = float(min(candidates, key=lambda value: abs(residual(float(value)))))
    check = occupation(mu)
    return ChemicalPotentialResult(
        mu_ev=mu,
        target_occupied_per_spin=target,
        occupation_check=check,
        residual=float(check - target),
        smearing_ev=sigma,
    )


def target_count_extent_ev(
    eigenvalues_ev: np.ndarray,
    *,
    mu_ev: float,
    target_count: int,
) -> float:
    xi = np.asarray(eigenvalues_ev, dtype=float).ravel() - float(mu_ev)
    count = int(target_count)
    if not 1 <= count <= xi.size:
        raise ValueError(f"target_count must lie in [1,{xi.size}], got {count}.")
    return float(np.partition(np.abs(xi), count - 1)[count - 1])


def common_projected_cutoff_ev(
    eigenvalues_by_origin_ev: Mapping[str, np.ndarray],
    chemical_potentials_ev: Mapping[str, float],
    *,
    target_count: int,
) -> float:
    """Minimum target-count energy extent over every vortex origin."""

    if not eigenvalues_by_origin_ev:
        raise ValueError("At least one origin is required.")
    if set(eigenvalues_by_origin_ev) != set(chemical_potentials_ev):
        raise ValueError("Eigenvalue and chemical-potential origin labels differ.")
    extents = [
        target_count_extent_ev(
            eigenvalues,
            mu_ev=float(chemical_potentials_ev[label]),
            target_count=int(target_count),
        )
        for label, eigenvalues in eigenvalues_by_origin_ev.items()
    ]
    cutoff = float(min(extents))
    if cutoff <= 0.0:
        raise ValueError("The common projected cutoff must be positive.")
    return cutoff


def select_normal_subspace(
    eigensystem: NormalEigensystem,
    chemical_potential: ChemicalPotentialResult,
    *,
    cutoff_ev: float,
) -> SelectedSubspace:
    cutoff = float(cutoff_ev)
    if cutoff <= 0.0:
        raise ValueError("cutoff_ev must be positive.")
    xi = eigensystem.eigenvalues_ev - chemical_potential.mu_ev
    indices = np.flatnonzero(
        np.abs(xi) <= cutoff + CUTOFF_INCLUSION_TOLERANCE_EV
    )
    if indices.size == 0:
        raise ValueError("The requested cutoff selects no normal states.")
    order = indices[np.argsort(np.abs(xi[indices]), kind="stable")]
    return SelectedSubspace(
        xi_ev=np.asarray(xi[order], dtype=float),
        eigenvectors=np.asarray(eigensystem.eigenvectors[:, order], dtype=np.complex128),
        source_indices=np.asarray(order, dtype=int),
        chemical_potential=chemical_potential,
        cutoff_ev=cutoff,
    )


def project_pairing(
    pairing_ev: np.ndarray,
    selected_eigenvectors: np.ndarray,
    *,
    symmetry_tolerance_ev: float = 1.0e-9,
) -> np.ndarray:
    """Project Delta as C^dagger Delta C* in the S-orthonormal normal basis."""

    pairing = _assert_symmetric(pairing_ev, "pairing_ev", symmetry_tolerance_ev)
    vectors = np.asarray(selected_eigenvectors, dtype=np.complex128)
    if vectors.ndim != 2 or vectors.shape[0] != pairing.shape[0]:
        raise ValueError("selected_eigenvectors and pairing dimensions differ.")
    projected = vectors.conjugate().T @ pairing @ vectors.conjugate()
    symmetry_error = float(np.max(np.abs(projected - projected.T)))
    if symmetry_error > max(1.0e-10, 10.0 * symmetry_tolerance_ev):
        raise RuntimeError(
            "Projected pairing lost complex symmetry: "
            f"max error={symmetry_error:.6e} eV."
        )
    return np.asarray(0.5 * (projected + projected.T), dtype=np.complex128)


def build_projected_bdg(xi_ev: np.ndarray, projected_pairing_ev: np.ndarray) -> np.ndarray:
    xi = np.asarray(xi_ev, dtype=float).ravel()
    delta = _square_complex(projected_pairing_ev, "projected_pairing_ev")
    if delta.shape != (xi.size, xi.size):
        raise ValueError("xi_ev and projected_pairing_ev dimensions differ.")
    normal = np.diag(xi.astype(np.complex128))
    upper = np.concatenate([normal, delta], axis=1)
    lower = np.concatenate([delta.conjugate().T, -normal.conjugate()], axis=1)
    bdg = np.concatenate([upper, lower], axis=0)
    return np.asarray(0.5 * (bdg + bdg.conjugate().T), dtype=np.complex128)


def quasiparticle_energy_from_eigenvalues_ev(eigenvalues_ev: np.ndarray) -> float:
    eigenvalues = np.asarray(eigenvalues_ev, dtype=float).ravel()
    return float(-0.5 * np.sum(np.abs(eigenvalues), dtype=np.longdouble))


def inv_g_from_clean_spectrum(
    clean_eigenvalues_ev: np.ndarray,
    *,
    mu_ev: float,
    delta0_ev: float,
    cutoff_ev: float,
    normalization: float | None = None,
) -> float:
    """Evaluate the zero-temperature BCS gap kernel at a physical cutoff."""

    values = np.asarray(clean_eigenvalues_ev, dtype=float).ravel()
    delta0 = float(delta0_ev)
    cutoff = float(cutoff_ev)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("clean_eigenvalues_ev must contain finite values.")
    if delta0 <= 0.0 or cutoff <= 0.0:
        raise ValueError("delta0_ev and cutoff_ev must be positive.")
    norm = float(values.size if normalization is None else normalization)
    if norm <= 0.0:
        raise ValueError("normalization must be positive.")
    abs_xi = np.abs(values - float(mu_ev))
    selected = abs_xi <= cutoff + CUTOFF_INCLUSION_TOLERANCE_EV
    if not np.any(selected):
        raise ValueError("No clean states lie inside the coupling cutoff.")
    kernel = 1.0 / (2.0 * np.sqrt(abs_xi[selected] ** 2 + delta0**2))
    return float(np.sum(kernel, dtype=np.longdouble) / norm)


def evaluate_projected_free_energy(
    selected_subspace: SelectedSubspace,
    pairing_ev: np.ndarray,
    *,
    inv_g_ev_inv: float,
    save_eigenvalues: bool = True,
    symmetry_tolerance_ev: float = 1.0e-9,
) -> ProjectedFreeEnergy:
    """Evaluate exact projected BdG QP energy plus inv_g ||Delta_p||_F^2."""

    inv_g = float(inv_g_ev_inv)
    if inv_g < 0.0 or not np.isfinite(inv_g):
        raise ValueError("inv_g_ev_inv must be finite and non-negative.")
    projected_pairing = project_pairing(
        pairing_ev,
        selected_subspace.eigenvectors,
        symmetry_tolerance_ev=symmetry_tolerance_ev,
    )
    symmetry_error = float(np.max(np.abs(projected_pairing - projected_pairing.T)))
    bdg = build_projected_bdg(selected_subspace.xi_ev, projected_pairing)
    eigenvalues = linalg.eigvalsh(bdg, check_finite=False)
    particle_hole_error = float(np.max(np.abs(eigenvalues + eigenvalues[::-1])))
    trace_abs = float(np.sum(np.abs(eigenvalues), dtype=np.longdouble))
    quasiparticle = float(-0.5 * trace_abs)
    pairing_norm_sq = float(np.vdot(projected_pairing, projected_pairing).real)
    counterterm = float(inv_g * pairing_norm_sq)
    return ProjectedFreeEnergy(
        eigenvalues_ev=np.asarray(eigenvalues if save_eigenvalues else [], dtype=float),
        trace_abs_ev=trace_abs,
        quasiparticle_energy_ev=quasiparticle,
        counterterm_energy_ev=counterterm,
        total_free_energy_ev=float(quasiparticle + counterterm),
        projected_pairing_frobenius_sq_ev2=pairing_norm_sq,
        particle_hole_max_abs_ev=particle_hole_error,
        pairing_symmetry_max_abs_ev=symmetry_error,
        selected_count=selected_subspace.count,
        cutoff_ev=selected_subspace.cutoff_ev,
        inv_g_ev_inv=inv_g,
    )


def evaluate_origin(
    *,
    label: str,
    eigensystem: NormalEigensystem,
    chemical_potential: ChemicalPotentialResult,
    cutoff_ev: float,
    vortex_pairing_ev: np.ndarray,
    no_vortex_pairing_ev: np.ndarray,
    inv_g_ev_inv: float,
    save_eigenvalues: bool = True,
) -> OriginFreeEnergy:
    selected = select_normal_subspace(
        eigensystem,
        chemical_potential,
        cutoff_ev=float(cutoff_ev),
    )
    vortex = evaluate_projected_free_energy(
        selected,
        vortex_pairing_ev,
        inv_g_ev_inv=float(inv_g_ev_inv),
        save_eigenvalues=save_eigenvalues,
    )
    no_vortex = evaluate_projected_free_energy(
        selected,
        no_vortex_pairing_ev,
        inv_g_ev_inv=float(inv_g_ev_inv),
        save_eigenvalues=save_eigenvalues,
    )
    return OriginFreeEnergy(
        label=str(label),
        vortex=vortex,
        no_vortex=no_vortex,
        chemical_potential=chemical_potential,
    )


def pinning_components_ev(
    origins: Mapping[str, OriginFreeEnergy],
    *,
    pinned_label: str,
    reference_label: str,
) -> dict[str, float]:
    if pinned_label not in origins or reference_label not in origins:
        raise ValueError("Pinned or reference origin is absent.")
    pinned = origins[pinned_label]
    reference = origins[reference_label]
    qp = float(pinned.delta_quasiparticle_ev - reference.delta_quasiparticle_ev)
    counterterm = float(pinned.delta_counterterm_ev - reference.delta_counterterm_ev)
    return {
        "quasiparticle_ev": qp,
        "counterterm_ev": counterterm,
        "total_ev": float(qp + counterterm),
    }


def validate_same_selected_cutoff(
    origins: Sequence[OriginFreeEnergy],
    *,
    tolerance_ev: float = 1.0e-12,
) -> None:
    if not origins:
        raise ValueError("origins must not be empty.")
    cutoffs = np.asarray([origin.vortex.cutoff_ev for origin in origins], dtype=float)
    if float(np.max(cutoffs) - np.min(cutoffs)) > tolerance_ev:
        raise ValueError("Origins do not use one common physical cutoff.")
    for origin in origins:
        if origin.vortex.selected_count != origin.no_vortex.selected_count:
            raise ValueError(f"{origin.label} uses different vortex/no-vortex subspaces.")
