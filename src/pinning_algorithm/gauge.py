from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np


Translation = tuple[int, int, int]


@dataclass(frozen=True)
class GaugeOptimizationResult:
    """Result of the boundary-Hamiltonian unitary gauge optimization."""

    unitary: np.ndarray
    objective_before_ev2: float
    objective_after_ev2: float
    iterations: int
    converged: bool
    stopped_reason: str
    history: tuple[dict[str, float | int | str], ...]

    @property
    def mismatch_before_ev(self) -> float:
        return float(np.sqrt(self.objective_before_ev2))

    @property
    def mismatch_after_ev(self) -> float:
        return float(np.sqrt(self.objective_after_ev2))


def _square_complex(matrix: np.ndarray, name: str) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError(f"{name} must be a square matrix, got {value.shape}.")
    if not np.all(np.isfinite(value)):
        raise ValueError(f"{name} contains non-finite values.")
    return value


def _ordered_hoppings(
    defect_hoppings: Mapping[Translation, np.ndarray],
    clean_host_hoppings: Mapping[Translation, np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], tuple[Translation, ...]]:
    translations = tuple(sorted(set(defect_hoppings) | set(clean_host_hoppings)))
    if not translations:
        raise ValueError("At least one hopping block is required.")

    first = next(iter(defect_hoppings.values()), None)
    if first is None:
        first = next(iter(clean_host_hoppings.values()))
    dimension = _square_complex(np.asarray(first), "hopping block").shape[0]
    zeros = np.zeros((dimension, dimension), dtype=np.complex128)
    defect: list[np.ndarray] = []
    clean: list[np.ndarray] = []
    for translation in translations:
        defect_block = _square_complex(
            np.asarray(defect_hoppings.get(translation, zeros)),
            f"defect_hoppings[{translation}]",
        )
        clean_block = _square_complex(
            np.asarray(clean_host_hoppings.get(translation, zeros)),
            f"clean_host_hoppings[{translation}]",
        )
        if defect_block.shape != (dimension, dimension) or clean_block.shape != (
            dimension,
            dimension,
        ):
            raise ValueError("All clean and defect hopping blocks must have one dimension.")
        defect.append(defect_block)
        clean.append(clean_block)
    return defect, clean, translations


def _boundary_indices(indices: Sequence[int], dimension: int) -> np.ndarray:
    boundary = np.asarray(indices, dtype=int)
    if boundary.ndim != 1 or boundary.size == 0:
        raise ValueError("boundary_indices must be a non-empty one-dimensional sequence.")
    if np.any(boundary < 0) or np.any(boundary >= dimension):
        raise ValueError("boundary_indices contains an out-of-range index.")
    if np.unique(boundary).size != boundary.size:
        raise ValueError("boundary_indices must not contain duplicates.")
    return boundary


def unitary_error(unitary: np.ndarray) -> float:
    q = _square_complex(unitary, "unitary")
    identity = np.eye(q.shape[0], dtype=np.complex128)
    return float(np.max(np.abs(q.conjugate().T @ q - identity)))


def polar_unitary(matrix: np.ndarray, *, singular_value_tolerance: float = 1.0e-12) -> np.ndarray:
    """Return the closest square unitary from an SVD polar decomposition."""

    value = _square_complex(matrix, "matrix")
    left, singular_values, right_h = np.linalg.svd(value, full_matrices=False)
    if singular_values.size == 0 or float(np.min(singular_values)) <= float(
        singular_value_tolerance
    ):
        raise ValueError(
            "The polar factor is not unique because the input is rank deficient: "
            f"minimum singular value={float(np.min(singular_values)):.6e}."
        )
    return np.asarray(left @ right_h, dtype=np.complex128)


def _column_polar_isometry(
    matrix: np.ndarray,
    *,
    singular_value_tolerance: float,
    name: str,
) -> np.ndarray:
    value = np.asarray(matrix, dtype=np.complex128)
    if value.ndim != 2 or value.shape[0] < value.shape[1] or value.shape[1] == 0:
        raise ValueError(
            f"{name} must be a non-empty tall or square matrix, got {value.shape}."
        )
    left, singular_values, right_h = np.linalg.svd(value, full_matrices=False)
    if float(np.min(singular_values)) <= float(singular_value_tolerance):
        raise ValueError(
            f"{name} is rank deficient: minimum singular value="
            f"{float(np.min(singular_values)):.6e}."
        )
    return np.asarray(left @ right_h, dtype=np.complex128)


def boundary_overlap_initial_unitary(
    host_cross_overlap: np.ndarray,
    *,
    boundary_indices: Sequence[int],
    singular_value_tolerance: float = 1.0e-12,
) -> np.ndarray:
    """Build the parameter-free boundary/core polar initialization.

    ``host_cross_overlap`` is the square co-located defect-to-matched-clean
    overlap in clean-host column order. Boundary columns are aligned first;
    the remaining columns are aligned in their orthogonal complement. The
    overlap affects only the optimizer initialization and is not part of the
    mismatch objective.
    """

    overlap = _square_complex(host_cross_overlap, "host_cross_overlap")
    if singular_value_tolerance <= 0.0:
        raise ValueError("singular_value_tolerance must be positive.")
    dimension = overlap.shape[0]
    boundary = _boundary_indices(boundary_indices, dimension)
    boundary_set = set(int(value) for value in boundary)
    core = np.asarray(
        [index for index in range(dimension) if index not in boundary_set],
        dtype=int,
    )
    q = np.empty((dimension, dimension), dtype=np.complex128)
    q_boundary = _column_polar_isometry(
        overlap[:, boundary],
        singular_value_tolerance=singular_value_tolerance,
        name="boundary host overlap",
    )
    q[:, boundary] = q_boundary
    if core.size:
        complement = np.eye(dimension, dtype=np.complex128) - (
            q_boundary @ q_boundary.conjugate().T
        )
        q[:, core] = _column_polar_isometry(
            complement @ overlap[:, core],
            singular_value_tolerance=singular_value_tolerance,
            name="projected core host overlap",
        )
    error = unitary_error(q)
    if error > 1.0e-8:
        raise RuntimeError(
            "Boundary/core polar initialization is not unitary: "
            f"max error={error:.6e}."
        )
    return q


def boundary_hamiltonian_mismatch(
    unitary: np.ndarray,
    *,
    defect_hoppings: Mapping[Translation, np.ndarray],
    clean_host_hoppings: Mapping[Translation, np.ndarray],
    boundary_indices: Sequence[int],
) -> float:
    """Squared boundary mismatch summed over all real-space hopping blocks.

    The defect basis is ``W_new = W_local Q``.  For each translation the
    objective compares the boundary rows of ``Q^dagger H_defect(R) Q`` with
    the corresponding clean-host rows.  No overlap or locality regularizer is
    present in this definition.
    """

    q = _square_complex(unitary, "unitary")
    if unitary_error(q) > 1.0e-8:
        raise ValueError("unitary is not unitary within 1e-8.")
    defect, clean, _ = _ordered_hoppings(defect_hoppings, clean_host_hoppings)
    if q.shape != defect[0].shape:
        raise ValueError("unitary and hopping dimensions differ.")
    boundary = _boundary_indices(boundary_indices, q.shape[0])
    q_boundary = q[:, boundary]
    objective = 0.0
    for defect_h, clean_h in zip(defect, clean):
        error = q_boundary.conjugate().T @ defect_h @ q - clean_h[boundary, :]
        objective += float(np.vdot(error, error).real)
    return objective


def _objective_gradient(
    q: np.ndarray,
    *,
    defect_hops: list[np.ndarray],
    clean_hops: list[np.ndarray],
    boundary: np.ndarray,
) -> tuple[float, np.ndarray]:
    q_boundary = q[:, boundary]
    gradient = np.zeros_like(q)
    objective = 0.0
    for defect_h, clean_h in zip(defect_hops, clean_hops):
        defect_q = defect_h @ q
        error = q_boundary.conjugate().T @ defect_q - clean_h[boundary, :]
        objective += float(np.vdot(error, error).real)
        gradient[:, boundary] += 2.0 * defect_q @ error.conjugate().T
        gradient += 2.0 * defect_h.conjugate().T @ (q_boundary @ error)
    return objective, gradient


def _cayley_descent_step(q: np.ndarray, tangent: np.ndarray, step: float) -> np.ndarray:
    identity = np.eye(q.shape[0], dtype=np.complex128)
    left = identity + 0.5 * float(step) * tangent
    right = identity - 0.5 * float(step) * tangent
    return np.asarray(q @ np.linalg.solve(left, right), dtype=np.complex128)


def optimize_boundary_gauge(
    *,
    defect_hoppings: Mapping[Translation, np.ndarray],
    clean_host_hoppings: Mapping[Translation, np.ndarray],
    boundary_indices: Sequence[int],
    initial_unitary: np.ndarray | None = None,
    max_iterations: int = 200,
    gradient_tolerance: float = 1.0e-10,
    relative_tolerance: float = 1.0e-12,
) -> GaugeOptimizationResult:
    """Minimize only the boundary Hamiltonian mismatch over a dense unitary Q."""

    if max_iterations < 0:
        raise ValueError("max_iterations must be non-negative.")
    if gradient_tolerance <= 0.0 or relative_tolerance <= 0.0:
        raise ValueError("Optimization tolerances must be positive.")
    defect, clean, _ = _ordered_hoppings(defect_hoppings, clean_host_hoppings)
    dimension = defect[0].shape[0]
    boundary = _boundary_indices(boundary_indices, dimension)
    if initial_unitary is None:
        q = np.eye(dimension, dtype=np.complex128)
    else:
        q = _square_complex(initial_unitary, "initial_unitary").copy()
        if q.shape != (dimension, dimension):
            raise ValueError("initial_unitary and hopping dimensions differ.")
        error = unitary_error(q)
        if error > 1.0e-8:
            raise ValueError(f"initial_unitary is not unitary: max error={error:.6e}.")

    objective_before, _ = _objective_gradient(
        q, defect_hops=defect, clean_hops=clean, boundary=boundary
    )
    history: list[dict[str, float | int | str]] = []
    step_hint = 1.0
    converged = False
    stopped_reason = "maximum_iterations"
    previous_objective: float | None = None

    for iteration in range(max_iterations + 1):
        objective, gradient = _objective_gradient(
            q, defect_hops=defect, clean_hops=clean, boundary=boundary
        )
        tangent = 0.5 * (q.conjugate().T @ gradient - gradient.conjugate().T @ q)
        tangent_norm = float(np.linalg.norm(tangent))
        row: dict[str, float | int | str] = {
            "iteration": iteration,
            "objective_ev2": objective,
            "mismatch_frobenius_ev": float(np.sqrt(objective)),
            "tangent_gradient_frobenius": tangent_norm,
            "unitarity_max_abs": unitary_error(q),
        }
        history.append(row)

        if tangent_norm <= gradient_tolerance:
            converged = True
            stopped_reason = "gradient_converged"
            row["stopped_reason"] = stopped_reason
            break
        if previous_objective is not None:
            relative_change = (previous_objective - objective) / max(
                abs(previous_objective), 1.0e-30
            )
            if 0.0 <= relative_change <= relative_tolerance:
                converged = True
                stopped_reason = "relative_objective_converged"
                row["stopped_reason"] = stopped_reason
                break
        if iteration == max_iterations:
            row["stopped_reason"] = stopped_reason
            break

        step = min(step_hint, 0.5 / max(tangent_norm, 1.0e-30))
        accepted = False
        for backtrack in range(16):
            candidate = _cayley_descent_step(q, tangent, step)
            candidate_objective, _ = _objective_gradient(
                candidate, defect_hops=defect, clean_hops=clean, boundary=boundary
            )
            if candidate_objective < objective - 1.0e-4 * step * tangent_norm**2:
                q = candidate
                step_hint = min(2.0 * step, 10.0)
                row["accepted_step"] = step
                row["backtracks"] = backtrack
                row["next_objective_ev2"] = candidate_objective
                accepted = True
                break
            step *= 0.5
        if not accepted:
            stopped_reason = "line_search_failed"
            row["stopped_reason"] = stopped_reason
            break
        previous_objective = objective

    objective_after, _ = _objective_gradient(
        q, defect_hops=defect, clean_hops=clean, boundary=boundary
    )
    if unitary_error(q) > 1.0e-8:
        raise RuntimeError("Gauge optimization lost unitarity.")
    if objective_after > objective_before + 1.0e-12 * max(1.0, objective_before):
        raise RuntimeError("Gauge optimization increased the boundary mismatch.")
    return GaugeOptimizationResult(
        unitary=q,
        objective_before_ev2=objective_before,
        objective_after_ev2=objective_after,
        iterations=len(history) - 1,
        converged=converged,
        stopped_reason=stopped_reason,
        history=tuple(history),
    )


def transform_hamiltonian(matrix: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Transform H as Q^dagger H Q for ``W_new = W_old Q``."""

    value = _square_complex(matrix, "matrix")
    q = _square_complex(unitary, "unitary")
    if value.shape != q.shape:
        raise ValueError("matrix and unitary dimensions differ.")
    return np.asarray(q.conjugate().T @ value @ q, dtype=np.complex128)


def transform_overlap(matrix: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Transform a square metric as Q^dagger S Q."""

    return transform_hamiltonian(matrix, unitary)


def transform_cross_overlap_defect_rows(matrix: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Transform S_dc when Q acts only on its defect (row) basis."""

    value = np.asarray(matrix, dtype=np.complex128)
    q = _square_complex(unitary, "unitary")
    if value.ndim != 2 or value.shape[0] != q.shape[0]:
        raise ValueError("Cross overlap row dimension and unitary dimension differ.")
    return np.asarray(q.conjugate().T @ value, dtype=np.complex128)


def transform_pairing(matrix: np.ndarray, unitary: np.ndarray) -> np.ndarray:
    """Transform singlet pairing as Q^dagger Delta Q* for ``W_new=W_old Q``."""

    value = _square_complex(matrix, "pairing")
    q = _square_complex(unitary, "unitary")
    if value.shape != q.shape:
        raise ValueError("pairing and unitary dimensions differ.")
    return np.asarray(q.conjugate().T @ value @ q.conjugate(), dtype=np.complex128)
