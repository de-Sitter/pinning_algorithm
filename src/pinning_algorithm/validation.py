from __future__ import annotations

import numpy as np
from scipy import linalg


def hermitian_part(matrix: np.ndarray) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.complex128)
    return 0.5 * (array + array.conjugate().T)


def assert_square(matrix: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(matrix, dtype=np.complex128)
    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError(f"{name} must be square, got shape {array.shape}.")
    return array


def assert_hermitian(matrix: np.ndarray, name: str, *, atol: float = 1.0e-10) -> np.ndarray:
    array = assert_square(matrix, name)
    error = float(np.max(np.abs(array - array.conjugate().T))) if array.size else 0.0
    if error > atol:
        raise ValueError(f"{name} is not Hermitian; max error {error:.3e} > {atol:.3e}.")
    return array


def assert_positive_definite(matrix: np.ndarray, name: str, *, atol: float = 1.0e-12) -> np.ndarray:
    array = assert_hermitian(matrix, name)
    try:
        linalg.cholesky(array, lower=True, check_finite=True)
    except linalg.LinAlgError as exc:
        eigen_min = float(np.min(np.linalg.eigvalsh(array)))
        if eigen_min <= atol:
            raise ValueError(f"{name} is not positive definite; min eigenvalue {eigen_min:.3e}.") from exc
        raise
    return array

