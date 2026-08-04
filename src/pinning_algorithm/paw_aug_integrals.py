from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from .paw_potcar_radial import PawRadialDataset


PartialWaveKind = Literal["ae", "ps", "delta"]


class PawAugmentationIntegralError(ValueError):
    pass


@dataclass(frozen=True)
class LmSlot:
    slot: int
    channel: int
    l: int
    m_index: int

    def summary(self) -> dict[str, int]:
        return {
            "slot": int(self.slot),
            "channel": int(self.channel),
            "l": int(self.l),
            "m_index": int(self.m_index),
        }


@dataclass(frozen=True)
class AngularQuadrature:
    directions: np.ndarray
    weights: np.ndarray

    def summary(self) -> dict[str, float | int | list[int]]:
        return {
            "directions_shape": [int(x) for x in self.directions.shape],
            "weights_shape": [int(x) for x in self.weights.shape],
            "weight_sum": float(np.sum(self.weights)),
        }


def lm_slot_metadata(projector_l: np.ndarray) -> tuple[LmSlot, ...]:
    slots: list[LmSlot] = []
    slot = 0
    for channel, l_value in enumerate(np.asarray(projector_l, dtype=int)):
        if int(l_value) < 0:
            raise PawAugmentationIntegralError(f"Negative angular momentum l={l_value}.")
        for m_index in range(2 * int(l_value) + 1):
            slots.append(LmSlot(slot=int(slot), channel=int(channel), l=int(l_value), m_index=int(m_index)))
            slot += 1
    return tuple(slots)


def tensor_product_sphere_quadrature(n_mu: int = 8, n_phi: int = 16) -> AngularQuadrature:
    """Gauss-Legendre x uniform-phi angular quadrature on the unit sphere."""

    n_mu = int(n_mu)
    n_phi = int(n_phi)
    if n_mu < 1 or n_phi < 1:
        raise PawAugmentationIntegralError(f"n_mu and n_phi must be positive, got {n_mu}, {n_phi}.")
    mu, w_mu = np.polynomial.legendre.leggauss(n_mu)
    phi = 2.0 * np.pi * np.arange(n_phi, dtype=float) / float(n_phi)
    directions: list[list[float]] = []
    weights: list[float] = []
    for mu_i, w_i in zip(mu, w_mu):
        sin_theta = float(np.sqrt(max(0.0, 1.0 - float(mu_i) ** 2)))
        for phi_j in phi:
            directions.append(
                [
                    sin_theta * float(np.cos(phi_j)),
                    sin_theta * float(np.sin(phi_j)),
                    float(mu_i),
                ]
            )
            weights.append(float(w_i) * 2.0 * np.pi / float(n_phi))
    return AngularQuadrature(
        directions=np.asarray(directions, dtype=float),
        weights=np.asarray(weights, dtype=float),
    )


def vasp_real_spherical_harmonics(lmax: int, xyz: np.ndarray) -> np.ndarray:
    """Evaluate VASP's real spherical harmonics through l=2.

    This follows ``SETYLM`` in VASP ``asa.F`` for the hard-coded l=0,1,2
    convention. The input vectors are normalized internally; the l=1 ordering is
    ``y,z,x`` and the l=2 ordering is ``xy,yz,3z^2-1,xz,x^2-y^2``.
    """

    lmax = int(lmax)
    if lmax < 0:
        raise PawAugmentationIntegralError(f"lmax must be nonnegative, got {lmax}.")
    if lmax > 2:
        raise NotImplementedError(
            "vasp_real_spherical_harmonics currently implements the hard-coded VASP l<=2 convention only."
        )
    points = np.asarray(xyz, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)
    if points.ndim != 2 or points.shape[1] != 3:
        raise PawAugmentationIntegralError(f"xyz must have shape (n, 3), got {points.shape}.")

    radius = np.linalg.norm(points, axis=1)
    unit = np.zeros_like(points, dtype=float)
    nonzero = radius > 0.0
    unit[nonzero] = points[nonzero] / radius[nonzero, None]
    x = unit[:, 0]
    y = unit[:, 1]
    z = unit[:, 2]

    ylm = np.zeros((points.shape[0], (lmax + 1) ** 2), dtype=float)
    fak = 1.0 / (2.0 * np.sqrt(np.pi))
    if lmax >= 0:
        ylm[:, 0] = fak
    if lmax >= 1:
        scale = fak * np.sqrt(3.0)
        ylm[:, 1] = scale * y
        ylm[:, 2] = scale * z
        ylm[:, 3] = scale * x
    if lmax >= 2:
        scale15 = fak * np.sqrt(15.0)
        ylm[:, 4] = scale15 * x * y
        ylm[:, 5] = scale15 * y * z
        ylm[:, 6] = (fak * np.sqrt(5.0) / 2.0) * (3.0 * z * z - 1.0)
        ylm[:, 7] = scale15 * x * z
        ylm[:, 8] = (scale15 / 2.0) * (x * x - y * y)
    return ylm


def radial_simpson_weights_log_grid(radial_grid: np.ndarray) -> np.ndarray:
    """Return VASP ``SET_SIMP`` weights for a logarithmic radial grid.

    VASP stores radial points as ``R(i)=RSTART*exp(H*(i-1))`` and integrates as
    ``sum_i F(i)*SI(i)`` with Simpson weights containing the extra ``R(i)*H``
    factor from the logarithmic coordinate transform.
    """

    r = np.asarray(radial_grid, dtype=float)
    if r.ndim != 1 or r.size < 3:
        raise PawAugmentationIntegralError(f"Need at least three radial grid points, got shape {r.shape}.")
    if np.any(r <= 0.0) or not np.all(np.diff(r) > 0.0):
        raise PawAugmentationIntegralError("Radial grid must be strictly increasing and positive.")
    log_steps = np.diff(np.log(r))
    h = float(np.median(log_steps))
    if not np.allclose(log_steps, h, atol=1.0e-8, rtol=1.0e-6):
        raise PawAugmentationIntegralError("Radial grid is not logarithmic within tolerance.")
    weights = np.zeros_like(r, dtype=float)
    for k in range(r.size - 1, 1, -2):
        weights[k] += r[k] * h / 3.0
        weights[k - 1] += 4.0 * r[k - 1] * h / 3.0
        weights[k - 2] += r[k - 2] * h / 3.0
    return weights


def radial_integral_log_grid(radial_grid: np.ndarray, values: np.ndarray) -> float:
    weights = radial_simpson_weights_log_grid(radial_grid)
    f = np.asarray(values, dtype=float)
    if f.shape != weights.shape:
        raise PawAugmentationIntegralError(f"values shape {f.shape} does not match radial grid {weights.shape}.")
    return float(np.sum(weights * f))


def radial_metric_matrix(
    dataset: PawRadialDataset,
    *,
    kind: Literal["ae_minus_ps", "delta_delta"] = "ae_minus_ps",
) -> np.ndarray:
    """Compute a radial channel metric using VASP logarithmic Simpson weights.

    ``ae_minus_ps`` corresponds to the l=0 radial part of VASP QPAW/QION:
    ``int dr (WAE_i WAE_j - WPS_i WPS_j)``. ``delta_delta`` is the double
    augmentation kernel ``int dr (WAE_i-WPS_i)(WAE_j-WPS_j)`` used when
    evaluating explicit PAW transformation terms.
    """

    weights = radial_simpson_weights_log_grid(dataset.radial_grid)
    nchan = int(dataset.channel_count)
    out = np.zeros((nchan, nchan), dtype=float)
    for i in range(nchan):
        for j in range(nchan):
            if kind == "ae_minus_ps":
                values = dataset.wae[:, i] * dataset.wae[:, j] - dataset.wps[:, i] * dataset.wps[:, j]
            elif kind == "delta_delta":
                values = dataset.delta_w[:, i] * dataset.delta_w[:, j]
            else:
                raise AssertionError(kind)
            out[i, j] = float(np.sum(weights * values))
    return out


def radial_values(dataset: PawRadialDataset, channel: int, *, kind: PartialWaveKind) -> np.ndarray:
    channel = int(channel)
    if not (0 <= channel < dataset.channel_count):
        raise PawAugmentationIntegralError(f"channel {channel} outside 0..{dataset.channel_count - 1}.")
    if kind == "ae":
        return np.asarray(dataset.wae[:, channel], dtype=float)
    if kind == "ps":
        return np.asarray(dataset.wps[:, channel], dtype=float)
    if kind == "delta":
        return np.asarray(dataset.delta_w[:, channel], dtype=float)
    raise AssertionError(kind)


def interpolate_radial_values(dataset: PawRadialDataset, channel: int, radii: np.ndarray, *, kind: PartialWaveKind) -> np.ndarray:
    r = np.asarray(radii, dtype=float)
    r_eval = np.array(r, dtype=float, copy=True)
    grid_min = float(dataset.radial_grid[0])
    grid_max = float(dataset.radial_grid[-1])
    endpoint_tol = 64.0 * np.finfo(float).eps * max(1.0, abs(grid_max))
    r_eval[np.abs(r_eval - grid_min) <= endpoint_tol] = grid_min
    r_eval[np.abs(r_eval - grid_max) <= endpoint_tol] = grid_max
    values = radial_values(dataset, int(channel), kind=kind)
    return np.interp(r_eval, dataset.radial_grid, values, left=0.0, right=0.0)


def partial_wave_lm_values(
    dataset: PawRadialDataset,
    channel: int,
    points_cart_relative: np.ndarray,
    *,
    kind: PartialWaveKind = "delta",
) -> np.ndarray:
    """Evaluate one channel's PAW partial wave over its VASP lm slots.

    POTCAR ``WAE/WPS`` are radial ``u_l(r)`` functions, so the real-space
    partial wave is evaluated as ``u_l(r)/r * Y_lm(rhat)``. Values at exactly
    ``r=0`` are set to zero because production quadrature points should avoid
    the singular coordinate and because this routine is only the local evaluator,
    not the radial integral itself.
    """

    channel = int(channel)
    if not (0 <= channel < dataset.channel_count):
        raise PawAugmentationIntegralError(f"channel {channel} outside 0..{dataset.channel_count - 1}.")
    l_value = int(dataset.projector_l[channel])
    points = np.asarray(points_cart_relative, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)
    radii = np.linalg.norm(points, axis=1)
    radial = interpolate_radial_values(dataset, channel, radii, kind=kind)
    radial_over_r = np.zeros_like(radial)
    nonzero = radii > 1.0e-14
    radial_over_r[nonzero] = radial[nonzero] / radii[nonzero]
    ylm_all = vasp_real_spherical_harmonics(l_value, points)
    start = l_value * l_value
    stop = (l_value + 1) * (l_value + 1)
    return radial_over_r[:, None] * ylm_all[:, start:stop]


def partial_wave_delta_overlap(
    dataset_a: PawRadialDataset,
    channel_a: int,
    m_index_a: int,
    dataset_b: PawRadialDataset,
    channel_b: int,
    m_index_b: int,
    *,
    center_b_minus_a_cart: np.ndarray,
    n_mu: int = 8,
    n_phi: int = 16,
) -> float:
    """Numerically integrate ``<delta phi_a | delta phi_b>``.

    The integration domain is the augmentation sphere of center A. Since
    ``delta phi_a`` is zero outside that sphere and ``delta phi_b`` is evaluated
    by interpolation with zero outside B's radial grid, this covers the product
    support. The returned value is real for the real VASP partial waves.
    """

    channel_a = int(channel_a)
    channel_b = int(channel_b)
    m_index_a = int(m_index_a)
    m_index_b = int(m_index_b)
    l_a = int(dataset_a.projector_l[channel_a])
    l_b = int(dataset_b.projector_l[channel_b])
    if not (0 <= m_index_a < 2 * l_a + 1):
        raise PawAugmentationIntegralError(f"m_index_a={m_index_a} outside l={l_a} range.")
    if not (0 <= m_index_b < 2 * l_b + 1):
        raise PawAugmentationIntegralError(f"m_index_b={m_index_b} outside l={l_b} range.")

    radial_weights = radial_simpson_weights_log_grid(dataset_a.radial_grid)
    angular = tensor_product_sphere_quadrature(n_mu=n_mu, n_phi=n_phi)
    center_delta = np.asarray(center_b_minus_a_cart, dtype=float)
    if center_delta.shape != (3,):
        raise PawAugmentationIntegralError(f"center_b_minus_a_cart must have shape (3,), got {center_delta.shape}.")

    total = 0.0
    for radius, radial_weight in zip(dataset_a.radial_grid, radial_weights):
        if radius <= 0.0 or radial_weight == 0.0:
            continue
        points_a = float(radius) * angular.directions
        values_a = partial_wave_lm_values(dataset_a, channel_a, points_a, kind="delta")[:, m_index_a]
        points_b = points_a - center_delta[None, :]
        values_b = partial_wave_lm_values(dataset_b, channel_b, points_b, kind="delta")[:, m_index_b]
        angular_integral = float(np.sum(angular.weights * values_a * values_b))
        total += float(radial_weight) * float(radius) ** 2 * angular_integral
    return float(total)


def partial_wave_delta_overlap_matrix(
    dataset_a: PawRadialDataset,
    dataset_b: PawRadialDataset,
    *,
    center_b_minus_a_cart: np.ndarray,
    n_mu: int = 8,
    n_phi: int = 16,
) -> np.ndarray:
    slots_a = lm_slot_metadata(dataset_a.projector_l)
    slots_b = lm_slot_metadata(dataset_b.projector_l)
    out = np.zeros((len(slots_a), len(slots_b)), dtype=float)
    for slot_a in slots_a:
        for slot_b in slots_b:
            out[slot_a.slot, slot_b.slot] = partial_wave_delta_overlap(
                dataset_a,
                slot_a.channel,
                slot_a.m_index,
                dataset_b,
                slot_b.channel,
                slot_b.m_index,
                center_b_minus_a_cart=center_b_minus_a_cart,
                n_mu=n_mu,
                n_phi=n_phi,
            )
    return out


def plane_wave_values(
    *,
    gvectors: np.ndarray,
    kpoint: np.ndarray,
    reciprocal: np.ndarray,
    volume: float,
    coefficients: np.ndarray,
    points_cart: np.ndarray,
) -> np.ndarray:
    """Evaluate VASP plane-wave pseudo states at Cartesian points.

    Coefficients are expected in the same ordering as ``gvectors`` with shape
    ``(nbands, nplane)``. The returned array has shape ``(npoints, nbands)`` and
    uses normalized plane waves ``exp(i(k+G).r)/sqrt(volume)``.
    """

    g = np.asarray(gvectors, dtype=float)
    k = np.asarray(kpoint, dtype=float)
    rec = np.asarray(reciprocal, dtype=float)
    coeff = np.asarray(coefficients, dtype=np.complex128)
    points = np.asarray(points_cart, dtype=float)
    if points.ndim == 1:
        points = points.reshape(1, 3)
    if g.ndim != 2 or g.shape[1] != 3:
        raise PawAugmentationIntegralError(f"gvectors must have shape (nplane, 3), got {g.shape}.")
    if k.shape != (3,):
        raise PawAugmentationIntegralError(f"kpoint must have shape (3,), got {k.shape}.")
    if rec.shape != (3, 3):
        raise PawAugmentationIntegralError(f"reciprocal must have shape (3, 3), got {rec.shape}.")
    if coeff.ndim != 2 or coeff.shape[1] != g.shape[0]:
        raise PawAugmentationIntegralError(
            f"coefficients must have shape (nbands, nplane={g.shape[0]}), got {coeff.shape}."
        )
    if points.ndim != 2 or points.shape[1] != 3:
        raise PawAugmentationIntegralError(f"points_cart must have shape (npoints, 3), got {points.shape}.")
    if volume <= 0.0:
        raise PawAugmentationIntegralError(f"volume must be positive, got {volume}.")
    gk_cart = (g + k[None, :]) @ rec
    phase = np.exp(1j * (points @ gk_cart.T))
    return (phase @ coeff.T) / np.sqrt(float(volume))


def spherical_bessel_j(l_value: int, x: np.ndarray) -> np.ndarray:
    l_value = int(l_value)
    x = np.asarray(x, dtype=float)
    ax = np.abs(x)
    out = np.zeros_like(x, dtype=float)
    small = ax < 1.0e-6
    large = ~small
    if l_value == 0:
        out[small] = 1.0 - x[small] ** 2 / 6.0 + x[small] ** 4 / 120.0
        out[large] = np.sin(x[large]) / x[large]
    elif l_value == 1:
        out[small] = x[small] / 3.0 - x[small] ** 3 / 30.0 + x[small] ** 5 / 840.0
        out[large] = np.sin(x[large]) / x[large] ** 2 - np.cos(x[large]) / x[large]
    elif l_value == 2:
        out[small] = x[small] ** 2 / 15.0 - x[small] ** 4 / 210.0 + x[small] ** 6 / 7560.0
        xl = x[large]
        out[large] = (3.0 / xl**3 - 1.0 / xl) * np.sin(xl) - 3.0 * np.cos(xl) / xl**2
    else:
        raise NotImplementedError("spherical_bessel_j currently supports l<=2.")
    return out


def partial_wave_pseudo_overlap_reciprocal(
    dataset: PawRadialDataset,
    channel: int,
    m_index: int,
    *,
    center_cart: np.ndarray,
    gvectors: np.ndarray,
    kpoint: np.ndarray,
    reciprocal: np.ndarray,
    volume: float,
    coefficients: np.ndarray,
    kind: PartialWaveKind = "delta",
) -> np.ndarray:
    """Analytic reciprocal-space ``<partial_wave | pseudo_wave_band>``.

    For VASP's real spherical harmonics convention:

    ``int d^3r u_l(r)/r Y_lm(rhat) exp(i q.r)``
    ``= 4*pi*i^l*Y_lm(qhat)*int dr r*u_l(r)*j_l(qr)``.
    """

    channel = int(channel)
    m_index = int(m_index)
    l_value = int(dataset.projector_l[channel])
    if not (0 <= m_index < 2 * l_value + 1):
        raise PawAugmentationIntegralError(f"m_index={m_index} outside l={l_value} range.")
    center = np.asarray(center_cart, dtype=float)
    if center.shape != (3,):
        raise PawAugmentationIntegralError(f"center_cart must have shape (3,), got {center.shape}.")
    g = np.asarray(gvectors, dtype=float)
    k = np.asarray(kpoint, dtype=float)
    rec = np.asarray(reciprocal, dtype=float)
    coeff = np.asarray(coefficients, dtype=np.complex128)
    if g.ndim != 2 or g.shape[1] != 3:
        raise PawAugmentationIntegralError(f"gvectors must have shape (nplane, 3), got {g.shape}.")
    if k.shape != (3,) or rec.shape != (3, 3):
        raise PawAugmentationIntegralError(f"Bad kpoint/reciprocal shapes: k={k.shape}, reciprocal={rec.shape}.")
    if coeff.ndim != 2 or coeff.shape[1] != g.shape[0]:
        raise PawAugmentationIntegralError(
            f"coefficients must have shape (nbands, nplane={g.shape[0]}), got {coeff.shape}."
        )
    if volume <= 0.0:
        raise PawAugmentationIntegralError(f"volume must be positive, got {volume}.")

    q_cart = (g + k[None, :]) @ rec
    q_norm = np.linalg.norm(q_cart, axis=1)
    ylm = vasp_real_spherical_harmonics(l_value, q_cart)
    ylm_column = ylm[:, l_value * l_value + m_index]
    radial = radial_values(dataset, channel, kind=kind)
    weights = radial_simpson_weights_log_grid(dataset.radial_grid)
    qr = q_norm[:, None] * dataset.radial_grid[None, :]
    jl = spherical_bessel_j(l_value, qr)
    radial_integral = np.sum(weights[None, :] * dataset.radial_grid[None, :] * radial[None, :] * jl, axis=1)
    phase = np.exp(1j * (q_cart @ center))
    kernel = (
        (4.0 * np.pi)
        * (1j ** l_value)
        * ylm_column
        * radial_integral
        * phase
        / np.sqrt(float(volume))
    )
    return coeff @ kernel


def partial_wave_pseudo_overlap(
    dataset: PawRadialDataset,
    channel: int,
    m_index: int,
    *,
    center_cart: np.ndarray,
    gvectors: np.ndarray,
    kpoint: np.ndarray,
    reciprocal: np.ndarray,
    volume: float,
    coefficients: np.ndarray,
    kind: PartialWaveKind = "delta",
    n_mu: int = 8,
    n_phi: int = 16,
) -> np.ndarray:
    """Integrate ``<partial_wave | pseudo_wave_band>`` for all supplied bands."""

    channel = int(channel)
    m_index = int(m_index)
    l_value = int(dataset.projector_l[channel])
    if not (0 <= m_index < 2 * l_value + 1):
        raise PawAugmentationIntegralError(f"m_index={m_index} outside l={l_value} range.")
    center = np.asarray(center_cart, dtype=float)
    if center.shape != (3,):
        raise PawAugmentationIntegralError(f"center_cart must have shape (3,), got {center.shape}.")
    coeff = np.asarray(coefficients, dtype=np.complex128)
    if coeff.ndim != 2:
        raise PawAugmentationIntegralError(f"coefficients must be 2D, got {coeff.shape}.")

    radial_weights = radial_simpson_weights_log_grid(dataset.radial_grid)
    angular = tensor_product_sphere_quadrature(n_mu=n_mu, n_phi=n_phi)
    out = np.zeros(coeff.shape[0], dtype=np.complex128)
    for radius, radial_weight in zip(dataset.radial_grid, radial_weights):
        if radius <= 0.0 or radial_weight == 0.0:
            continue
        rel_points = float(radius) * angular.directions
        partial = partial_wave_lm_values(dataset, channel, rel_points, kind=kind)[:, m_index]
        abs_points = center[None, :] + rel_points
        pseudo = plane_wave_values(
            gvectors=gvectors,
            kpoint=kpoint,
            reciprocal=reciprocal,
            volume=float(volume),
            coefficients=coeff,
            points_cart=abs_points,
        )
        out += float(radial_weight) * float(radius) ** 2 * np.sum(
            angular.weights[:, None] * partial[:, None] * pseudo,
            axis=0,
        )
    return out
