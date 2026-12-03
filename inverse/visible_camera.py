"""Which diffracted orders the visible-light bench actually collects.

Lab frame matches the assembly: sample normal is +Y, Z is up, the grating
vector at azimuth 90° lies along +Z. S4 stores the same azimuth as
kx = sin(θ) cos(φ) + m λ/Λ, ky = sin(θ) sin(φ). The lab direction of a
reflected order is (ky, kz, kx).

The large camera is fixed on the as-built axis (the mean +1 direction at
φ = 90° and θ ≈ 61.5°). The beam profiler takes m = 0, whose ray stays in
the plane of incidence.
"""
from __future__ import annotations

import math
from typing import Protocol

from config import VisibleCameraConfig


class _Condition(Protocol):
    wl_nm: float
    angle_deg: float
    azimuth_deg: float


def reflected_lab_direction(
    theta_deg: float,
    phi_deg: float,
    wl_nm: float,
    pitch_nm: float,
    order_m: int,
) -> tuple[float, float, float] | None:
    """Unit vector from the sample toward the reflected order, or None if evanescent."""
    th = math.radians(float(theta_deg))
    ph = math.radians(float(phi_deg))
    kx = math.sin(th) * math.cos(ph) + int(order_m) * float(wl_nm) / float(pitch_nm)
    ky = math.sin(th) * math.sin(ph)
    radial = kx * kx + ky * ky
    if radial > 1.0 + 1e-12:
        return None
    kz = math.sqrt(max(0.0, 1.0 - radial))
    return (ky, kz, kx)


def angle_between_deg(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
) -> float:
    dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
    na = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
    nb = math.sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2])
    cos = max(-1.0, min(1.0, dot / (na * nb)))
    return math.degrees(math.acos(cos))


def order_reaches_instrument(
    cond: _Condition,
    order_m: int,
    pitch_nm: float,
    camera: VisibleCameraConfig | None,
) -> bool:
    """True when this order is one the bench records.

    With the camera disabled, every order the caller already selected is kept.
    """
    if camera is None or not camera.enabled:
        return True
    m = int(order_m)
    if m in camera.profiler_orders:
        return True
    if m not in camera.camera_orders:
        return False
    direction = reflected_lab_direction(
        cond.angle_deg, cond.azimuth_deg, cond.wl_nm, pitch_nm, m
    )
    if direction is None:
        return False
    return angle_between_deg(direction, camera.axis_lab) <= float(camera.half_angle_deg) + 1e-9
