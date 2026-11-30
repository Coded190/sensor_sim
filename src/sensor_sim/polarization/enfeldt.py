"""Polarizing-filter approximation from Enfeldt and Goswami, JCGT 2021.

The filter modulates Fresnel-weighted glossy radiance. Diffuse radiance and
emission stay unpolarized. Incoming illumination is assumed unpolarized.
Circular polarization is not modeled: S3 is identically zero.

Conductor polarization follows Equation 16. Listing 2 in the paper uses a
different gamma expression and is not the reference here.

This is not a complete physical polarization renderer. A single accumulated
glossy image does not carry one incident direction per light. The living-room
path labels that case ``dominant_mirror_direction`` and applies one mirror
direction to both the direct and indirect glossy lobes. That does not model
polarization carried in from earlier bounces.
"""

from __future__ import annotations

import math
from typing import Mapping

import torch
from torch import Tensor

# Four linear analyzer orientations, in radians.
ANALYZER_RADIANS: tuple[float, float, float, float] = (
    0.0,
    math.pi / 4.0,
    math.pi / 2.0,
    3.0 * math.pi / 4.0,
)
S3_IS_ZERO = "Circular polarization is not modeled. S3 is identically zero."
# Rec.709 luma of scene-linear RGB. Scalar DoLP and AoLP use this, not a channel mean.
REC709_WEIGHTS = (0.2126, 0.7152, 0.0722)
# AoLP is 0.5 * atan2(S2_luma, S1_luma), in radians, range (-pi/2, pi/2].
DEFAULT_IOR = 1.5
_DENOM_EPS = 1e-12
_DIR_EPS = 1e-6
_S0_EPS = 1e-8


def rec709_luma(rgb: Tensor) -> Tensor:
    """Rec.709 luminance of a linear RGB tensor. The last dimension is color."""
    weights = torch.tensor(REC709_WEIGHTS, dtype=rgb.dtype, device=rgb.device)
    return (rgb * weights).sum(dim=-1)


def ior_from_r0(r0: Tensor) -> Tensor:
    """Normal-incidence reflectance to refractive index, n = (1 + sqrt(R0)) / (1 - sqrt(R0))."""
    reflectance = r0.clamp(0.0, 1.0 - 1e-4)
    root = torch.sqrt(reflectance)
    return (1.0 + root) / (1.0 - root)


def dielectric_psi(cos_theta: Tensor, ior: Tensor) -> Tensor:
    """Degree of linear polarization for unpolarized light reflected by a dielectric.

    ``cos_theta`` is cos of the angle of incidence. ``ior`` is the refractive index
    on the reflecting side of an air interface. The result is clamped to [0, 1].
    """
    cosine = cos_theta.clamp(0.0, 1.0)
    sine_sq = (1.0 - cosine * cosine).clamp(min=0.0)
    index = ior.to(dtype=cosine.dtype, device=cosine.device)
    inside = index * index - sine_sq
    root = torch.sqrt(inside.clamp(min=0.0))
    numerator = 2.0 * root * cosine * sine_sq
    denominator = inside * cosine * cosine + sine_sq * sine_sq
    psi = torch.where(denominator.abs() > _DENOM_EPS, numerator / denominator, torch.zeros_like(numerator))
    psi = torch.where(inside > 0.0, psi, torch.zeros_like(psi))
    return psi.clamp(0.0, 1.0)


def fresnel_reflectance(cos_theta: Tensor, ior: Tensor) -> tuple[Tensor, Tensor]:
    """s and p reflectance for incidence from air into a dielectric of ``ior``.

    Total internal reflection, which this external-incidence formula does not
    reach for ``ior >= 1``, returns ones. The pair is ``(Rs, Rp)``.
    """
    cosine = cos_theta.clamp(0.0, 1.0)
    index = ior.to(dtype=cosine.dtype, device=cosine.device).clamp(min=1.0)
    sine_sq = (1.0 - cosine * cosine).clamp(min=0.0)
    transmitted_sine_sq = (sine_sq / (index * index)).clamp(0.0, 1.0)
    cosine_t = torch.sqrt((1.0 - transmitted_sine_sq).clamp(min=0.0))
    rs_den = (cosine + index * cosine_t).clamp(min=_DENOM_EPS)
    rp_den = (index * cosine + cosine_t).clamp(min=_DENOM_EPS)
    rs = ((cosine - index * cosine_t) / rs_den) ** 2
    rp = ((index * cosine - cosine_t) / rp_den) ** 2
    return rs.clamp(0.0, 1.0), rp.clamp(0.0, 1.0)


def dielectric_transmission_psi(cos_theta: Tensor, ior: Tensor) -> Tensor:
    """Degree of linear polarization of light transmitted into a dielectric.

    ``psi_t = |Tp - Ts| / (Tp + Ts)`` with ``Ts = 1 - Rs`` and ``Tp = 1 - Rp``.
    Reflection prefers s; transmission prefers p, so the filter applies this
    magnitude with the opposite analyzer sign. The result is 0 at normal
    incidence and at grazing incidence.
    """
    rs, rp = fresnel_reflectance(cos_theta, ior)
    ts = 1.0 - rs
    tp = 1.0 - rp
    denominator = ts + tp
    psi = torch.where(denominator.abs() > _DENOM_EPS, (tp - ts).abs() / denominator, torch.zeros_like(denominator))
    return psi.clamp(0.0, 1.0)


def conductor_psi(cos_theta: Tensor, r0: Tensor) -> Tensor:
    """Conductor polarization factor from Equation 16.

    ``r0`` is normal-incidence reflectance in (0, 1), per channel when it has a
    color dimension. Values are clamped away from the fit's poles. This
    approximation is less accurate than the dielectric expression.
    """
    cosine = cos_theta.clamp(0.0, 1.0)
    sine_sq = (1.0 - cosine * cosine).clamp(min=0.0)
    reflectance = r0.to(dtype=cosine.dtype, device=cosine.device).clamp(1e-4, 0.99)
    beta = 0.1 / (1.095 - reflectance) ** 3 + 5.4 * reflectance * reflectance + 1.0
    gamma = 0.16 * reflectance * reflectance / (1.18 - reflectance) ** 2 + 0.35 * (1.18 - reflectance)
    numerator = cosine * sine_sq
    denominator = beta * cosine * cosine + gamma * sine_sq * sine_sq
    psi = torch.where(denominator.abs() > _DENOM_EPS, numerator / denominator, torch.zeros_like(numerator))
    return psi.clamp(0.0, 1.0)


def polarization_strength(
    cos_theta: Tensor,
    *,
    metalness: Tensor | float | None = None,
    ior: Tensor | float | None = None,
    r0: Tensor | float | None = None,
) -> Tensor:
    """Select dielectric or conductor polarization.

    The conductor fit is used only when ``metalness > 0.5`` and ``r0`` is the
    normal-incidence specular reflectance. Otherwise the dielectric expression
    is used. A missing IOR falls back to 1.5, or to the IOR implied by ``r0``
    when that reflectance is present and the surface is not metallic.
    """
    cosine = cos_theta
    if metalness is None:
        metallic = torch.zeros_like(cosine)
    else:
        metallic = torch.as_tensor(metalness, dtype=cosine.dtype, device=cosine.device)
    use_conductor = metallic > 0.5
    if r0 is None:
        reflectance = torch.zeros_like(cosine)
        have_r0 = torch.zeros_like(cosine, dtype=torch.bool)
    else:
        reflectance = torch.as_tensor(r0, dtype=cosine.dtype, device=cosine.device)
        have_r0 = torch.ones_like(cosine, dtype=torch.bool)
    if ior is None:
        index = torch.full_like(cosine, DEFAULT_IOR)
        if r0 is not None:
            index = ior_from_r0(reflectance)
    else:
        index = torch.as_tensor(ior, dtype=cosine.dtype, device=cosine.device)
    dielectric = dielectric_psi(cosine, index)
    conductor = conductor_psi(cosine, reflectance if r0 is not None else torch.full_like(cosine, 0.5))
    return torch.where(use_conductor & have_r0, conductor, dielectric)


def transmission_polarization_strength(
    cos_theta: Tensor,
    *,
    metalness: Tensor | float | None = None,
    ior: Tensor | float | None = None,
    r0: Tensor | float | None = None,
) -> Tensor:
    """Transmitted polarization. Conductors contribute none.

    Dielectric pixels use :func:`dielectric_transmission_psi`. A conductor pixel,
    ``metalness > 0.5`` with an ``r0``, stays at zero because this model does
    not transmit through metal.
    """
    cosine = cos_theta
    if metalness is None:
        metallic = torch.zeros_like(cosine)
    else:
        metallic = torch.as_tensor(metalness, dtype=cosine.dtype, device=cosine.device)
    use_conductor = metallic > 0.5
    if ior is None:
        index = torch.full_like(cosine, DEFAULT_IOR)
        if r0 is not None:
            index = ior_from_r0(torch.as_tensor(r0, dtype=cosine.dtype, device=cosine.device))
    else:
        index = torch.as_tensor(ior, dtype=cosine.dtype, device=cosine.device)
    dielectric = dielectric_transmission_psi(cosine, index)
    have_r0 = r0 is not None
    if have_r0:
        return torch.where(use_conductor, torch.zeros_like(dielectric), dielectric)
    return dielectric


def _normalize(vectors: Tensor, eps: float = _DIR_EPS) -> tuple[Tensor, Tensor]:
    length = torch.linalg.vector_norm(vectors, dim=-1, keepdim=True)
    valid = length.squeeze(-1) > eps
    unit = vectors / length.clamp(min=eps)
    return unit, valid


def normal_to_world(normal_camera: Tensor, rotation_c2w: Tensor) -> Tensor:
    """Convert the VisionSIM normal EXR into a world-space normal.

    Points are world coordinates. The normal EXR is not. On the Blender 4.5
    VisionSIM export, ``N_world = normalize(R_c2w.T @ N_exr)`` faces the camera:
    0.03% of valid living-room pixels then have a non-positive view dot, against
    57% for ``R_c2w @ N_exr``. The transpose is the checked convention for this
    export, not a per-pixel sign flip.
    """
    rotated = torch.matmul(normal_camera, rotation_c2w)
    unit, valid = _normalize(rotated)
    return torch.where(valid[..., None], unit, torch.zeros_like(unit))


def view_direction(position_world: Tensor, camera_position: Tensor) -> Tensor:
    """Direction from the surface point toward the camera, world space."""
    direction, valid = _normalize(camera_position.to(dtype=position_world.dtype, device=position_world.device) - position_world)
    return torch.where(valid[..., None], direction, torch.zeros_like(direction))


def camera_x(rotation_c2w: Tensor, view: Tensor) -> Tensor:
    """Per-pixel polarizer reference, Listing 5.

    ``cameraX = normalize(cross(camera_up, V))``. A degenerate cross product
    falls back to the camera-right axis projected onto the plane perpendicular
    to ``V``, with the sign of that projected axis.
    """
    up = rotation_c2w @ torch.tensor([0.0, 1.0, 0.0], dtype=view.dtype, device=view.device)
    right = rotation_c2w[:, 0].to(dtype=view.dtype, device=view.device)
    crossed = torch.cross(up.expand_as(view), view, dim=-1)
    length = torch.linalg.vector_norm(crossed, dim=-1, keepdim=True)
    primary, _ = _normalize(crossed)
    projected = right - view * (view * right).sum(dim=-1, keepdim=True)
    fallback, fallback_valid = _normalize(projected)
    use_fallback = (length.squeeze(-1) <= _DIR_EPS) & fallback_valid
    chosen = torch.where(use_fallback[..., None], fallback, primary)
    chosen_valid = (length.squeeze(-1) > _DIR_EPS) | fallback_valid
    return torch.where(chosen_valid[..., None], chosen, torch.zeros_like(chosen))


def mirror_incident(normal: Tensor, view: Tensor) -> tuple[Tensor, Tensor]:
    """Incident direction of a perfect mirror reflection, and its half vector.

    ``L`` and ``V`` both point away from the surface. ``L = normalize(2 (N·V) N - V)``.
    Returns ``(L, H)``. Degenerate reflections become zeros.
    """
    ndotv = (normal * view).sum(dim=-1, keepdim=True)
    incident, incident_valid = _normalize(2.0 * ndotv * normal - view)
    half, half_valid = _normalize(incident + view)
    valid = incident_valid & half_valid
    zeros = torch.zeros_like(incident)
    return torch.where(valid[..., None], incident, zeros), torch.where(valid[..., None], half, zeros)


def incidence_cosine(light: Tensor, view: Tensor) -> tuple[Tensor, Tensor]:
    """``ct = dot(L, H)`` with ``H = normalize(L + V)``, and the half vector."""
    half, half_valid = _normalize(light + view)
    cosine = (light * half).sum(dim=-1).clamp(0.0, 1.0)
    cosine = torch.where(half_valid, cosine, torch.zeros_like(cosine))
    return cosine, half


def surface_x(half: Tensor, view: Tensor) -> tuple[Tensor, Tensor]:
    """``surfaceX = normalize(cross(H, V))``. The mask is false when the cross product vanishes."""
    crossed = torch.cross(half, view, dim=-1)
    return _normalize(crossed)


def relative_angle(surface: Tensor, reference: Tensor, view: Tensor, analyzer: Tensor | float, surface_valid: Tensor) -> Tensor:
    """Analyzer angle plus the oriented angle from ``cameraX`` to ``surfaceX``, in radians."""
    dot_x = (surface * reference).sum(dim=-1)
    det_x = (view * torch.cross(surface, reference, dim=-1)).sum(dim=-1)
    angle = torch.as_tensor(analyzer, dtype=view.dtype, device=view.device) + torch.atan2(det_x, dot_x)
    return torch.where(surface_valid, angle, torch.zeros_like(angle))


def polarizer_factor(psi: Tensor, angle: Tensor) -> Tensor:
    """``Omega = 1 + psi * cos(2 * relativeAngle)``. Range is [0, 2] for psi in [0, 1]."""
    return 1.0 + psi * torch.cos(2.0 * angle)


def _broadcast_psi(psi: Tensor, radiance: Tensor) -> Tensor:
    if psi.shape == radiance.shape:
        return psi
    if psi.shape == radiance.shape[:-1]:
        return psi.unsqueeze(-1)
    return psi


def filter_glossy(
    glossy: Tensor,
    *,
    psi: Tensor,
    angle: Tensor,
) -> Tensor:
    """Multiply one Fresnel-weighted glossy contribution by Omega. Do not apply this to diffuse or emission."""
    factor = _broadcast_psi(polarizer_factor(psi, angle), glossy)
    return glossy * factor


def stokes_from_physical(i0: Tensor, i45: Tensor, i90: Tensor, i135: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    """Linear Stokes parameters from physical analyzer images. S3 is not returned; it is zero."""
    return i0 + i90, i0 - i90, i45 - i135


def scalar_polarization(s0: Tensor, s1: Tensor, s2: Tensor, s0_eps: float = _S0_EPS) -> dict[str, Tensor]:
    """Scalar DoLP and AoLP from Rec.709 luma of the RGB Stokes images.

    ``dolp`` is unclamped. ``dolp_clamped`` is limited to [0, 1] for display.
    ``aolp`` is in radians on ``(-pi/2, pi/2]``. A near-zero luma S0 yields DoLP 0 and AoLP 0.
    """
    luma0 = rec709_luma(s0)
    luma1 = rec709_luma(s1)
    luma2 = rec709_luma(s2)
    safe = luma0.abs() > s0_eps
    unclamped = torch.where(safe, torch.sqrt(luma1 * luma1 + luma2 * luma2) / luma0.clamp(min=s0_eps), torch.zeros_like(luma0))
    angle = torch.where(safe, 0.5 * torch.atan2(luma2, luma1), torch.zeros_like(luma0))
    return {"dolp": unclamped, "dolp_clamped": unclamped.clamp(0.0, 1.0), "aolp": angle, "s0_luma": luma0}


def geometry_from_gbuffer(
    normal_camera: Tensor,
    position_world: Tensor,
    c2w: Tensor,
) -> dict[str, Tensor]:
    """World-space normal, view, mirror light, and per-pixel cameraX.

    ``c2w`` is the 4x4 camera-to-world matrix stored by VisionSIM.
    """
    rotation = c2w[:3, :3].to(dtype=normal_camera.dtype, device=normal_camera.device)
    camera_position = c2w[:3, 3].to(dtype=position_world.dtype, device=position_world.device)
    normal = normal_to_world(normal_camera, rotation)
    view = view_direction(position_world, camera_position)
    light, half = mirror_incident(normal, view)
    cosine, half_from_dirs = incidence_cosine(light, view)
    reference = camera_x(rotation, view)
    facing = (normal * view).sum(dim=-1)
    return {
        "normal_world": normal,
        "view": view,
        "light": light,
        "half": half_from_dirs,
        "cos_theta": cosine,
        "camera_x": reference,
        "camera_position": camera_position,
        "facing_dot": facing,
        "mirror_half": half,
    }


def valid_geometry_mask(position_world: Tensor, normal_camera: Tensor) -> Tensor:
    """Finite positions and finite, nonzero camera-space normals."""
    position_ok = torch.isfinite(position_world).all(dim=-1)
    normal_ok = torch.isfinite(normal_camera).all(dim=-1) & (torch.linalg.vector_norm(normal_camera, dim=-1) > _DIR_EPS)
    return position_ok & normal_ok


def negative_facing_fraction(facing_dot: Tensor, valid: Tensor) -> Tensor:
    """Fraction of valid pixels whose world normal points away from the camera."""
    count = valid.sum().clamp(min=1)
    negative = (facing_dot <= 0.0) & valid
    return negative.sum().to(facing_dot.dtype) / count.to(facing_dot.dtype)


def _mirror_state(
    *,
    diffuse: Tensor,
    glossy_direct: Tensor,
    glossy_indirect: Tensor,
    normal_camera: Tensor,
    position_world: Tensor,
    c2w: Tensor,
    emission: Tensor | None,
    transmission: Tensor | None,
    ior: Tensor | float,
    metalness: Tensor | float | None,
    r0: Tensor | float | None,
    valid: Tensor | None,
) -> dict[str, Tensor]:
    """Shared geometry and lobe sums for the full filter and the Stokes-only call."""
    if emission is None:
        emitted = torch.zeros_like(diffuse)
    else:
        emitted = emission
    if transmission is None:
        transmitted = torch.zeros_like(diffuse)
    else:
        transmitted = transmission
    if valid is None:
        valid = valid_geometry_mask(position_world, normal_camera)
    geometry = geometry_from_gbuffer(normal_camera, position_world, c2w)
    psi = polarization_strength(geometry["cos_theta"], metalness=metalness, ior=ior, r0=r0)
    psi_transmission = transmission_polarization_strength(geometry["cos_theta"], metalness=metalness, ior=ior, r0=r0)
    surface, surface_valid = surface_x(geometry["half"], geometry["view"])
    usable = valid & surface_valid & torch.isfinite(psi) & torch.isfinite(psi_transmission)
    psi = torch.where(usable, psi, torch.zeros_like(psi))
    psi_transmission = torch.where(usable, psi_transmission, torch.zeros_like(psi_transmission))
    glossy = glossy_direct + glossy_indirect
    return {
        "emitted": emitted,
        "transmission": transmitted,
        "valid": valid,
        "geometry": geometry,
        "psi": psi,
        "psi_transmission": psi_transmission,
        "surface": surface,
        "usable": usable,
        "glossy": glossy,
        "diffuse": diffuse,
        "beauty": diffuse + emitted + glossy + transmitted,
    }


def _analyzer_factors(state: dict[str, Tensor], analyzer: Tensor | float) -> tuple[Tensor, Tensor]:
    """Same reflection factor for the glossy lobe and the transmission lobe.

    ``Omega = 1 + psi cos(2 alpha)`` for both. On the dielectric shell, Cycles
    stores most of the polarized light in the transmission pass, and that light
    has the reflection angle. The single-interface transmission factor is about
    0.06 and points the other way, which cancels the reflected signal.
    ``psi_transmission`` is still that small Fresnel value, kept for inspection.
    """
    angle = relative_angle(state["surface"], state["geometry"]["camera_x"], state["geometry"]["view"], analyzer, state["usable"])
    factor = polarizer_factor(state["psi"], angle)
    ones = torch.ones_like(factor)
    usable = state["usable"]
    chosen = torch.where(usable, factor, ones)
    return chosen, chosen


def _analyzer_image(state: dict[str, Tensor], glossy_factor: Tensor, transmission_factor: Tensor) -> Tensor:
    """Normalized analyzer image. A leading analyzer axis is kept through the product."""
    glossy = state["glossy"]
    filtered_glossy = glossy * glossy_factor.unsqueeze(-1)
    filtered_transmission = state["transmission"] * transmission_factor.unsqueeze(-1)
    image = state["diffuse"] + state["emitted"] + filtered_glossy + filtered_transmission
    valid = state["valid"]
    if glossy_factor.ndim == glossy.ndim:
        valid = valid.unsqueeze(0)
    image = torch.where(valid[..., None], image, state["beauty"])
    return torch.nan_to_num(image, nan=0.0, posinf=0.0, neginf=0.0)


def apply_dominant_mirror(
    *,
    diffuse: Tensor,
    glossy_direct: Tensor,
    glossy_indirect: Tensor,
    normal_camera: Tensor,
    position_world: Tensor,
    c2w: Tensor,
    emission: Tensor | None = None,
    transmission: Tensor | None = None,
    ior: Tensor | float = DEFAULT_IOR,
    metalness: Tensor | float | None = None,
    r0: Tensor | float | None = None,
    analyzers: tuple[float, ...] = ANALYZER_RADIANS,
    valid: Tensor | None = None,
) -> dict[str, Tensor]:
    """Filter glossy reflection and dielectric transmission with one mirror direction.

    ``I_normalized = D + E + (G + T) * Omega``.
    ``Omega = 1 + psi cos(2 alpha)`` for both the glossy and transmission lobes.
    ``I_physical = 0.5 * I_normalized``.
    ``I_beauty = D + E + G + T`` and does not depend on the analyzer.
    ``E`` is emission plus any leftover, both unpolarized. ``T`` is the sum of
    the transmission direct and indirect lobes. Invalid pixels keep the
    unfiltered beauty in the normalized images and half of that beauty in every
    physical analyzer, so Stokes reconstruction still holds.
    """
    state = _mirror_state(
        diffuse=diffuse,
        glossy_direct=glossy_direct,
        glossy_indirect=glossy_indirect,
        normal_camera=normal_camera,
        position_world=position_world,
        c2w=c2w,
        emission=emission,
        transmission=transmission,
        ior=ior,
        metalness=metalness,
        r0=r0,
        valid=valid,
    )
    normalized = []
    physical = []
    omegas = []
    for analyzer in analyzers:
        glossy_factor, _transmission_factor = _analyzer_factors(state, analyzer)
        image = _analyzer_image(state, glossy_factor, _transmission_factor)
        normalized.append(image)
        physical.append(0.5 * image)
        omegas.append(glossy_factor)
    i0, i45, i90, i135 = physical
    s0, s1, s2 = stokes_from_physical(i0, i45, i90, i135)
    scalar = scalar_polarization(s0, s1, s2)
    return {
        "beauty": state["beauty"],
        "normalized": torch.stack(normalized, dim=0),
        "physical": torch.stack(physical, dim=0),
        "omega": torch.stack(omegas, dim=0),
        "psi": state["psi"],
        "psi_transmission": state["psi_transmission"],
        "s0": s0,
        "s1": s1,
        "s2": s2,
        "dolp": scalar["dolp"],
        "dolp_clamped": scalar["dolp_clamped"],
        "aolp": scalar["aolp"],
        "valid": state["valid"],
        "facing_dot": state["geometry"]["facing_dot"],
        "negative_facing_fraction": negative_facing_fraction(state["geometry"]["facing_dot"], state["valid"]),
        "camera_x": state["geometry"]["camera_x"],
        "view": state["geometry"]["view"],
        "normal_world": state["geometry"]["normal_world"],
        "cos_theta": state["geometry"]["cos_theta"],
        "approximation": "dominant_mirror_direction",
    }


def apply_dominant_mirror_stokes(
    *,
    diffuse: Tensor,
    glossy_direct: Tensor,
    glossy_indirect: Tensor,
    normal_camera: Tensor,
    position_world: Tensor,
    c2w: Tensor,
    emission: Tensor | None = None,
    transmission: Tensor | None = None,
    ior: Tensor | float = DEFAULT_IOR,
    metalness: Tensor | float | None = None,
    r0: Tensor | float | None = None,
    analyzers: tuple[float, ...] = ANALYZER_RADIANS,
    valid: Tensor | None = None,
) -> dict[str, Tensor]:
    """Stokes images only. The four analyzers are one batched operation.

    Definitions match :func:`apply_dominant_mirror`. This call does not keep the
    normalized images, the physical images, or the diagnostic maps.
    """
    state = _mirror_state(
        diffuse=diffuse,
        glossy_direct=glossy_direct,
        glossy_indirect=glossy_indirect,
        normal_camera=normal_camera,
        position_world=position_world,
        c2w=c2w,
        emission=emission,
        transmission=transmission,
        ior=ior,
        metalness=metalness,
        r0=r0,
        valid=valid,
    )
    angles = torch.tensor(analyzers, dtype=diffuse.dtype, device=diffuse.device).view(-1, *([1] * (diffuse.ndim - 1)))
    glossy_factor, transmission_factor = _analyzer_factors(state, angles)
    physical = 0.5 * _analyzer_image(state, glossy_factor, transmission_factor)
    i0, i45, i90, i135 = physical.unbind(0)
    s0, s1, s2 = stokes_from_physical(i0, i45, i90, i135)
    scalar = scalar_polarization(s0, s1, s2)
    return {"s0": s0, "s1": s1, "s2": s2, "dolp": scalar["dolp"], "aolp": scalar["aolp"]}


def filter_per_light(
    *,
    diffuse: Tensor,
    emission: Tensor,
    glossy_lights: list[tuple[Tensor, Tensor]],
    view: Tensor,
    camera_reference: Tensor,
    transmission_lights: list[tuple[Tensor, Tensor]] | None = None,
    metalness: Tensor | float | None = None,
    ior: Tensor | float | None = None,
    r0: Tensor | float | None = None,
    analyzers: tuple[float, ...] = ANALYZER_RADIANS,
) -> dict[str, Tensor]:
    """Filter each ``(radiance, incident_direction)`` pair before summing.

    ``incident_direction`` points from the surface toward the light. Glossy
    and transmission pairs use the same reflection factor and the same sign.
    ``emission`` stays unpolarized. The accumulated-pass scene path does not
    call this function.
    """
    beauty_glossy = torch.zeros_like(diffuse)
    beauty_transmission = torch.zeros_like(diffuse)
    filtered_by_analyzer = [torch.zeros_like(diffuse) for _ in analyzers]
    for glossy, light in glossy_lights:
        cosine, half = incidence_cosine(light, view)
        psi = polarization_strength(cosine, metalness=metalness, ior=ior, r0=r0)
        surface, surface_valid = surface_x(half, view)
        psi = torch.where(surface_valid, psi, torch.zeros_like(psi))
        beauty_glossy = beauty_glossy + glossy
        for index, analyzer in enumerate(analyzers):
            angle = relative_angle(surface, camera_reference, view, analyzer, surface_valid)
            filtered_by_analyzer[index] = filtered_by_analyzer[index] + filter_glossy(glossy, psi=psi, angle=angle)
    for transmitted, light in transmission_lights or []:
        cosine, half = incidence_cosine(light, view)
        psi = polarization_strength(cosine, metalness=metalness, ior=ior, r0=r0)
        surface, surface_valid = surface_x(half, view)
        psi = torch.where(surface_valid, psi, torch.zeros_like(psi))
        beauty_transmission = beauty_transmission + transmitted
        for index, analyzer in enumerate(analyzers):
            angle = relative_angle(surface, camera_reference, view, analyzer, surface_valid)
            filtered_by_analyzer[index] = filtered_by_analyzer[index] + filter_glossy(transmitted, psi=psi, angle=angle)
    beauty = diffuse + emission + beauty_glossy + beauty_transmission
    normalized = torch.stack([diffuse + emission + item for item in filtered_by_analyzer], dim=0)
    physical = 0.5 * normalized
    s0, s1, s2 = stokes_from_physical(physical[0], physical[1], physical[2], physical[3])
    scalar = scalar_polarization(s0, s1, s2)
    return {
        "beauty": beauty,
        "normalized": normalized,
        "physical": physical,
        "s0": s0,
        "s1": s1,
        "s2": s2,
        "dolp": scalar["dolp"],
        "dolp_clamped": scalar["dolp_clamped"],
        "aolp": scalar["aolp"],
    }


def reconstruction_metrics(reconstruction: Tensor, combined: Tensor, valid: Tensor) -> dict[str, float]:
    """Error of a pass reconstruction against a scene-linear combined image.

    Mean absolute error, maximum absolute error, and relative RMSE are taken
    over valid pixels and RGB samples. Relative RMSE is
    ``sqrt(mean(residual^2)) / sqrt(mean(combined^2))``. The same relative RMSE
    is also reported on Rec.709 luma. Percentiles are of the per-pixel mean
    absolute residual.
    """
    mask = valid & torch.isfinite(reconstruction).all(dim=-1) & torch.isfinite(combined).all(dim=-1)
    residual = reconstruction - combined
    samples = residual[mask]
    reference = combined[mask]
    abs_error = samples.abs()
    mse = (samples * samples).mean()
    energy = (reference * reference).mean().clamp(min=_DENOM_EPS)
    luma_residual = rec709_luma(residual)[mask]
    luma_reference = rec709_luma(combined)[mask]
    luma_mse = (luma_residual * luma_residual).mean()
    luma_energy = (luma_reference * luma_reference).mean().clamp(min=_DENOM_EPS)
    pixel_abs = residual[mask].abs().mean(dim=-1)
    quantiles = torch.quantile(pixel_abs, torch.tensor([0.5, 0.95, 0.99], dtype=pixel_abs.dtype, device=pixel_abs.device))
    return {
        "valid_pixels": int(mask.sum().item()),
        "mean_absolute_error": float(abs_error.mean().item()),
        "maximum_absolute_error": float(abs_error.max().item()),
        "relative_rmse": float(torch.sqrt(mse / energy).item()),
        "relative_rmse_luma": float(torch.sqrt(luma_mse / luma_energy).item()),
        "signed_mean_residual_luma": float(luma_residual.mean().item()),
        "mean_combined_luma": float(luma_reference.mean().item()),
        "absolute_error_p50": float(quantiles[0].item()),
        "absolute_error_p95": float(quantiles[1].item()),
        "absolute_error_p99": float(quantiles[2].item()),
    }


def reconstruction_accepted(metrics: Mapping[str, float], *, relative_luma_rmse: float = 0.05, signed_bias_fraction: float = 0.02) -> bool:
    """Denoised light passes are not identical to a denoised combined image.

    Accept when Rec.709 relative RMSE is at most 5% and the signed luma residual
    is within 2% of the mean combined luma. A larger bias is treated as a missing lobe.
    """
    mean_luma = abs(metrics["mean_combined_luma"])
    bias_limit = signed_bias_fraction * max(mean_luma, _S0_EPS)
    return metrics["relative_rmse_luma"] <= relative_luma_rmse and abs(metrics["signed_mean_residual_luma"]) <= bias_limit
