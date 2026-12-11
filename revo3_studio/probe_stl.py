"""Parametric watertight binary STL generator for Revo3 U21T tactile calibration probes.

Dimensions are derived directly from the registered CAD taxel pitch of Revo3 U21T:
  - Thumb minimum nearest-neighbor taxel pitch = 2.57 mm (p10 = 2.62 mm, median = 3.24 mm)
  - Four fingers minimum pitch = 3.30 mm (median = 5.38 mm)
Therefore:
  1. Slim single-taxel drill-jig probe (`point_1p6mm`, recommended for un-oversized FDM jig bores)
     uses a Ø1.6 mm hemispherical tip (0.62 * 2.57 mm), providing +0.50 mm diametral clearance inside
     thumb Ø2.10 mm bores and +0.60 mm inside 4-finger Ø2.20 mm bores to absorb typical 0.15-0.25 mm
     FDM hole shrinkage without reaming while maintaining 4x nozzle width on a 0.4 mm nozzle.
  2. Standard single-taxel bijection probe (`point_1p8mm`) uses a Ø1.8 mm hemispherical tip
     (0.70 * 2.57 mm) for resin/well-calibrated printers or freehand pressing.
  3. Multi-taxel spread / PSF probe (`spread_6p0mm`) uses a Ø6.0 mm hemispherical tip to excite a
     controlled local neighborhood (without the jig cap) for empirical silicone PSF verification.
  4. All share an ergonomic insulated ~106-109 mm handle (Ø10.0 mm body, >= 78 mm hand clearance)
     to prevent parasitic human capacitance coupling during capacitive/piezoresistive readout.
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np


def _revolve_profile_to_triangles(
    profile_rz: list[tuple[float, float]],
    n_seg: int = 48,
) -> np.ndarray:
    """Revolve a closed 2D (radius >= 0, z) profile around +Z into outward-oriented triangles.

    The profile must start at r=0 (bottom pole) and end at r=0 (top pole), progressing
    monotonically along the outer contour so the resulting mesh is strictly watertight.
    """
    angles = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    tris: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for idx in range(len(profile_rz) - 1):
        r0, z0 = profile_rz[idx]
        r1, z1 = profile_rz[idx + 1]
        if r0 < 1e-9 and r1 < 1e-9:
            continue
        if r0 < 1e-9:
            # Bottom fan cap (outward normal points -Z when progressing outward in r)
            p0 = np.array([0.0, 0.0, z0], dtype=np.float64)
            ring1 = np.stack([r1 * cos_a, r1 * sin_a, np.full(n_seg, z1)], axis=1)
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.append((p0, ring1[kn], ring1[k]))
        elif r1 < 1e-9:
            # Top fan cap (outward normal points +Z)
            ring0 = np.stack([r0 * cos_a, r0 * sin_a, np.full(n_seg, z0)], axis=1)
            p1 = np.array([0.0, 0.0, z1], dtype=np.float64)
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.append((ring0[k], ring0[kn], p1))
        else:
            ring0 = np.stack([r0 * cos_a, r0 * sin_a, np.full(n_seg, z0)], axis=1)
            ring1 = np.stack([r1 * cos_a, r1 * sin_a, np.full(n_seg, z1)], axis=1)
            for k in range(n_seg):
                kn = (k + 1) % n_seg
                tris.append((ring0[k], ring0[kn], ring1[kn]))
                tris.append((ring0[k], ring1[kn], ring1[k]))
    return np.asarray(tris, dtype=np.float64)


def _write_binary_stl(path: Path, triangles: np.ndarray, header_text: str) -> dict[str, Any]:
    """Write a standard binary STL file and return signed volume & bounding box metrics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    v0, v1, v2 = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    cross = np.cross(v1 - v0, v2 - v0)
    norms = np.linalg.norm(cross, axis=-1, keepdims=True)
    normals = np.divide(cross, np.maximum(norms, 1e-12))

    # Signed volume via divergence theorem: V = (1/6) sum(v0 . (v1 x v2))
    signed_vol = float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)
    if signed_vol < 0.0:
        triangles = triangles[:, [0, 2, 1], :]
        normals = -normals
        signed_vol = -signed_vol

    header = header_text.encode("ascii", errors="ignore")[:80].ljust(80, b" ")
    with path.open("wb") as fh:
        fh.write(header)
        fh.write(struct.pack("<I", len(triangles)))
        for nrm, tri in zip(normals, triangles):
            fh.write(
                struct.pack(
                    "<12fH",
                    float(nrm[0]), float(nrm[1]), float(nrm[2]),
                    float(tri[0, 0]), float(tri[0, 1]), float(tri[0, 2]),
                    float(tri[1, 0]), float(tri[1, 1]), float(tri[1, 2]),
                    float(tri[2, 0]), float(tri[2, 1]), float(tri[2, 2]),
                    0,
                )
            )
    pts = triangles.reshape(-1, 3)
    return {
        "path": str(path),
        "triangles": int(len(triangles)),
        "volume_mm3": round(signed_vol, 2),
        "bbox_mm": [round(float(x), 2) for x in (pts.max(axis=0) - pts.min(axis=0))],
    }


def build_probe_profile_mm(
    *,
    tip_diameter_mm: float,
    tip_shank_len_mm: float = 12.0,
    handle_diameter_mm: float = 10.0,
    handle_len_mm: float = 78.0,
    taper_len_mm: float = 16.0,
    collar_diameter_mm: float = 13.0,
    dome_steps: int = 14,
) -> list[tuple[float, float]]:
    """Construct an ergonomic insulated probe profile (r_mm, z_mm) printed tip-up."""
    r_tip = tip_diameter_mm * 0.5
    r_handle = handle_diameter_mm * 0.5
    r_collar = collar_diameter_mm * 0.5

    profile: list[tuple[float, float]] = [
        (0.0, 0.0),
        (r_handle - 0.8, 0.0),         # chamfered base for clean bed adhesion
        (r_handle, 0.8),
    ]
    # Add subtle tactile grip rings on lower handle (print overhang <= 45 deg)
    z = 12.0
    for _ in range(5):
        profile.append((r_handle, z))
        profile.append((r_handle - 0.45, z + 0.6))
        profile.append((r_handle, z + 1.2))
        z += 4.5
    # Anti-slip finger stop collar (marks minimum insulation distance from tip)
    z_collar = handle_len_mm
    profile.extend(
        [
            (r_handle, z_collar - 2.0),
            (r_collar, z_collar),
            (r_collar, z_collar + 2.5),
            (r_handle, z_collar + 4.5),
        ]
    )
    # Smooth taper down to narrow tip shank (45-deg safe self-supporting slope)
    z_neck_end = z_collar + 4.5 + taper_len_mm
    profile.append((r_tip, z_neck_end))
    # Straight tip shank
    z_dome_base = z_neck_end + tip_shank_len_mm
    profile.append((r_tip, z_dome_base))
    # Hemispherical dome (z from z_dome_base to z_dome_base + r_tip)
    for step in range(1, dome_steps + 1):
        theta = (math.pi * 0.5) * (step / dome_steps)
        r = r_tip * math.cos(theta)
        z_pt = z_dome_base + r_tip * math.sin(theta)
        if step == dome_steps:
            r = 0.0
        profile.append((r, z_pt))
    return profile


def generate_all_probes(out_dir: Path) -> dict[str, Any]:
    """Generate the Revo3 U21T Ø1.6 mm slim point probe, Ø1.8 mm point probe, and Ø6.0 mm spread probe STLs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    p16 = build_probe_profile_mm(tip_diameter_mm=1.6, tip_shank_len_mm=12.0)
    t16 = _revolve_profile_to_triangles(p16, n_seg=48)
    m16 = _write_binary_stl(
        out_dir / "revo3_probe_point_1p6mm.stl",
        t16,
        "Revo3 U21T 1.6mm Slim Hemispherical Drill-Jig Probe (mm, print tip-up)",
    )

    p18 = build_probe_profile_mm(tip_diameter_mm=1.8, tip_shank_len_mm=12.0)
    t18 = _revolve_profile_to_triangles(p18, n_seg=48)
    m18 = _write_binary_stl(
        out_dir / "revo3_probe_point_1p8mm.stl",
        t18,
        "Revo3 U21T 1.8mm Hemispherical Point-Mapping Probe (mm, print tip-up)",
    )

    p60 = build_probe_profile_mm(tip_diameter_mm=6.0, tip_shank_len_mm=10.0)
    t60 = _revolve_profile_to_triangles(p60, n_seg=48)
    m60 = _write_binary_stl(
        out_dir / "revo3_probe_spread_6p0mm.stl",
        t60,
        "Revo3 U21T 6.0mm Hemispherical PSF Spread Probe (mm, print tip-up)",
    )

    specs = {
        "schema": "revo3_calibration_probes_v1",
        "units": "mm",
        "pitch_derivation": {
            "thumb_min_pitch_mm": 2.57,
            "thumb_median_pitch_mm": 3.24,
            "four_finger_min_pitch_mm": 3.30,
            "slim_point_probe_diameter_mm": 1.6,
            "slim_point_probe_to_min_pitch_ratio": round(1.6 / 2.57, 3),
            "point_probe_diameter_mm": 1.8,
            "point_probe_to_min_pitch_ratio": round(1.8 / 2.57, 3),
            "spread_probe_diameter_mm": 6.0,
        },
        "print_settings": {
            "material": "Insulating PLA or PETG (avoid carbon-fiber / conductive filament)",
            "orientation": "Vertical, flat handle base on build plate, hemispherical tip UP",
            "nozzle_mm": 0.4,
            "layer_height_mm": 0.12,
            "wall_loops": 3,
            "infill_handle_pct": 25,
            "infill_top_25mm_tip_pct": 100,
            "supports": "None required (all overhangs <= 45 deg)",
            "post_processing": "Lightly polish hemispherical tip with 800-1000 grit sandpaper to remove z-seam burrs before touching silicone",
        },
        "files": {
            "point_1p6mm": m16,
            "point_1p8mm": m18,
            "spread_6p0mm": m60,
        },
    }
    (out_dir / "revo3_probe_specs.json").write_text(json.dumps(specs, indent=2), encoding="utf-8")
    return specs
