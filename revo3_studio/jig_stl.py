"""Parametric watertight binary STL generator for Revo3 U21T fingertip drill-jig sleeves.

Generates two guaranteed slip-on, zero-preload 3D-printable calibration caps directly from the
official Revo3 U21T right-hand DIP CAD meshes and registered 115-taxel layout (`revo3_u21t_layout.json`):
  1. `revo3_jig_thumb_31pt.stl`       — Dedicated 31-hole thumb positioning sleeve (Ø2.10 mm bores)
  2. `revo3_jig_four_finger_21pt.stl` — Universal 21-hole sleeve for index/middle/ring/little
                                        (Ø2.20 mm bores; CAD verification proves all four fingers
                                         share the exact same rigid mold with <= 0.13 mm taxel delta)

Mechanical slip-on fit & zero-preload guarantees:
  - True solid fingertip reconstruction via 2D slice hole-filling (handles hollow `thumb_DIP_Link.STL`).
  - Undercut-free monotonic swept-insertion SDF:
        phi_swept(x, y, z) = min_{z' >= z} phi_finger(x, y, z')
    combined with spatially-varying local clearance c_local(x, y, z) >= c_datum > 0 mathematically
    guarantees zero collision along the entire linear slip-on path.
  - Zero-preload local datum support architecture:
      * Taxel-free rigid datum lands (dorsal fingernail rails, proximal collar below lowest taxels,
        and taxel-free crown axial stop) seat at c_datum = 0.35 mm for repeatable 6-DoF alignment.
      * ALL 115 sensor regions (d_taxel <= 2.8 mm) sit inside a recessed floating air vault at
        c_sensor = 0.90 mm (>2.5x datum gap) so the cap never preloads the silicone over any taxel.
  - Wide dorsal (-X, fingernail side, zero taxels) longitudinal flex-relief slot with circular
    teardrop stress-relief apex + proximal 45-deg lead-in chamfer for effortless slip-on.
  - Proximal skirt height verified clear of PIP_Link across DIP q in [-10 deg, +30 deg] (>= 2.3 mm).
  - Pure NumPy/SciPy monotone checkerboard-free 3D Dual Surface Nets + Newton SDF projection
    + volume-preserving Taubin smoothing (with Z=0 print-bed base locked dead-flat) yields
    strictly watertight, 1-component, support-free binary STLs.
"""
from __future__ import annotations

import argparse
import json
import math
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from .probe_stl import _write_binary_stl, generate_all_probes

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_LAYOUT_PATH = PACKAGE_ROOT / "assets" / "revo3_u21t_layout.json"
DEFAULT_PROBES_DIR = PACKAGE_ROOT / "probes"


@dataclass(frozen=True)
class JigDesignParams:
    name: str
    clearance_mm: float
    sensor_clearance_mm: float
    wall_mm: float
    z_skirt_mm: float
    hole_diameter_mm: float
    countersink_mm: float
    slot_width_mm: float
    slot_center_y_mm: float
    slot_top_below_tip_mm: float
    mouth_chamfer_mm: float
    taxel_keepout_radius_mm: float = 2.80
    datum_safe_radius_mm: float = 3.90
    pitch_mm: float = 0.25


THUMB_JIG_PARAMS = JigDesignParams(
    name="thumb_31pt",
    clearance_mm=0.35,
    sensor_clearance_mm=0.90,
    wall_mm=1.80,
    z_skirt_mm=9.5,
    hole_diameter_mm=2.10,
    countersink_mm=0.15,
    slot_width_mm=5.0,
    slot_center_y_mm=0.0,
    slot_top_below_tip_mm=7.5,
    mouth_chamfer_mm=0.9,
    taxel_keepout_radius_mm=2.80,
    datum_safe_radius_mm=3.90,
    pitch_mm=0.25,
)

FOUR_FINGER_JIG_PARAMS = JigDesignParams(
    name="four_finger_21pt",
    clearance_mm=0.35,
    sensor_clearance_mm=0.90,
    wall_mm=1.85,
    z_skirt_mm=7.2,
    hole_diameter_mm=2.20,
    countersink_mm=0.25,
    slot_width_mm=4.6,
    slot_center_y_mm=0.0,
    slot_top_below_tip_mm=7.0,
    mouth_chamfer_mm=0.8,
    taxel_keepout_radius_mm=2.80,
    datum_safe_radius_mm=3.90,
    pitch_mm=0.25,
)

# Empirically calibrated 4-finger hole Z corrections (mm, upright jig frame) derived from the
# 2026-12-11 84-taxel real-hardware sweep & bare-FPC teardown photo:
# - #15/#17 raised +3.0mm out of the aluminum knuckle crevice onto palmar Row 5 (~12.25mm)
# - #16 lowered -1.7mm away from #12 into Row 5 (~12.01mm), matching the physical 5x3 FPC layout
# - #4/#6 lowered -0.8mm to eliminate 3/4-finger upward crosstalk into #1/#3
# - #14/#20 raised +0.6mm to widen flank separation above #18/#21 (3.3mm -> 3.9mm)
FOUR_FINGER_EMPIRICAL_DZ_MM: dict[int, float] = {
    4: -0.8,
    6: -0.8,
    14: 0.6,
    15: 3.0,
    16: -1.7,
    17: 3.0,
    20: 0.6,
}


def _load_mesh_mm(path: Path):
    import trimesh

    mesh = trimesh.load(path, force="mesh")
    if float(np.abs(mesh.bounds).max()) < 1.0:
        mesh = mesh.copy()
        mesh.apply_scale(1000.0)
    return mesh


def _icp_rigid(src: np.ndarray, dst: np.ndarray, iters: int = 50) -> tuple[np.ndarray, np.ndarray]:
    R = np.eye(3, dtype=np.float64)
    t = np.zeros(3, dtype=np.float64)
    tree = cKDTree(dst)
    for _ in range(iters):
        P = src @ R.T + t
        _, idx = tree.query(P)
        Q = dst[idx]
        cP, cQ = P.mean(axis=0), Q.mean(axis=0)
        H = (P - cP).T @ (Q - cQ)
        U, _, Vt = np.linalg.svd(H)
        dR = Vt.T @ U.T
        if np.linalg.det(dR) < 0:
            dR = Vt.T @ np.diag([1.0, 1.0, -1.0]) @ U.T
        dt = cQ - cP @ dR.T
        R = dR @ R
        t = t @ dR.T + dt
    return R, t


def _rasterize_solid_z_slices(mesh, bmin: np.ndarray, dims: np.ndarray, pitch: float) -> np.ndarray:
    """Rasterize triangle mesh onto a 3D boolean grid and fill every 2D XY slice."""
    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int64)
    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    max_e = np.maximum(
        np.maximum(np.linalg.norm(v1 - v0, axis=1), np.linalg.norm(v2 - v0, axis=1)),
        np.linalg.norm(v2 - v1, axis=1),
    )
    step = pitch * 0.45
    occ = np.zeros(dims, dtype=bool)
    ns = np.maximum(1, np.ceil(max_e / step).astype(int))
    for n in np.unique(ns):
        mask = ns == n
        a, ab, ac = v0[mask], v1[mask] - v0[mask], v2[mask] - v0[mask]
        us, vs = [], []
        for i in range(n + 1):
            for j in range(n + 1 - i):
                us.append(i / n)
                vs.append(j / n)
        us_arr = np.asarray(us, dtype=np.float64)[None, :, None]
        vs_arr = np.asarray(vs, dtype=np.float64)[None, :, None]
        pts = a[:, None, :] + us_arr * ab[:, None, :] + vs_arr * ac[:, None, :]
        idx = np.rint((pts.reshape(-1, 3) - bmin) / pitch).astype(int)
        valid = np.all((idx >= 0) & (idx < dims), axis=1)
        idx = idx[valid]
        occ[idx[:, 0], idx[:, 1], idx[:, 2]] = True

    filled = np.zeros_like(occ)
    for k in range(int(dims[2])):
        if occ[:, :, k].any():
            filled[:, :, k] = ndimage.binary_fill_holes(occ[:, :, k])
    return filled


def _resolve_checkerboard_monotone(inside: np.ndarray, phi: np.ndarray, max_passes: int = 30) -> tuple[np.ndarray, int]:
    """Monotonically eliminate all 2x2 diagonal checkerboard faces so Dual Surface Nets is strictly 2-manifold.

    Only flips False -> True on the False corner closest to phi == 0, guaranteeing finite cycle-free convergence.
    """
    inside = inside.copy()
    abs_phi = np.abs(phi)
    total_flips = 0
    for _ in range(max_passes):
        flips_this_pass = 0
        for plane in ("xy", "xz", "yz"):
            if plane == "xy":
                a = inside[:-1, :-1, :]
                b = inside[1:, :-1, :]
                c = inside[:-1, 1:, :]
                d = inside[1:, 1:, :]
                cb = (a == d) & (b == c) & (a != b)
                if not np.any(cb):
                    continue
                ii, jj, kk = np.nonzero(cb)
                for m_idx in range(len(ii)):
                    i, j, k = int(ii[m_idx]), int(jj[m_idx]), int(kk[m_idx])
                    if inside[i, j, k]:
                        if abs_phi[i + 1, j, k] <= abs_phi[i, j + 1, k]:
                            inside[i + 1, j, k] = True
                        else:
                            inside[i, j + 1, k] = True
                    else:
                        if abs_phi[i, j, k] <= abs_phi[i + 1, j + 1, k]:
                            inside[i, j, k] = True
                        else:
                            inside[i + 1, j + 1, k] = True
                flips_this_pass += len(ii)
            elif plane == "xz":
                a = inside[:-1, :, :-1]
                b = inside[1:, :, :-1]
                c = inside[:-1, :, 1:]
                d = inside[1:, :, 1:]
                cb = (a == d) & (b == c) & (a != b)
                if not np.any(cb):
                    continue
                ii, jj, kk = np.nonzero(cb)
                for m_idx in range(len(ii)):
                    i, j, k = int(ii[m_idx]), int(jj[m_idx]), int(kk[m_idx])
                    if inside[i, j, k]:
                        if abs_phi[i + 1, j, k] <= abs_phi[i, j, k + 1]:
                            inside[i + 1, j, k] = True
                        else:
                            inside[i, j, k + 1] = True
                    else:
                        if abs_phi[i, j, k] <= abs_phi[i + 1, j, k + 1]:
                            inside[i, j, k] = True
                        else:
                            inside[i + 1, j, k + 1] = True
                flips_this_pass += len(ii)
            else:
                a = inside[:, :-1, :-1]
                b = inside[:, 1:, :-1]
                c = inside[:, :-1, 1:]
                d = inside[:, 1:, 1:]
                cb = (a == d) & (b == c) & (a != b)
                if not np.any(cb):
                    continue
                ii, jj, kk = np.nonzero(cb)
                for m_idx in range(len(ii)):
                    i, j, k = int(ii[m_idx]), int(jj[m_idx]), int(kk[m_idx])
                    if inside[i, j, k]:
                        if abs_phi[i, j + 1, k] <= abs_phi[i, j, k + 1]:
                            inside[i, j + 1, k] = True
                        else:
                            inside[i, j, k + 1] = True
                    else:
                        if abs_phi[i, j, k] <= abs_phi[i, j + 1, k + 1]:
                            inside[i, j, k] = True
                        else:
                            inside[i, j + 1, k + 1] = True
                flips_this_pass += len(ii)
        total_flips += flips_this_pass
        if flips_this_pass == 0:
            break
    return inside, total_flips


def surface_nets_watertight(
    phi: np.ndarray,
    bmin: np.ndarray,
    pitch: float,
    *,
    project_iters: int = 3,
    taubin_iters: int = 2,
    lock_z_min: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract a strictly watertight, smooth, consistently wound mesh from SDF phi <= 0."""
    nx, ny, nz = phi.shape
    phi = np.asarray(phi, dtype=np.float64).copy()
    phi[0, :, :] = np.maximum(phi[0, :, :], pitch)
    phi[-1, :, :] = np.maximum(phi[-1, :, :], pitch)
    phi[:, 0, :] = np.maximum(phi[:, 0, :], pitch)
    phi[:, -1, :] = np.maximum(phi[:, -1, :], pitch)
    phi[:, :, 0] = np.maximum(phi[:, :, 0], pitch)
    phi[:, :, -1] = np.maximum(phi[:, :, -1], pitch)

    inside, _ = _resolve_checkerboard_monotone(phi <= 0.0, phi)
    inside[0, :, :] = inside[-1, :, :] = False
    inside[:, 0, :] = inside[:, -1, :] = False
    inside[:, :, 0] = inside[:, :, -1] = False

    cnt = (
        inside[:-1, :-1, :-1].astype(np.uint8)
        + inside[1:, :-1, :-1]
        + inside[:-1, 1:, :-1]
        + inside[1:, 1:, :-1]
        + inside[:-1, :-1, 1:]
        + inside[1:, :-1, 1:]
        + inside[:-1, 1:, 1:]
        + inside[1:, 1:, 1:]
    )
    ci, cj, ck = np.nonzero((cnt > 0) & (cnt < 8))
    n_verts = len(ci)
    cell_to_v = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    cell_to_v[ci, cj, ck] = np.arange(n_verts, dtype=np.int32)

    cube_edges = [
        ((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
        ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1)),
    ]
    pos_sum = np.zeros((n_verts, 3), dtype=np.float64)
    cross_cnt = np.zeros(n_verts, dtype=np.float64)
    for (dx0, dy0, dz0), (dx1, dy1, dz1) in cube_edges:
        s0 = inside[ci + dx0, cj + dy0, ck + dz0]
        s1 = inside[ci + dx1, cj + dy1, ck + dz1]
        cross = s0 != s1
        if not np.any(cross):
            continue
        v0 = phi[ci[cross] + dx0, cj[cross] + dy0, ck[cross] + dz0]
        v1 = phi[ci[cross] + dx1, cj[cross] + dy1, ck[cross] + dz1]
        denom = v0 - v1
        safe_denom = np.where(np.abs(denom) > 1e-12, denom, 1.0)
        t = np.where((v0 * v1 <= 0.0) & (np.abs(denom) > 1e-12), v0 / safe_denom, 0.5)
        t = np.clip(t, 0.05, 0.95)
        pos_sum[cross, 0] += dx0 + t * (dx1 - dx0)
        pos_sum[cross, 1] += dy0 + t * (dy1 - dy0)
        pos_sum[cross, 2] += dz0 + t * (dz1 - dz0)
        cross_cnt[cross] += 1.0

    verts_grid = np.column_stack([ci, cj, ck]).astype(np.float64) + pos_sum / np.maximum(cross_cnt[:, None], 1.0)

    # Newton projection onto exact trilinear phi == 0 isosurface
    cell_lo = np.column_stack([ci, cj, ck]).astype(np.float64) + 0.03
    cell_hi = np.column_stack([ci, cj, ck]).astype(np.float64) + 0.97
    for _ in range(project_iters):
        f_idx = np.clip(np.floor(verts_grid).astype(np.int32), 0, [nx - 2, ny - 2, nz - 2])
        u = verts_grid - f_idx
        ix, iy, iz = f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        p000 = phi[ix, iy, iz]
        p100 = phi[ix + 1, iy, iz]
        p010 = phi[ix, iy + 1, iz]
        p110 = phi[ix + 1, iy + 1, iz]
        p001 = phi[ix, iy, iz + 1]
        p101 = phi[ix + 1, iy, iz + 1]
        p011 = phi[ix, iy + 1, iz + 1]
        p111 = phi[ix + 1, iy + 1, iz + 1]
        w00 = (1.0 - uy) * (1.0 - uz)
        w10 = uy * (1.0 - uz)
        w01 = (1.0 - uy) * uz
        w11 = uy * uz
        val = (
            (1.0 - ux) * (p000 * w00 + p010 * w10 + p001 * w01 + p011 * w11)
            + ux * (p100 * w00 + p110 * w10 + p101 * w01 + p111 * w11)
        )
        gx = (p100 - p000) * w00 + (p110 - p010) * w10 + (p101 - p001) * w01 + (p111 - p011) * w11
        gy = (
            (1.0 - ux) * ((p010 - p000) * (1.0 - uz) + (p011 - p001) * uz)
            + ux * ((p110 - p100) * (1.0 - uz) + (p111 - p101) * uz)
        )
        gz = (
            (1.0 - ux) * ((p001 - p000) * (1.0 - uy) + (p011 - p010) * uy)
            + ux * ((p101 - p100) * (1.0 - uy) + (p111 - p110) * uy)
        )
        grad = np.column_stack([gx, gy, gz])
        g2 = np.sum(grad * grad, axis=1)
        step = np.where(g2 > 1e-10, val / np.maximum(g2, 1e-10), 0.0)
        verts_grid = np.clip(verts_grid - np.clip(step[:, None] * grad, -0.4, 0.4), cell_lo, cell_hi)

    verts = bmin[None, :] + verts_grid * pitch

    tris_list = []
    # X-edges
    s0 = inside[:-1, 1:-1, 1:-1]
    s1 = inside[1:, 1:-1, 1:-1]
    ei, ej, ek = np.nonzero(s0 != s1)
    if len(ei):
        ej_f = ej + 1
        ek_f = ek + 1
        q0 = cell_to_v[ei, ej_f - 1, ek_f - 1]
        q1 = cell_to_v[ei, ej_f, ek_f - 1]
        q2 = cell_to_v[ei, ej_f, ek_f]
        q3 = cell_to_v[ei, ej_f - 1, ek_f]
        flip = ~s0[ei, ej, ek]
        tris_list.append(np.where(flip[:, None], np.column_stack([q0, q2, q1]), np.column_stack([q0, q1, q2])))
        tris_list.append(np.where(flip[:, None], np.column_stack([q0, q3, q2]), np.column_stack([q0, q2, q3])))
    # Y-edges
    s0 = inside[1:-1, :-1, 1:-1]
    s1 = inside[1:-1, 1:, 1:-1]
    ei, ej, ek = np.nonzero(s0 != s1)
    if len(ei):
        ei_f = ei + 1
        ek_f = ek + 1
        q0 = cell_to_v[ei_f - 1, ej, ek_f - 1]
        q1 = cell_to_v[ei_f - 1, ej, ek_f]
        q2 = cell_to_v[ei_f, ej, ek_f]
        q3 = cell_to_v[ei_f, ej, ek_f - 1]
        flip = ~s0[ei, ej, ek]
        tris_list.append(np.where(flip[:, None], np.column_stack([q0, q2, q1]), np.column_stack([q0, q1, q2])))
        tris_list.append(np.where(flip[:, None], np.column_stack([q0, q3, q2]), np.column_stack([q0, q2, q3])))
    # Z-edges
    s0 = inside[1:-1, 1:-1, :-1]
    s1 = inside[1:-1, 1:-1, 1:]
    ei, ej, ek = np.nonzero(s0 != s1)
    if len(ei):
        ei_f = ei + 1
        ej_f = ej + 1
        q0 = cell_to_v[ei_f - 1, ej_f - 1, ek]
        q1 = cell_to_v[ei_f, ej_f - 1, ek]
        q2 = cell_to_v[ei_f, ej_f, ek]
        q3 = cell_to_v[ei_f - 1, ej_f, ek]
        flip = ~s0[ei, ej, ek]
        tris_list.append(np.where(flip[:, None], np.column_stack([q0, q2, q1]), np.column_stack([q0, q1, q2])))
        tris_list.append(np.where(flip[:, None], np.column_stack([q0, q3, q2]), np.column_stack([q0, q2, q3])))

    faces = np.vstack(tris_list).astype(np.int32)

    # Volume-preserving Taubin smoothing with flat bottom base locked at lock_z_min
    if taubin_iters > 0:
        n_v = len(verts)
        all_e = np.vstack([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
        src = np.concatenate([all_e[:, 0], all_e[:, 1]])
        dst = np.concatenate([all_e[:, 1], all_e[:, 0]])
        deg = np.maximum(np.bincount(src, minlength=n_v).astype(np.float64), 1.0)
        locked = (
            np.abs(verts[:, 2] - lock_z_min) < (pitch * 0.65)
            if lock_z_min is not None
            else np.zeros(n_v, dtype=bool)
        )
        for _ in range(taubin_iters):
            for factor in (0.33, -0.34):
                nbr = np.zeros_like(verts)
                np.add.at(nbr, src, verts[dst])
                lap = nbr / deg[:, None] - verts
                if np.any(locked):
                    lap[locked, 2] = 0.0
                verts = verts + factor * lap
        if lock_z_min is not None and np.any(locked):
            verts[locked, 2] = lock_z_min

        # Final Newton projection onto exact phi == 0 isosurface so small cylindrical bores keep exact CAD diameter!
        vg = (verts - bmin[None, :]) / pitch
        f_idx = np.clip(np.floor(vg).astype(np.int32), 0, [nx - 2, ny - 2, nz - 2])
        u = vg - f_idx
        ix, iy, iz = f_idx[:, 0], f_idx[:, 1], f_idx[:, 2]
        ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
        p000 = phi[ix, iy, iz]
        p100 = phi[ix + 1, iy, iz]
        p010 = phi[ix, iy + 1, iz]
        p110 = phi[ix + 1, iy + 1, iz]
        p001 = phi[ix, iy, iz + 1]
        p101 = phi[ix + 1, iy, iz + 1]
        p011 = phi[ix, iy + 1, iz + 1]
        p111 = phi[ix + 1, iy + 1, iz + 1]
        w00 = (1.0 - uy) * (1.0 - uz)
        w10 = uy * (1.0 - uz)
        w01 = (1.0 - uy) * uz
        w11 = uy * uz
        val = (
            (1.0 - ux) * (p000 * w00 + p010 * w10 + p001 * w01 + p011 * w11)
            + ux * (p100 * w00 + p110 * w10 + p101 * w01 + p111 * w11)
        )
        gx = (p100 - p000) * w00 + (p110 - p010) * w10 + (p101 - p001) * w01 + (p111 - p011) * w11
        gy = (
            (1.0 - ux) * ((p010 - p000) * (1.0 - uz) + (p011 - p001) * uz)
            + ux * ((p110 - p100) * (1.0 - uz) + (p111 - p101) * uz)
        )
        gz = (
            (1.0 - ux) * ((p001 - p000) * (1.0 - uy) + (p011 - p010) * uy)
            + ux * ((p101 - p100) * (1.0 - uy) + (p111 - p110) * uy)
        )
        grad = np.column_stack([gx, gy, gz])
        g2 = np.sum(grad * grad, axis=1)
        step = np.where(g2 > 1e-10, val / np.maximum(g2, 1e-10), 0.0)
        delta_g = np.clip(-step[:, None] * grad, -0.35, 0.35)
        if np.any(locked):
            delta_g[locked, 2] = 0.0
        verts = bmin[None, :] + (vg + delta_g) * pitch
        if lock_z_min is not None and np.any(locked):
            verts[locked, 2] = lock_z_min

    return verts, faces


def _eval_phi_trilinear(phi: np.ndarray, bmin: np.ndarray, pitch: float, pts: np.ndarray) -> np.ndarray:
    g = (pts - bmin[None, :]) / pitch
    nx, ny, nz = phi.shape
    in_b = (
        (g[:, 0] >= 0) & (g[:, 0] < nx - 1)
        & (g[:, 1] >= 0) & (g[:, 1] < ny - 1)
        & (g[:, 2] >= 0) & (g[:, 2] < nz - 1)
    )
    out = np.full(len(pts), 999.0, dtype=np.float64)
    if not np.any(in_b):
        return out
    gv = g[in_b]
    f = np.floor(gv).astype(np.int32)
    u = gv - f
    ix, iy, iz = f[:, 0], f[:, 1], f[:, 2]
    ux, uy, uz = u[:, 0], u[:, 1], u[:, 2]
    w00 = (1.0 - uy) * (1.0 - uz)
    w10 = uy * (1.0 - uz)
    w01 = (1.0 - uy) * uz
    w11 = uy * uz
    out[in_b] = (
        (1.0 - ux) * (phi[ix, iy, iz] * w00 + phi[ix, iy + 1, iz] * w10 + phi[ix, iy, iz + 1] * w01 + phi[ix, iy + 1, iz + 1] * w11)
        + ux * (phi[ix + 1, iy, iz] * w00 + phi[ix + 1, iy + 1, iz] * w10 + phi[ix + 1, iy, iz + 1] * w01 + phi[ix + 1, iy + 1, iz + 1] * w11)
    )
    return out


def _compute_local_clearance_field(
    X: np.ndarray,
    Y: np.ndarray,
    Z: np.ndarray,
    taxels_pos: np.ndarray,
    params: JigDesignParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Build spatially-varying inner clearance c_local(x, y, z) in [c_datum, c_sensor].

    - Over EVERY taxel neighborhood (d_taxel <= 2.0 mm strictly, ramping up to datum_safe_radius_mm),
      w_datum = 0 -> c_local = params.sensor_clearance_mm (~0.90 mm non-contact floating vault).
    - Exclusively inside explicit taxel-free rigid housing datum zones (dorsal fingernail rails,
      proximal rigid collar below lowest taxels, and taxel-free crown axial stop),
      w_datum -> 1 -> c_local = params.clearance_mm (~0.35 mm snug kinematic locating fit).
    """
    d2_min = np.full(X.shape, np.inf, dtype=np.float32)
    Xf = X.astype(np.float32, copy=False)
    Yf = Y.astype(np.float32, copy=False)
    Zf = Z.astype(np.float32, copy=False)
    for p_i in taxels_pos:
        dx = Xf - np.float32(p_i[0])
        dy = Yf - np.float32(p_i[1])
        dz = Zf - np.float32(p_i[2])
        d2 = dx * dx + dy * dy + dz * dz
        np.minimum(d2_min, d2, out=d2_min)
    d_taxel = np.sqrt(d2_min, out=d2_min)

    span = max(params.datum_safe_radius_mm - params.taxel_keepout_radius_mm, 0.25)
    s_safe = np.clip((d_taxel - params.taxel_keepout_radius_mm) / span, 0.0, 1.0)

    if params.name == "thumb_31pt":
        # 1) Twin dorsal fingernail rails + dorsal-tip axial stop crown (x <= -4.6 mm, up to z=34.94 mm)
        #    Connected continuously to the dorsal wall -> zero isolated ceiling stalactite!
        m_dorsal = np.clip((-4.6 - Xf) / 1.5, 0.0, 1.0)
        # 2) Proximal ~210-deg rigid base C-collar (z <= 13.6 mm, x <= +4.5 mm, below lowest taxel Z=14.96 mm)
        m_collar = np.clip((13.6 - Zf) / 1.4, 0.0, 1.0) * np.clip((4.5 - Xf) / 1.8, 0.0, 1.0)
        m_region = np.maximum(m_dorsal, m_collar)
    else:
        # 4-Finger universal (v2: z_skirt=7.2mm seats cleanly at silicone edge; all 21 holes z>=12.0mm):
        # 1) Dorsal fingernail backing rails + dorsal-tip axial stop crown (x <= -4.2 mm, up to z=30.55)
        m_dorsal = np.clip((-4.2 - Xf) / 1.5, 0.0, 1.0)
        # 2) Proximal ~210-deg rigid base C-collar (z <= 10.6 mm, x <= +3.8 mm: below lowest hole Z=12.01 mm)
        m_collar = np.clip((10.6 - Zf) / 1.4, 0.0, 1.0) * np.clip((3.8 - Xf) / 1.8, 0.0, 1.0)
        m_region = np.maximum(m_dorsal, m_collar)

    w_raw = (s_safe * m_region).astype(np.float32)
    w_datum = ndimage.gaussian_filter(w_raw, sigma=2.0)
    # Hard smooth zero-preload guard: guarantee w_datum == 0 inside 2.0 mm of every taxel center
    hard_guard = np.clip((d_taxel - 2.0) / 0.8, 0.0, 1.0)
    w_datum = (w_datum * hard_guard).astype(np.float64)

    c_local = params.sensor_clearance_mm - (params.sensor_clearance_mm - params.clearance_mm) * w_datum
    return c_local, w_datum


def build_jig_mesh(
    dip_mesh,
    taxels_pos: np.ndarray,
    taxels_nrm: np.ndarray,
    params: JigDesignParams,
):
    """Construct the swept-insertion, zero-preload watertight fingertip drill-jig cap mesh & SDF."""
    import trimesh

    t0 = time.perf_counter()
    z_tip = float(dip_mesh.bounds[1, 2])
    max_clr = max(params.clearance_mm, params.sensor_clearance_mm)
    pad_xy = max_clr + params.wall_mm + 2.5
    bmin = np.array([
        dip_mesh.bounds[0, 0] - pad_xy,
        dip_mesh.bounds[0, 1] - pad_xy,
        params.z_skirt_mm - 2.0,
    ], dtype=np.float64)
    bmax = np.array([
        dip_mesh.bounds[1, 0] + pad_xy,
        dip_mesh.bounds[1, 1] + pad_xy,
        z_tip + max_clr + params.wall_mm + 2.5,
    ], dtype=np.float64)
    dims = np.ceil((bmax - bmin) / params.pitch_mm).astype(int) + 1

    solid = _rasterize_solid_z_slices(dip_mesh, bmin, dims, params.pitch_mm)
    d_out = ndimage.distance_transform_edt(~solid) * params.pitch_mm
    d_in = ndimage.distance_transform_edt(solid) * params.pitch_mm
    sdf_finger = ndimage.gaussian_filter(d_out - d_in - 0.5 * params.pitch_mm, sigma=0.65)
    # Undercut-free monotonic swept-insertion SDF from distal tip down to base
    sdf_swept = np.minimum.accumulate(sdf_finger[:, :, ::-1], axis=2)[:, :, ::-1]

    xs = bmin[0] + np.arange(dims[0]) * params.pitch_mm
    ys = bmin[1] + np.arange(dims[1]) * params.pitch_mm
    zs = bmin[2] + np.arange(dims[2]) * params.pitch_mm
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")

    c_local, _ = _compute_local_clearance_field(X, Y, Z, taxels_pos, params)
    chamfer_extra = np.clip(
        (params.z_skirt_mm + params.mouth_chamfer_mm - Z) * 0.85,
        0.0,
        params.mouth_chamfer_mm * 0.85,
    )
    phi_inner = (c_local + chamfer_extra) - sdf_swept
    phi_outer = sdf_swept - (c_local + params.wall_mm)
    phi_bottom = params.z_skirt_mm - Z
    phi = np.maximum(np.maximum(phi_outer, phi_inner), phi_bottom)

    # Dorsal (-X, zero-taxel) flex-relief slot with circular stress-relief apex
    z_slot_top = z_tip - params.slot_top_below_tip_mm
    half_w = params.slot_width_mm * 0.5
    r_relief = half_w * 1.15
    Yc = Y - params.slot_center_y_mm
    d_slot_rect = np.maximum.reduce([X + 1.0, np.abs(Yc) - half_w, Z - z_slot_top])
    d_slot_circ = np.maximum(X + 1.0, np.hypot(Yc, Z - z_slot_top) - r_relief)
    phi_slot = np.minimum(d_slot_rect, d_slot_circ)
    phi = np.maximum(phi, -phi_slot)

    # Normal-aligned cylindrical probe guide holes (+ subtle outer funnel countersink)
    r_hole = params.hole_diameter_mm * 0.5
    N_unit = taxels_nrm / np.linalg.norm(taxels_nrm, axis=1, keepdims=True)
    for p_i, n_i in zip(taxels_pos, N_unit):
        p_a = p_i - 1.5 * n_i
        p_b = p_i + 10.5 * n_i
        margin = r_hole + params.countersink_mm + 1.0
        lo = np.maximum(np.floor((np.minimum(p_a, p_b) - margin - bmin) / params.pitch_mm).astype(int), 0)
        hi = np.minimum(np.ceil((np.maximum(p_a, p_b) + margin - bmin) / params.pitch_mm).astype(int) + 1, dims)
        sx, sy, sz = slice(lo[0], hi[0]), slice(lo[1], hi[1]), slice(lo[2], hi[2])

        dx = X[sx, sy, sz] - p_i[0]
        dy = Y[sx, sy, sz] - p_i[1]
        dz = Z[sx, sy, sz] - p_i[2]
        t_proj = dx * n_i[0] + dy * n_i[1] + dz * n_i[2]
        r_perp = np.sqrt(
            (dx - t_proj * n_i[0]) ** 2
            + (dy - t_proj * n_i[1]) ** 2
            + (dz - t_proj * n_i[2]) ** 2
        )
        outer_depth = sdf_swept[sx, sy, sz] - (c_local[sx, sy, sz] + params.wall_mm - 0.45)
        flare = np.clip(outer_depth / 0.45, 0.0, 1.0) * params.countersink_mm
        d_hole_sdf = np.maximum(r_perp - (r_hole + flare), -1.5 - t_proj)
        phi[sx, sy, sz] = np.maximum(phi[sx, sy, sz], -d_hole_sdf)

    verts, faces = surface_nets_watertight(
        phi,
        bmin,
        params.pitch_mm,
        project_iters=3,
        taubin_iters=2,
        lock_z_min=params.z_skirt_mm,
    )
    verts_print = verts.copy()
    verts_print[:, 2] -= params.z_skirt_mm
    mesh = trimesh.Trimesh(vertices=verts_print, faces=faces, process=False)
    comps = mesh.split(only_watertight=False)
    if len(comps) > 1:
        comps.sort(key=lambda c: len(c.faces), reverse=True)
        mesh = comps[0]
        comps = [mesh]

    build_meta = {
        "params": asdict(params),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "vertices": int(len(mesh.vertices)),
        "triangles": int(len(mesh.faces)),
        "is_watertight": bool(mesh.is_watertight),
        "is_winding_consistent": bool(mesh.is_winding_consistent),
        "is_volume": bool(mesh.is_volume),
        "components": int(len(comps)),
        "volume_mm3": round(float(mesh.volume), 2),
        "bbox_mm": [round(float(x), 2) for x in (mesh.bounds[1] - mesh.bounds[0])],
    }
    return mesh, build_meta, phi, bmin


def verify_jig_fit(
    *,
    jig_mesh_print,
    phi: np.ndarray,
    bmin: np.ndarray,
    params: JigDesignParams,
    dip_mesh,
    pip_meshes_by_q: dict[str, Any],
    taxels_pos: np.ndarray,
    taxels_nrm: np.ndarray,
    taxel_ids: list[int],
    probe_dia_mm: float = 1.60,
) -> dict[str, Any]:
    """Exhaustively verify insertion clearance, zero-preload sensor standoff, datum contact, PIP clearance, and probe passage."""
    import trimesh

    jig_dip = jig_mesh_print.copy()
    jig_dip.apply_translation([0.0, 0.0, params.z_skirt_mm])
    jig_surf_pts, _ = trimesh.sample.sample_surface(jig_dip, 60000)
    jig_tree = cKDTree(np.vstack([jig_dip.vertices, jig_surf_pts]))

    # 1. Dynamic 35-mm slip-on insertion sweep (0.5 mm steps)
    dip_pts, _ = trimesh.sample.sample_surface(dip_mesh, 20000)
    dip_active = dip_pts[dip_pts[:, 2] >= params.z_skirt_mm - 0.2]
    sweep_min_phi = 999.0
    sweep_min_vdist = 999.0
    sweep_penetrations = 0
    for delta in np.arange(0.0, 35.0, 0.5):
        q_pts = dip_active.copy()
        q_pts[:, 2] -= delta
        pv = _eval_phi_trilinear(phi, bmin, params.pitch_mm, q_pts)
        pmin = float(pv.min())
        if pmin < sweep_min_phi:
            sweep_min_phi = pmin
        if pmin <= 0.0:
            sweep_penetrations += int((pv <= 0.0).sum())
        if delta % 2.0 == 0.0:
            in_z = q_pts[(q_pts[:, 2] >= params.z_skirt_mm - 0.2) & (q_pts[:, 2] <= jig_dip.bounds[1, 2] + 0.5)]
            if len(in_z):
                vd = float(jig_tree.query(in_z)[0].min())
                if vd < sweep_min_vdist:
                    sweep_min_vdist = vd

    # 2. Seated zero-preload audit: Sensor-Zone Standoff vs Taxel-Free Datum-Land Clearance
    dip_seated = dip_pts[dip_pts[:, 2] >= params.z_skirt_mm + 0.3]
    taxel_tree = cKDTree(taxels_pos)
    d_to_taxel, nearest_tidx = taxel_tree.query(dip_seated)
    d_to_jig = jig_tree.query(dip_seated)[0]

    sensor_mask = d_to_taxel <= 2.0
    datum_mask = d_to_taxel >= 4.0
    sensor_zone_min_mm = float(d_to_jig[sensor_mask].min()) if np.any(sensor_mask) else 999.0
    sensor_zone_p05_mm = float(np.percentile(d_to_jig[sensor_mask], 5)) if np.any(sensor_mask) else 999.0
    sensor_zone_med_mm = float(np.median(d_to_jig[sensor_mask])) if np.any(sensor_mask) else 999.0
    datum_land_min_mm = float(d_to_jig[datum_mask].min()) if np.any(datum_mask) else 999.0
    datum_land_p05_mm = float(np.percentile(d_to_jig[datum_mask], 5)) if np.any(datum_mask) else 999.0

    # Worst-case individual taxel standoff (within 1.8 mm radius around each taxel center)
    worst_taxel_id = -1
    worst_taxel_clearance = 999.0
    for idx_t, tid in enumerate(taxel_ids):
        m_t = (nearest_tidx == idx_t) & (d_to_taxel <= 1.8)
        if np.any(m_t):
            c_t = float(d_to_jig[m_t].min())
            if c_t < worst_taxel_clearance:
                worst_taxel_clearance = c_t
                worst_taxel_id = int(tid)

    # 3. PIP_Link clearance across q in [-10, +30] deg
    pip_report = {}
    for q_label, pip_m in pip_meshes_by_q.items():
        p_pts, _ = trimesh.sample.sample_surface(pip_m, 12000)
        pv = _eval_phi_trilinear(phi, bmin, params.pitch_mm, p_pts)
        in_z = p_pts[p_pts[:, 2] >= params.z_skirt_mm - 1.5]
        vdist = float(jig_tree.query(in_z)[0].min()) if len(in_z) else float(params.z_skirt_mm - p_pts[:, 2].max())
        pip_report[q_label] = {
            "min_dist_mm": round(vdist, 2),
            "penetrations": int((pv <= 0.0).sum()),
        }

    # 4. Probe passage (both Ø1.60 mm slim & Ø1.80 mm standard) & 360-deg bore enclosure check
    N_unit = taxels_nrm / np.linalg.norm(taxels_nrm, axis=1, keepdims=True)
    thetas = np.linspace(0.0, 2.0 * math.pi, 12, endpoint=False)
    blocked_1p6 = []
    blocked_1p8 = []
    open_rim_holes = []
    min_axis_dist_mm = 999.0
    max_probe_reach_depth_mm = 0.0

    for tid, p_i, n_i in zip(taxel_ids, taxels_pos, N_unit):
        ref = np.array([0.0, 0.0, 1.0]) if abs(n_i[2]) < 0.8 else np.array([1.0, 0.0, 0.0])
        u = np.cross(n_i, ref)
        u /= np.linalg.norm(u)
        v = np.cross(n_i, u)

        s_line = np.linspace(0.0, 10.5, 52)
        c_pts = p_i[None, :] + s_line[:, None] * n_i[None, :]

        for p_dia, blk_list in ((1.60, blocked_1p6), (1.80, blocked_1p8)):
            pr = p_dia * 0.5
            ring_pts = [c_pts]
            for th in thetas:
                off = pr * (math.cos(th) * u + math.sin(th) * v)
                ring_pts.append(c_pts + off[None, :])
            if _eval_phi_trilinear(phi, bmin, params.pitch_mm, np.vstack(ring_pts)).min() <= 0.0:
                blk_list.append(int(tid))

        d_axis = jig_tree.query(c_pts)[0]
        near_wall = d_axis < 3.0
        if np.any(near_wall):
            min_axis_dist_mm = min(min_axis_dist_mm, float(d_axis[near_wall].min()))
            max_probe_reach_depth_mm = max(max_probe_reach_depth_mm, float(s_line[near_wall].max()))

        # Check 360-deg bore wall enclosure integrated across full bore depth (handles oblique palmar bevel holes!)
        enc_mask = np.zeros(len(thetas), dtype=bool)
        for s_t in np.linspace(0.8, 9.0, 42):
            for idx_th, th in enumerate(thetas):
                if enc_mask[idx_th]:
                    continue
                d_vec = math.cos(th) * u + math.sin(th) * v
                r_probe = np.array([
                    params.hole_diameter_mm * 0.5 + 0.25,
                    params.hole_diameter_mm * 0.5 + 0.55,
                    params.hole_diameter_mm * 0.5 + 0.85,
                ])
                test_pts = p_i + s_t * n_i + r_probe[:, None] * d_vec[None, :]
                if _eval_phi_trilinear(phi, bmin, params.pitch_mm, test_pts).min() < -0.05:
                    enc_mask[idx_th] = True
            if np.all(enc_mask):
                break
        best_enc = int(enc_mask.sum())
        if best_enc < len(thetas):
            open_rim_holes.append({"id": int(tid), "enclosed": f"{best_enc}/{len(thetas)}"})

    return {
        "sweep_min_clearance_mm": round(sweep_min_vdist, 3),
        "sweep_min_sdf_mm": round(sweep_min_phi, 3),
        "sweep_penetrations": int(sweep_penetrations),
        "datum_land_min_clearance_mm": round(datum_land_min_mm, 3),
        "datum_land_p05_clearance_mm": round(datum_land_p05_mm, 3),
        "sensor_zone_min_clearance_mm": round(sensor_zone_min_mm, 3),
        "sensor_zone_p05_clearance_mm": round(sensor_zone_p05_mm, 3),
        "sensor_zone_median_clearance_mm": round(sensor_zone_med_mm, 3),
        "worst_taxel_standoff": {"id": worst_taxel_id, "min_gap_mm": round(worst_taxel_clearance, 3)},
        "pip_clearance": pip_report,
        "probe_1p6mm_blocked_taxels": blocked_1p6,
        "min_probe_1p6mm_radial_clearance_mm": round(min_axis_dist_mm - 0.80, 3),
        "probe_1p8mm_blocked_taxels": blocked_1p8,
        "min_probe_radial_clearance_mm": round(min_axis_dist_mm - probe_dia_mm * 0.5, 3),
        "min_probe_1p8mm_radial_clearance_mm": round(min_axis_dist_mm - 0.90, 3),
        "max_probe_reach_depth_mm": round(max_probe_reach_depth_mm, 2),
        "open_rim_holes": open_rim_holes,
    }


def _render_shaded_view(
    ax,
    mesh,
    view_dir: np.ndarray,
    up_dir: np.ndarray,
    title: str,
    *,
    taxels_pos: np.ndarray | None = None,
    taxels_nrm: np.ndarray | None = None,
    taxels_ids: list[int] | None = None,
    min_normal_dot: float = 0.25,
    bg_color: str = "#f8fafc",
    base_rgb: tuple[float, float, float] = (0.28, 0.58, 0.88),
) -> None:
    """Orthographic painter-sorted Gouraud-shaded mesh view with optional visible hole ID badges."""
    from matplotlib.collections import PolyCollection

    v_dir = view_dir / np.linalg.norm(view_dir)
    right = np.cross(up_dir, v_dir)
    right /= np.linalg.norm(right)
    up = np.cross(v_dir, right)

    V = mesh.vertices
    F = mesh.faces
    c = V.mean(axis=0)
    Vc = V - c
    u = Vc @ right
    v = Vc @ up
    z = Vc @ v_dir

    v0, v1, v2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(v1 - v0, v2 - v0)
    fn = fn / np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-12)
    facing = fn @ v_dir > -0.05

    light1 = v_dir * 0.72 + up * 0.52 + right * 0.36
    light1 /= np.linalg.norm(light1)
    light2 = v_dir * 0.48 - up * 0.38 - right * 0.55
    light2 /= np.linalg.norm(light2)
    shade = 0.25 + 0.58 * np.clip(fn @ light1, 0.0, 1.0) + 0.22 * np.clip(fn @ light2, 0.0, 1.0)

    F_vis = F[facing]
    order = np.argsort(z[F_vis].mean(axis=1))
    F_ord = F_vis[order]
    s_ord = shade[facing][order]

    polys = np.stack([
        np.column_stack([u[F_ord[:, 0]], v[F_ord[:, 0]]]),
        np.column_stack([u[F_ord[:, 1]], v[F_ord[:, 1]]]),
        np.column_stack([u[F_ord[:, 2]], v[F_ord[:, 2]]]),
    ], axis=1)
    rgb = np.array(base_rgb, dtype=np.float64)
    colors = np.clip(s_ord[:, None] * rgb[None, :] + (s_ord[:, None] ** 4) * 0.22, 0.0, 1.0)
    ax.add_collection(PolyCollection(polys, facecolors=colors, edgecolors="none", antialiaseds=False))

    if taxels_pos is not None and taxels_ids is not None:
        # Show badge only for holes whose outward normal faces this camera (dot > 0.20)
        N_unit = taxels_nrm / np.linalg.norm(taxels_nrm, axis=1, keepdims=True) if taxels_nrm is not None else None
        # Offset badge slightly outward along normal so it sits cleanly over the hole mouth
        P_mouth = taxels_pos + (2.3 * N_unit if N_unit is not None else 0.0)
        Pc = P_mouth - c
        pu = Pc @ right
        pv = Pc @ up
        for idx_t, (tid, tu, tv) in enumerate(zip(taxels_ids, pu, pv)):
            if N_unit is not None and float(N_unit[idx_t] @ v_dir) < min_normal_dot:
                continue
            ax.text(
                tu,
                tv,
                str(tid),
                fontsize=7.2,
                fontweight="bold",
                color="#fef08a",
                ha="center",
                va="center",
                bbox=dict(boxstyle="circle,pad=0.14", fc="#0f172a", ec="#ffffff", lw=0.45, alpha=0.88),
            )

    span = max(u.max() - u.min(), v.max() - v.min()) * 0.58
    ax.set_xlim(-span, span)
    ax.set_ylim(-span, span)
    ax.set_aspect("equal")
    ax.set_facecolor(bg_color)
    ax.set_title(title, fontsize=9.5, fontweight="bold", color="#0f172a", pad=6)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color("#cbd5e1")


def render_hole_id_map(
    *,
    thumb_mesh,
    thumb_P_print: np.ndarray,
    thumb_N: np.ndarray,
    thumb_ids: list[int],
    four_mesh,
    four_P_print: np.ndarray,
    four_N: np.ndarray,
    four_ids: list[int],
    out_png: Path,
) -> None:
    """Render a clean printable 2x5 multi-view Hole-ID Reference Map PNG (Right Hand)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 5, figsize=(21.5, 9.8), facecolor="#ffffff")
    fig.suptitle(
        "Revo3 U21T Right-Hand Fingertip Drill-Jig Hole-ID Reference Map  (Print Mouth-Down, Dorsal Slot = Nail Side)",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
        y=0.98,
    )

    rows = [
        (
            "THUMB 31-Hole Cap (Ø2.10 mm bores)",
            thumb_mesh,
            thumb_P_print,
            thumb_N,
            thumb_ids,
            [
                (np.array([1.0, 0.0, 0.10]), np.array([0.0, 0.0, 1.0]), "Thumb: Palmar Pad (+X)", True, 0.22),
                (np.array([0.10, -1.0, 0.08]), np.array([0.0, 0.0, 1.0]), "Thumb: Index-Side Flank (-Y)", True, 0.22),
                (np.array([0.10, 1.0, 0.08]), np.array([0.0, 0.0, 1.0]), "Thumb: Palm/Wrist Flank (+Y)", True, 0.22),
                (np.array([0.18, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), "Thumb: Tip Apex (+Z)", True, 0.42),
                (np.array([-1.0, -0.22, 0.18]), np.array([0.0, 0.0, 1.0]), "Thumb: Dorsal Fingernail Slot (-X)", False, 0.25),
            ],
            (0.22, 0.56, 0.86),
        ),
        (
            "4-FINGER Universal 21-Hole Cap (Index/Middle/Ring/Little, Ø2.20 mm bores)",
            four_mesh,
            four_P_print,
            four_N,
            four_ids,
            [
                (np.array([1.0, 0.0, 0.08]), np.array([0.0, 0.0, 1.0]), "4-Finger: Palmar Pad (+X)", True, 0.22),
                (np.array([0.10, -1.0, 0.08]), np.array([0.0, 0.0, 1.0]), "4-Finger: Pinky Side (-Y Ulnar)", True, 0.22),
                (np.array([0.10, 1.0, 0.08]), np.array([0.0, 0.0, 1.0]), "4-Finger: Thumb Side (+Y Radial)", True, 0.22),
                (np.array([0.22, 0.0, 1.0]), np.array([-1.0, 0.0, 0.0]), "4-Finger: Tip Apex (+Z)", True, 0.42),
                (np.array([-1.0, -0.22, 0.18]), np.array([0.0, 0.0, 1.0]), "4-Finger: Dorsal Slot (-X Nail)", False, 0.25),
            ],
            (0.16, 0.62, 0.56),
        ),
    ]

    for row_idx, (_, mesh_obj, P_pr, N_pr, ids, views, rgb) in enumerate(rows):
        for col_idx, (vd, ud, title, show_ids, mdot) in enumerate(views):
            _render_shaded_view(
                axes[row_idx, col_idx],
                mesh_obj,
                vd,
                ud,
                title,
                taxels_pos=P_pr if show_ids else None,
                taxels_nrm=N_pr if show_ids else None,
                taxels_ids=ids if show_ids else None,
                min_normal_dot=mdot,
                base_rgb=rgb,
            )

    fig.text(
        0.5,
        0.012,
        "Fit Guide: Align wide dorsal flex slot with fingernail side (-X) and slide smoothly until taxel-free datum lands seat (0.35 mm); "
        "all 115 sensor zones float in a 0.90 mm zero-preload vault. Probe vertically with Ø1.6 mm slim insulated probe (or Ø1.8 mm).",
        ha="center",
        fontsize=9,
        color="#334155",
    )
    plt.subplots_adjust(left=0.015, right=0.985, top=0.915, bottom=0.048, wspace=0.06, hspace=0.16)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=180, facecolor="#ffffff")
    plt.close(fig)


def render_verification_cutaway(
    *,
    thumb_jig_dip,
    thumb_dip,
    thumb_pip_q0,
    thumb_P: np.ndarray,
    thumb_N: np.ndarray,
    thumb_ids: list[int],
    thumb_params: JigDesignParams,
    four_jig_dip,
    four_dip,
    four_pip_q0,
    four_P: np.ndarray,
    four_N: np.ndarray,
    four_ids: list[int],
    four_params: JigDesignParams,
    out_png: Path,
) -> None:
    """Render sagittal (Y=0), axial mid-height, and unwrapped surface-clearance audit figure."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import trimesh

    fig, axes = plt.subplots(2, 3, figsize=(18.5, 10.6), facecolor="#ffffff")
    fig.suptitle(
        "Revo3 U21T Zero-Preload Local-Datum Drill-Jig: Cutaway & Inner-Clearance Heatmap Audit",
        fontsize=13,
        fontweight="bold",
        color="#0f172a",
    )

    items = [
        ("Thumb 31pt", thumb_jig_dip, thumb_dip, thumb_pip_q0, thumb_P, thumb_N, thumb_ids, thumb_params, 16.0),
        ("4-Finger 21pt", four_jig_dip, four_dip, four_pip_q0, four_P, four_N, four_ids, four_params, 13.5),
    ]
    for row, (label, jig, dip, pip, P, N, tids, prm, z_mid) in enumerate(items):
        N_u = N / np.linalg.norm(N, axis=1, keepdims=True)
        # Col 0: Sagittal (Y=0)
        ax = axes[row, 0]
        for m_obj, col, lw, lbl in [
            (dip, "#2563eb", 1.8, "DIP Fingertip CAD"),
            (pip, "#94a3b8", 1.4, "PIP Link (q=0)"),
            (jig, "#059669", 2.0, f"Cap (datum={prm.clearance_mm}mm / vault={prm.sensor_clearance_mm}mm)"),
        ]:
            sec = m_obj.section(plane_origin=[0.0, 0.0, 0.0], plane_normal=[0.0, 1.0, 0.0])
            if sec is not None:
                for ent in sec.entities:
                    pts = sec.vertices[ent.points]
                    ax.plot(pts[:, 0], pts[:, 2], color=col, lw=lw, label=lbl)
                    lbl = None
        for p_i, n_i in zip(P, N_u):
            if abs(p_i[1]) < 3.0:
                p2 = p_i + 5.2 * n_i
                ax.plot([p_i[0], p2[0]], [p_i[2], p2[2]], color="#dc2626", lw=1.2)
                ax.scatter([p_i[0]], [p_i[2]], c="#dc2626", s=18, zorder=5)
        ax.axhline(prm.z_skirt_mm, color="#d97706", ls="--", lw=1.1, label=f"Print Base Z={prm.z_skirt_mm}mm")
        ax.set_title(f"{label}: Sagittal (Y=0) — Datum Stop vs Sensor Vault", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("X: Dorsal (-X)  /  Palmar (+X) [mm]")
        ax.set_ylabel("Z (Distal Tip +Z) [mm]")
        ax.set_aspect("equal")
        ax.set_xlim(-17, 17)
        ax.set_ylim(-2, 39)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.2, loc="lower left")

        # Col 1: Axial (Z = z_mid)
        ax = axes[row, 1]
        for m_obj, col, lw, lbl in [
            (dip, "#2563eb", 1.8, "DIP Fingertip CAD"),
            (jig, "#059669", 2.0, "Zero-Preload Cap"),
        ]:
            sec = m_obj.section(plane_origin=[0.0, 0.0, z_mid], plane_normal=[0.0, 0.0, 1.0])
            if sec is not None:
                for ent in sec.entities:
                    pts = sec.vertices[ent.points]
                    ax.plot(pts[:, 0], pts[:, 1], color=col, lw=lw, label=lbl)
                    lbl = None
        for p_i, n_i in zip(P, N_u):
            if abs(p_i[2] - z_mid) < 1.8:
                p2 = p_i + 4.8 * n_i
                ax.plot([p_i[0], p2[0]], [p_i[1], p2[1]], color="#dc2626", lw=1.2)
                ax.scatter([p_i[0]], [p_i[1]], c="#dc2626", s=18, zorder=5)
        ax.set_title(f"{label}: Axial (Z={z_mid}mm) — Dorsal Datum Rails vs Vault", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("X: Dorsal (-X)  /  Palmar (+X) [mm]")
        ax.set_ylabel("Y [mm]")
        ax.set_aspect("equal")
        ax.set_xlim(-17, 17)
        ax.set_ylim(-16, 16)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper left")

        # Col 2: Unwrapped Fingertip Surface Clearance Heatmap (d_to_jig in mm)
        ax = axes[row, 2]
        dip_s, _ = trimesh.sample.sample_surface(dip, 18000)
        dip_s = dip_s[dip_s[:, 2] >= prm.z_skirt_mm + 0.2]
        jig_s, _ = trimesh.sample.sample_surface(jig, 45000)
        jtree = cKDTree(np.vstack([jig.vertices, jig_s]))
        d_gap = jtree.query(dip_s)[0]
        ang_s = np.degrees(np.arctan2(dip_s[:, 1], dip_s[:, 0]))
        sc = ax.scatter(
            ang_s,
            dip_s[:, 2],
            c=np.clip(d_gap, 0.25, 1.30),
            cmap="RdYlBu",
            vmin=0.25,
            vmax=1.30,
            s=3.5,
            alpha=0.88,
            edgecolors="none",
        )
        ang_p = np.degrees(np.arctan2(P[:, 1], P[:, 0]))
        ax.scatter(ang_p, P[:, 2], facecolors="none", edgecolors="#0f172a", s=72, linewidths=1.2, zorder=6, label="Taxel Centers")
        for tid, ap, zp in zip(tids, ang_p, P[:, 2]):
            ax.text(ap, zp, str(tid), fontsize=6.0, fontweight="bold", color="#0f172a", ha="center", va="center", zorder=7)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
        cb.set_label("Inner Cap-to-Skin Gap [mm]\n(Red/Yel ≈ 0.35mm Datum | Blue ≥ 0.90mm Vault)", fontsize=7.5)
        ax.set_title(f"{label}: Unwrapped Cap-to-Skin Gap (Zero Taxel Preload)", fontsize=9.8, fontweight="bold")
        ax.set_xlabel("Azimuth θ [deg]  (0°=Palmar +X, ±180°=Dorsal -X)")
        ax.set_ylabel("Z [mm]")
        ax.set_xlim(-180, 180)
        ax.set_ylim(prm.z_skirt_mm - 0.5, float(dip.bounds[1, 2]) + 1.0)
        ax.grid(True, alpha=0.25)

    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.96])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_png, dpi=160, facecolor="#ffffff")
    plt.close(fig)


def generate_all_jigs(
    *,
    cad_mesh_dir: Path,
    urdf_path: Path,
    layout_path: Path = DEFAULT_LAYOUT_PATH,
    out_dir: Path = DEFAULT_PROBES_DIR,
    thumb_params: JigDesignParams = THUMB_JIG_PARAMS,
    four_params: JigDesignParams = FOUR_FINGER_JIG_PARAMS,
) -> dict[str, Any]:
    """Generate, verify, export, and visually document both Revo3 U21T fingertip drill-jig STLs."""
    import trimesh

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    layout = json.loads(Path(layout_path).read_text(encoding="utf-8"))
    tree = ET.parse(urdf_path)
    root = tree.getroot()

    def _load_pip_by_q(finger_name: str, T_canon: np.ndarray) -> dict[str, Any]:
        out = {}
        for j in root.findall("joint"):
            if j.find("child").attrib["link"] == f"right_{finger_name}_DIP_Link":
                parent = j.find("parent").attrib["link"]
                xyz = [float(x) * 1000.0 for x in j.find("origin").attrib["xyz"].split()]
                rpy = [float(x) for x in j.find("origin").attrib["rpy"].split()]
                ax = [float(x) for x in j.find("axis").attrib["xyz"].split()]
                pm_base = _load_mesh_mm(cad_mesh_dir / f"right_hand_{parent}.STL")
                T_p_c = trimesh.transformations.euler_matrix(rpy[0], rpy[1], rpy[2], axes="sxyz")
                T_p_c[:3, 3] = xyz
                pm_base.apply_transform(np.linalg.inv(T_p_c))
                for q_deg in (-10.0, 0.0, 15.0, 30.0):
                    pm_q = pm_base.copy()
                    pm_q.apply_transform(trimesh.transformations.rotation_matrix(-np.radians(q_deg), ax))
                    pm_q.apply_transform(T_canon)
                    out[f"q={q_deg:+.0f}deg"] = pm_q
        return out

    # 1. THUMB (rotate +Z_dip palmar -> +X_print, +X_dip flank -> +Y_print, +Y_dip tip -> +Z_print; det=+1)
    R_thumb = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    T_thumb = np.eye(4)
    T_thumb[:3, :3] = R_thumb
    m_thumb = _load_mesh_mm(cad_mesh_dir / "right_hand_right_thumb_DIP_Link.STL")
    m_thumb.apply_transform(T_thumb)
    t_sensors = sorted(layout["fingers"]["thumb"]["sensors"], key=lambda s: s["official_sensor_id"])
    t_ids = [int(s["official_sensor_id"]) for s in t_sensors]
    P_t = (np.array([s["skin_position_dip_m"] for s in t_sensors], dtype=np.float64) * 1000.0) @ R_thumb.T
    N_t = np.array([s["normal_dip"] for s in t_sensors], dtype=np.float64) @ R_thumb.T

    jig_t, meta_t, phi_t, bmin_t = build_jig_mesh(m_thumb, P_t, N_t, thumb_params)
    pip_t = _load_pip_by_q("thumb", T_thumb)
    ver_t = verify_jig_fit(
        jig_mesh_print=jig_t,
        phi=phi_t,
        bmin=bmin_t,
        params=thumb_params,
        dip_mesh=m_thumb,
        pip_meshes_by_q=pip_t,
        taxels_pos=P_t,
        taxels_nrm=N_t,
        taxel_ids=t_ids,
    )
    thumb_stl_path = out_dir / "revo3_jig_thumb_31pt.stl"
    stl_t = _write_binary_stl(
        thumb_stl_path,
        jig_t.vertices[jig_t.faces],
        "Revo3 U21T Thumb 31-Hole Positioning Drill-Jig Cap (mm, print mouth-down)",
    )

    # 2. FOUR-FINGER UNIVERSAL (rotate index by half-angle toward little -> exact upright Y=0 symmetry)
    m_idx_raw = _load_mesh_mm(cad_mesh_dir / "right_hand_right_index_DIP_Link.STL")
    m_lit_raw = _load_mesh_mm(cad_mesh_dir / "right_hand_right_little_DIP_Link.STL")
    R_l2i, _ = _icp_rigid(np.asarray(m_lit_raw.vertices), np.asarray(m_idx_raw.vertices))
    angle, axis, _ = trimesh.transformations.rotation_from_matrix(
        np.block([[R_l2i, np.zeros((3, 1))], [np.zeros((1, 3)), np.ones((1, 1))]])
    )
    R_idx = trimesh.transformations.rotation_matrix(-angle * 0.5, axis)[:3, :3]
    T_idx = np.eye(4)
    T_idx[:3, :3] = R_idx
    m_idx = m_idx_raw.copy()
    m_idx.apply_transform(T_idx)
    f_sensors = sorted(layout["fingers"]["index"]["sensors"], key=lambda s: s["official_sensor_id"])
    f_ids = [int(s["official_sensor_id"]) for s in f_sensors]
    P_f = (np.array([s["skin_position_dip_m"] for s in f_sensors], dtype=np.float64) * 1000.0) @ R_idx.T
    N_f = np.array([s["normal_dip"] for s in f_sensors], dtype=np.float64) @ R_idx.T
    for k, sid in enumerate(f_ids):
        dz = FOUR_FINGER_EMPIRICAL_DZ_MM.get(sid)
        if dz:
            q = P_f[k].copy()
            q[2] += dz
            pts_c, _, tri_idx = trimesh.proximity.closest_point(m_idx, [q])
            P_f[k] = pts_c[0]
            near = np.linalg.norm(m_idx.triangles_center - pts_c[0], axis=1) < 1.5
            if np.any(near):
                n_avg = m_idx.face_normals[near].mean(axis=0)
                n_norm = float(np.linalg.norm(n_avg))
                if n_norm > 1e-9:
                    N_f[k] = n_avg / n_norm
            else:
                N_f[k] = m_idx.face_normals[tri_idx[0]]

    jig_f, meta_f, phi_f, bmin_f = build_jig_mesh(m_idx, P_f, N_f, four_params)
    pip_f = _load_pip_by_q("index", T_idx)
    ver_f = verify_jig_fit(
        jig_mesh_print=jig_f,
        phi=phi_f,
        bmin=bmin_f,
        params=four_params,
        dip_mesh=m_idx,
        pip_meshes_by_q=pip_f,
        taxels_pos=P_f,
        taxels_nrm=N_f,
        taxel_ids=f_ids,
    )
    four_stl_path = out_dir / "revo3_jig_four_finger_21pt.stl"
    stl_f = _write_binary_stl(
        four_stl_path,
        jig_f.vertices[jig_f.faces],
        "Revo3 U21T 4-Finger Universal 21-Hole Drill-Jig Cap (mm, print mouth-down)",
    )

    # 3. Companion Hole-ID Reference Map PNG & Fit-Clearance Cutaway PNG
    P_t_print = P_t.copy()
    P_t_print[:, 2] -= thumb_params.z_skirt_mm
    P_f_print = P_f.copy()
    P_f_print[:, 2] -= four_params.z_skirt_mm
    id_map_path = out_dir / "revo3_jig_hole_id_map.png"
    render_hole_id_map(
        thumb_mesh=jig_t,
        thumb_P_print=P_t_print,
        thumb_N=N_t,
        thumb_ids=t_ids,
        four_mesh=jig_f,
        four_P_print=P_f_print,
        four_N=N_f,
        four_ids=f_ids,
        out_png=id_map_path,
    )

    jig_t_dip = jig_t.copy()
    jig_t_dip.apply_translation([0.0, 0.0, thumb_params.z_skirt_mm])
    jig_f_dip = jig_f.copy()
    jig_f_dip.apply_translation([0.0, 0.0, four_params.z_skirt_mm])
    cutaway_path = out_dir / "revo3_jig_verification_cutaway.png"
    render_verification_cutaway(
        thumb_jig_dip=jig_t_dip,
        thumb_dip=m_thumb,
        thumb_pip_q0=pip_t["q=+0deg"],
        thumb_P=P_t,
        thumb_N=N_t,
        thumb_ids=t_ids,
        thumb_params=thumb_params,
        four_jig_dip=jig_f_dip,
        four_dip=m_idx,
        four_pip_q0=pip_f["q=+0deg"],
        four_P=P_f,
        four_N=N_f,
        four_ids=f_ids,
        four_params=four_params,
        out_png=cutaway_path,
    )

    # 4. Refresh probes & merge unified specs JSON with clean relative filenames
    probe_specs = generate_all_probes(out_dir)
    for key in ("point_1p6mm", "point_1p8mm", "spread_6p0mm"):
        probe_specs["files"][key]["filename"] = Path(probe_specs["files"][key]["path"]).name
        probe_specs["files"][key]["path"] = Path(probe_specs["files"][key]["path"]).name

    probe_specs["schema"] = "revo3_calibration_probes_and_jigs_v2"
    probe_specs["jig_design"] = {
        "four_finger_mold_equivalence": (
            "All 4 fingers (index/middle/ring/little) share the exact same rigid CAD mold "
            "(vertex diff = 0.000 mm, taxel pos diff <= 0.13 mm, identical IDs 1..21) -> print 2 caps total."
        ),
        "zero_preload_datum_architecture": {
            "datum_clearance_mm": thumb_params.clearance_mm,
            "sensor_vault_clearance_mm": thumb_params.sensor_clearance_mm,
            "taxel_keepout_radius_mm": thumb_params.taxel_keepout_radius_mm,
            "thumb_datum_lands": [
                "Twin dorsal fingernail rails + dorsal-tip axial stop crown (x <= -4.6 mm, up to z=34.94 mm, zero fingernail holes)",
                "Proximal ~210-deg rigid base C-collar (z in [9.5, 13.6] mm, x <= +4.5 mm, completely below lowest taxel Z=14.96 mm)",
            ],
            "four_finger_datum_lands": [
                "Twin dorsal fingernail rails + dorsal-tip axial stop crown (x <= -4.2 mm, up to z=30.55 mm)",
                "Proximal ~210-deg rigid hinge C-collar (z in [3.0, 9.4] mm, x <= +3.8 mm: dorsal + ±Y cheeks)",
            ],
        },
        "slip_on_fit_features": [
            "Undercut-free monotonic swept-insertion inner cavity along fingertip axis (zero sweep penetrations)",
            "Spatially-varying zero-preload cavity: 0.35 mm nominal (0.41-0.46 mm measured) locating datum lands on taxel-free housing vs 0.90 mm nominal (0.92-1.19 mm measured) floating vault over ALL 115 taxels",
            "Wide dorsal (-X fingernail side, zero taxels) longitudinal flex-relief slot with circular stress-relief end + 45-deg mouth chamfer",
            "Proximal skirt verified clear of PIP_Link across DIP q in [-10 deg, +30 deg] (zero penetrations)",
            "Guide bores kept un-oversized (Thumb Ø2.10 mm, 4-Finger Ø2.20 mm); paired with Ø1.60 mm slim probe (+0.50/+0.60 mm diametral clearance absorbs FDM hole shrinkage)",
        ],
        "print_settings": {
            "material": "Insulating PETG (preferred for dorsal flex elasticity) or PLA (never carbon-fiber/conductive)",
            "orientation": "Mouth-down (flat proximal skirt Z=0 on build plate, dome apex UP)",
            "nozzle_mm": 0.4,
            "layer_height_mm": 0.12,
            "wall_generator": "Arachne (critical for ~0.42 mm ligament between thumb holes 16 & 22)",
            "wall_loops": 3,
            "supports": "None required (flat Z=0 mouth, gentle smooth internal transitions <= 30 deg)",
            "recommended_probe": "revo3_probe_point_1p6mm.stl (Ø1.60 mm slim tip -> zero reaming needed on un-oversized bores)",
        },
    }
    probe_specs["files"]["jig_thumb_31pt"] = {
        "filename": thumb_stl_path.name,
        "path": thumb_stl_path.name,
        "triangles": stl_t["triangles"],
        "volume_mm3": stl_t["volume_mm3"],
        "bbox_mm": stl_t["bbox_mm"],
        "size_mb": round(thumb_stl_path.stat().st_size / (1024 * 1024), 2),
        "build": meta_t,
        "verification": ver_t,
    }
    probe_specs["files"]["jig_four_finger_21pt"] = {
        "filename": four_stl_path.name,
        "path": four_stl_path.name,
        "triangles": stl_f["triangles"],
        "volume_mm3": stl_f["volume_mm3"],
        "bbox_mm": stl_f["bbox_mm"],
        "size_mb": round(four_stl_path.stat().st_size / (1024 * 1024), 2),
        "build": meta_f,
        "verification": ver_f,
    }
    probe_specs["files"]["jig_hole_id_map"] = {
        "filename": id_map_path.name,
        "path": id_map_path.name,
    }
    probe_specs["files"]["jig_verification_cutaway"] = {
        "filename": cutaway_path.name,
        "path": cutaway_path.name,
    }

    (out_dir / "revo3_probe_specs.json").write_text(
        json.dumps(probe_specs, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return probe_specs


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Revo3 U21T watertight fingertip drill-jig STLs.")
    parser.add_argument(
        "--cad-mesh-dir",
        type=Path,
        default=Path("/home/bingchenzhou/RevoLab/assets/urdf/Tianji_Revo3/meshes"),
        help="Directory containing right_hand_right_*_DIP_Link.STL and PIP_Link.STL meshes",
    )
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("/home/bingchenzhou/RevoLab/assets/urdf/Tianji_Revo3/urdf/Tianji_Revo3_Right.urdf"),
        help="Path to Tianji_Revo3_Right.urdf for PIP clearance verification",
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_PROBES_DIR)
    parser.add_argument("--clearance", type=float, default=0.35, help="Taxel-free datum land clearance (mm)")
    parser.add_argument("--sensor-clearance", type=float, default=0.90, help="Zero-preload sensor vault clearance (mm)")
    parser.add_argument("--hole-thumb", type=float, default=2.10, help="Thumb guide bore diameter (mm)")
    parser.add_argument("--hole-four", type=float, default=2.20, help="4-finger guide bore diameter (mm)")
    args = parser.parse_args()

    t_prm = JigDesignParams(**{
        **asdict(THUMB_JIG_PARAMS),
        "clearance_mm": args.clearance,
        "sensor_clearance_mm": args.sensor_clearance,
        "hole_diameter_mm": args.hole_thumb,
    })
    f_prm = JigDesignParams(**{
        **asdict(FOUR_FINGER_JIG_PARAMS),
        "clearance_mm": args.clearance,
        "sensor_clearance_mm": args.sensor_clearance,
        "hole_diameter_mm": args.hole_four,
    })
    specs = generate_all_jigs(
        cad_mesh_dir=args.cad_mesh_dir,
        urdf_path=args.urdf,
        out_dir=args.out_dir,
        thumb_params=t_prm,
        four_params=f_prm,
    )
    print(json.dumps({
        "thumb": specs["files"]["jig_thumb_31pt"],
        "four_finger": specs["files"]["jig_four_finger_21pt"],
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
