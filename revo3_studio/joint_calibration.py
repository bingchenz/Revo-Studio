"""Offline Revo3 joint affine calibration (offset/scale) and velocity-source audit.

Standalone implementation matching ``deploy/revo3/revo3_deploy/cli/calibrate_revo3_joints.py``
so Revo3 Studio stays fully decoupled from RevoLab while offering one-click offline
joint zero-offset verification and SDK velocity diagnostics.
"""
from __future__ import annotations

import json
import math
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .hardware_spec import DEFAULT_POLICY_JOINT_ORDER, SDK_JOINT_ORDER

DEFAULT_YJL_SDK_SCALE: list[float] = [
    -1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0, 1.0,
    -1.0, 1.0, 1.0, 1.0,
    1.0, 1.0, 1.0, 1.0, 1.0,
]


class CausalVelocityEstimator:
    """Causal sliding-window OLS slope estimator (matches deploy/revo3 CausalPositionVelocityEstimator)."""

    def __init__(self, window_s: float = 0.035, max_samples: int = 32) -> None:
        self.window_s = float(max(window_s, 1e-3))
        self._buf: deque[tuple[float, np.ndarray]] = deque(maxlen=max(4, int(max_samples)))

    def reset(self) -> None:
        self._buf.clear()

    def push(self, t_ns: int, q_rad: np.ndarray) -> np.ndarray:
        t_s = float(t_ns) * 1e-9
        q = np.asarray(q_rad, dtype=np.float64).reshape(-1)
        self._buf.append((t_s, q))
        cutoff = t_s - self.window_s
        while len(self._buf) > 2 and self._buf[0][0] < cutoff:
            self._buf.popleft()
        return self.velocity()

    def velocity(self) -> np.ndarray:
        n = len(self._buf)
        if n == 0:
            return np.zeros(21, dtype=np.float32)
        if n == 1:
            return np.zeros_like(self._buf[0][1], dtype=np.float32)
        ts = np.asarray([item[0] for item in self._buf], dtype=np.float64)
        qs = np.stack([item[1] for item in self._buf], axis=0)
        t_rel = ts - ts[-1]
        dt_span = float(t_rel[-1] - t_rel[0])
        if dt_span < 1e-5:
            return np.zeros(qs.shape[1], dtype=np.float32)
        t_mean = float(t_rel.mean())
        dt = t_rel - t_mean
        denom = float(np.dot(dt, dt))
        if denom < 1e-10:
            return np.zeros(qs.shape[1], dtype=np.float32)
        q_mean = qs.mean(axis=0)
        slope = (dt[:, None] * (qs - q_mean[None, :])).sum(axis=0) / denom
        return slope.astype(np.float32)


def audit_velocity_sources(
    q_rad: np.ndarray,
    vel_sdk_rad_s: np.ndarray,
    t_ns: np.ndarray,
    *,
    window_ms: float = 35.0,
) -> dict[str, Any]:
    """Compare raw SDK velocity vs 20 Hz finite-diff vs causal sliding-window OLS against central-diff ground truth."""
    q = np.asarray(q_rad, dtype=np.float64)
    vel_sdk = np.asarray(vel_sdk_rad_s, dtype=np.float64)
    t_arr = np.asarray(t_ns, dtype=np.int64)
    if len(q) < 10:
        raise ValueError(f"Need at least 10 frames for velocity audit, got {len(q)}")

    dt_med = float(np.median(np.diff(t_arr))) * 1e-9
    k_c = max(1, int(round(0.02 / max(dt_med, 1e-4))))
    if 2 * k_c >= len(q):
        k_c = 1
    dq_true = np.zeros_like(q)
    dt_span = np.clip((t_arr[2 * k_c :] - t_arr[: -2 * k_c]) * 1e-9, 1e-4, None)[:, None]
    dq_true[k_c:-k_c] = (q[2 * k_c :] - q[: -2 * k_c]) / dt_span

    est = CausalVelocityEstimator(window_s=window_ms * 1e-3)
    dq_lin = np.zeros_like(q)
    for i in range(len(q)):
        dq_lin[i] = est.push(int(t_arr[i]), q[i])

    stride = max(1, int(round(0.05 / max(dt_med, 1e-4))))
    q20, t20 = q[::stride], t_arr[::stride]
    dq_fd20 = np.zeros_like(q20)
    if len(q20) > 1:
        dq_fd20[1:] = (q20[1:] - q20[:-1]) / np.clip(np.diff(t20) * 1e-9, 1e-4, None)[:, None]

    true20 = dq_true[::stride]
    sdk20 = vel_sdk[::stride]
    lin20 = dq_lin[::stride]
    moving = np.abs(true20) > 0.05
    if int(moving.sum()) < 5:
        moving = np.ones_like(true20, dtype=bool)

    report: dict[str, Any] = {}
    for name, pred in (
        ("sdk_raw", sdk20),
        ("fd_20hz", dq_fd20),
        (f"causal_linreg_{int(round(window_ms))}ms", lin20),
    ):
        err = pred[moving] - true20[moving]
        report[name] = {
            "rmse_rad_s": round(float(np.sqrt(np.mean(err ** 2))), 4),
            "mae_rad_s": round(float(np.mean(np.abs(err))), 4),
            "p95_rad_s": round(float(np.percentile(np.abs(err), 95)), 4),
            "max_rad_s": round(float(np.max(np.abs(err))), 4),
            "sign_error_pct": round(float(100.0 * np.mean(pred[moving] * true20[moving] < 0)), 2),
        }
    return report


def audit_joint_sweep_jsonl(
    lines: Sequence[str],
    *,
    fit_scale: bool = False,
    window_ms: float = 35.0,
    base_scale_sdk: Sequence[float] | None = None,
    base_offset_sdk: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Parse an unloaded SysID sweep JSONL, audit velocity sources, and fit per-joint affine offset/scale."""
    rows = [json.loads(line) for line in lines if line.strip()]
    if not rows:
        raise ValueError("Empty sweep JSONL")
    header = rows[0]
    if header.get("kind") != "header":
        raise ValueError("Joint calibration expects a SysID sweep JSONL (first line kind=='header')")

    joint_order = list(header.get("joint_names") or DEFAULT_POLICY_JOINT_ORDER)
    frames = [r for r in rows[1:] if r.get("kind") == "frame" and "measured_rad" in r and "target_rad" in r]
    if len(frames) < 15:
        raise ValueError(f"Sweep log has only {len(frames)} valid frames (need >=15)")

    q_pol = np.asarray([r["measured_rad"] for r in frames], dtype=np.float64)
    u_pol = np.asarray([r["target_rad"] for r in frames], dtype=np.float64)
    steady = np.asarray([bool(r.get("steady", False)) for r in frames], dtype=bool)
    vel_pol = np.asarray(
        [(r.get("extra") or {}).get("velocity_policy_rad_s", [0.0] * q_pol.shape[1]) for r in frames],
        dtype=np.float64,
    )
    dt_s = float(header.get("dt_s", 0.01))
    if "measured_monotonic_ns" in (frames[0].get("extra") or {}):
        t_ns = np.asarray([int((r.get("extra") or {})["measured_monotonic_ns"]) for r in frames], dtype=np.int64)
    else:
        t_ns = np.arange(len(frames), dtype=np.int64) * int(round(dt_s * 1e9))

    vel_report = audit_velocity_sources(q_pol, vel_pol, t_ns, window_ms=window_ms)

    scale_sdk = np.asarray(base_scale_sdk or DEFAULT_YJL_SDK_SCALE, dtype=np.float64).copy()
    offset_sdk = np.asarray(base_offset_sdk or ([0.0] * 21), dtype=np.float64).copy()

    pol_idx = {name: i for i, name in enumerate(joint_order)}
    p2s = [pol_idx[name] for name in SDK_JOINT_ORDER]
    u_sdk_ref = u_pol[:, p2s]

    if "sdk_position_rad" in (frames[0].get("extra") or {}):
        q_sdk = np.asarray([(r.get("extra") or {})["sdk_position_rad"] for r in frames], dtype=np.float64)
    else:
        q_sdk = q_pol[:, p2s] * scale_sdk[None, :] + offset_sdk[None, :]

    mask = steady if int(steady.sum()) >= 20 else np.ones(len(q_sdk), dtype=bool)
    new_scale = scale_sdk.copy()
    new_offset = offset_sdk.copy()
    per_joint: list[dict[str, Any]] = []

    for j, jname in enumerate(SDK_JOINT_ORDER):
        y = q_sdk[mask, j]
        x = u_sdk_ref[mask, j]
        travel = float(x.max() - x.min()) if len(x) else 0.0
        before_err = np.rad2deg((y - offset_sdk[j]) / scale_sdk[j] - x)
        if fit_scale and travel >= 0.08:
            xm, ym = float(x.mean()), float(y.mean())
            denom = float(np.sum((x - xm) ** 2))
            if denom > 1e-8:
                slope = float(np.sum((x - xm) * (y - ym)) / denom)
                if slope * scale_sdk[j] > 0.2:
                    new_scale[j] = slope
            new_offset[j] = float(np.median(y - new_scale[j] * x))
        elif travel >= 0.03:
            new_offset[j] = float(np.median(y - new_scale[j] * x))
        after_err = np.rad2deg((y - new_offset[j]) / new_scale[j] - x)
        per_joint.append(
            {
                "sdk_motor": f"M{j}",
                "joint": jname,
                "travel_deg": round(math.degrees(travel), 1),
                "scale": round(float(new_scale[j]), 4),
                "offset_deg": round(math.degrees(float(new_offset[j])), 2),
                "offset_rad": round(float(new_offset[j]), 6),
                "rmse_before_deg": round(float(np.sqrt(np.mean(before_err ** 2))), 2),
                "rmse_after_deg": round(float(np.sqrt(np.mean(after_err ** 2))), 2),
            }
        )

    yaml_doc = {
        "robot": "revo3",
        "hand": "right",
        "source": "revo3_studio_offline_joint_calibration_v1",
        "sim2real_joint_offset": {
            "order": "sdk_joint_order",
            "values": [round(float(v), 6) for v in new_offset],
        },
        "sim2real_joint_scale": {
            "order": "sdk_joint_order",
            "values": [round(float(v), 4) for v in new_scale],
        },
        "sdk_joint_order": list(SDK_JOINT_ORDER),
        "policy_joint_order": list(DEFAULT_POLICY_JOINT_ORDER),
    }

    return {
        "frames": len(frames),
        "steady_frames": int(steady.sum()),
        "velocity_audit": vel_report,
        "per_joint": per_joint,
        "max_offset_deg": round(max(abs(r["offset_deg"]) for r in per_joint), 2),
        "profile_yaml": yaml.safe_dump(yaml_doc, sort_keys=False, allow_unicode=True),
    }
