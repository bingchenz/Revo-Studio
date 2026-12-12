"""Universal Revo3 U21T trial loader, schema adapter, and automatic anomaly detector.

Auto-discovers and normalizes:
  1. RevoLab / deploy-revo3 closed-loop policy trials (`record_type == "header" / "frame"`)
  2. Revo3 100 Hz SysID recordings (`kind == "header" / "frame"`)
  3. Revo3 Studio universal recordings (`schema_version == "revo3_studio_v1"`)
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from .hardware_spec import (
    DEFAULT_POLICY_JOINT_ORDER,
    FINGER_TIP_COUNTS,
    FINGER_TIP_MODULE_ID,
    FINGERS,
    SDK_JOINT_ORDER,
)


def _has_collision_active(value: Any) -> bool:
    """Safely interpret collision_active whether scalar bool or 21-element list of bools."""
    if isinstance(value, (list, tuple)):
        return any(bool(x) for x in value)
    if isinstance(value, np.ndarray):
        return bool(np.any(value))
    return bool(value)


@dataclass
class LoadedTrial:
    trial_id: str
    path: Path
    source_format: str  # "policy_jsonl" | "sysid_jsonl" | "studio_jsonl"
    title: str
    created_iso: str
    rate_hz: float
    duration_s: float
    num_frames: int
    status: str
    task: str
    object_name: str
    joint_order: list[str]
    # Canonical time-series arrays (all length T)
    t_s: np.ndarray  # (T,) monotonic elapsed seconds
    q_rad: np.ndarray  # (T, 21) measured joint positions (policy order)
    target_rad: np.ndarray  # (T, 21) issued joint targets (policy order)
    dq_rad_s: np.ndarray  # (T, 21) joint velocities (estimated or SDK)
    current_ma: np.ndarray | None  # (T, 21) motor current in mA (policy order, if logged)
    touch_raw: np.ndarray | None  # (T, 115) raw SDK fingertip values (thumb..little)
    touch_bits: np.ndarray | None  # (T, 115) binary tactile vector
    loop_lag_ms: np.ndarray  # (T,)
    command_rad_s: np.ndarray | None  # (T,)
    action_rms: np.ndarray | None  # (T,)
    # Optional paired Real2Sim simulation replay arrays (aligned to length T when found alongside real log)
    sim_paired_source: str | None = None
    sim_q_rad: np.ndarray | None = None  # (T, 21)
    sim_touch_bits: np.ndarray | None = None  # (T, 115)
    sim_obj_speed_rad_s: np.ndarray | None = None  # (T,)
    sim_object: dict[str, Any] | None = None  # Full 3D object & environment interaction state in hand frame
    sim_video_path: Path | None = None  # Optional Isaac Sim rendered MP4 video
    sim_parity_summary: dict[str, Any] | None = None
    # Additional real-deploy diagnostics (v0.3–v0.4)
    unloaded_touch_baseline: np.ndarray | None = None  # (T0, 115) real unloaded touch_baseline window
    touch_offset_115: np.ndarray | None = None  # (115,) baseline offset in policy taxel order
    touch_delta: np.ndarray | None = None  # (T, 115) baseline-subtracted ΔADC in policy taxel order
    touch_threshold_on: float = 120.0
    touch_threshold_off: float = 70.0
    palm_pad_delta: dict[str, np.ndarray] | None = None  # {Palm, Tpad, Ipad, Mpad, Rpad, Lpad} -> (T,) peak ΔADC
    motor_error_mask: np.ndarray | None = None  # (T,) bool real collision or abnormal non-0x800/0x900 status
    collision_mask: np.ndarray | None = None  # (T,) bool real collision_active latch
    highload_0x900_mask: np.ndarray | None = None  # (T,) bool any joint reporting 0x900 high-load status
    anti_windup_count: np.ndarray | None = None  # (T,) int count of anti-windup clamped joints per frame
    anti_windup_joints: list[list[str]] | None = None
    # Metadata, init health, and auto-detected anomalies
    header: dict[str, Any] = None  # type: ignore[assignment]
    init_health: dict[str, Any] = None  # type: ignore[assignment]
    anomalies: list[dict[str, Any]] = None  # type: ignore[assignment]
    anomaly_badges: list[str] = None  # type: ignore[assignment]
    events: list[dict[str, Any]] = None  # type: ignore[assignment]


def _reorder_to_policy(arr: np.ndarray, src_order: Sequence[str], dst_order: Sequence[str]) -> np.ndarray:
    if list(src_order) == list(dst_order):
        return arr
    idx_map = {name: i for i, name in enumerate(src_order)}
    indices = [idx_map[name] for name in dst_order if name in idx_map]
    if len(indices) != len(dst_order):
        return arr
    return arr[:, indices]


def _extract_sensor_channel_perm(
    header: dict[str, Any],
    stages: dict[str, Any] | None = None,
) -> dict[str, list[int]] | None:
    """Extract optional per-finger 0-based SDK->official channel permutation from init or header."""
    # Priority 1: Real deployment initialization[stage="touch_baseline"].details.sdk_channel_ids_by_module
    tb = (stages or {}).get("touch_baseline") or {}
    ch_by_mod = tb.get("sdk_channel_ids_by_module")
    if isinstance(ch_by_mod, list) and len(ch_by_mod) == len(FINGERS):
        perm_by_finger: dict[str, list[int]] = {}
        ok = True
        for f, ch in zip(FINGERS, ch_by_mod):
            n_exp = FINGER_TIP_COUNTS[f]
            if not isinstance(ch, list) or len(ch) != n_exp:
                ok = False
                break
            ch_int = [int(x) for x in ch]
            if sorted(ch_int) == list(range(1, n_exp + 1)):
                perm_by_finger[f] = [x - 1 for x in ch_int]
            elif sorted(ch_int) == list(range(n_exp)):
                perm_by_finger[f] = ch_int
            else:
                ok = False
                break
        if ok:
            return perm_by_finger
    elif isinstance(ch_by_mod, dict):
        perm_by_finger = {}
        ok = True
        for f in FINGERS:
            mid = FINGER_TIP_MODULE_ID[f]
            ch = ch_by_mod.get(str(mid)) or ch_by_mod.get(mid) or ch_by_mod.get(f)
            n_exp = FINGER_TIP_COUNTS[f]
            if not isinstance(ch, list) or len(ch) != n_exp:
                ok = False
                break
            ch_int = [int(x) for x in ch]
            if sorted(ch_int) == list(range(1, n_exp + 1)):
                perm_by_finger[f] = [x - 1 for x in ch_int]
            elif sorted(ch_int) == list(range(n_exp)):
                perm_by_finger[f] = ch_int
            else:
                ok = False
                break
        if ok:
            return perm_by_finger

    # Priority 2: Header runtime_config / policy_export
    rc = header.get("runtime_config") or {}
    pe = header.get("policy_export") or {}
    candidates = [
        (rc.get("sensor_map") or {}).get("fingers"),
        (pe.get("tactile") or {}).get("fingers"),
        ((pe.get("tactile") or {}).get("sensor_mapping") or {}).get("fingers"),
    ]
    for fdict in candidates:
        if not isinstance(fdict, dict):
            continue
        perm_by_finger = {}
        ok = True
        for f in FINGERS:
            entry = fdict.get(f)
            if isinstance(entry, dict):
                ch = entry.get("sdk_channel_ids_by_official_sensor_id")
            else:
                ch = None
            n_exp = FINGER_TIP_COUNTS[f]
            if not isinstance(ch, list) or len(ch) != n_exp:
                ok = False
                break
            ch_int = [int(x) for x in ch]
            if sorted(ch_int) == list(range(1, n_exp + 1)):
                perm_by_finger[f] = [x - 1 for x in ch_int]
            elif sorted(ch_int) == list(range(n_exp)):
                perm_by_finger[f] = ch_int
            else:
                ok = False
                break
        if ok:
            return perm_by_finger
    return None


def _extract_touch_115(
    row: dict[str, Any],
    sensor_perm: dict[str, list[int]] | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    raw_vec = None
    modules = row.get("touch_modules_sdk_order") or row.get("all_touch_modules_sdk_order")
    if isinstance(modules, dict):
        parts = []
        ok = True
        for f in FINGERS:
            mid = str(FINGER_TIP_MODULE_ID[f])
            vals = modules.get(mid)
            if vals is None:
                vals = modules.get(int(mid))
            if vals is None or len(vals) != FINGER_TIP_COUNTS[f]:
                ok = False
                break
            arr = np.asarray(vals, dtype=np.float32)
            if sensor_perm and f in sensor_perm:
                arr = arr[sensor_perm[f]]
            parts.append(arr)
        if ok:
            raw_vec = np.concatenate(parts, axis=0)

    bits_vec = None
    mi = row.get("model_inputs")
    if isinstance(mi, dict) and "student_tactile_frame" in mi:
        b = np.asarray(mi["student_tactile_frame"], dtype=np.float32).reshape(-1)
        if len(b) == 115:
            bits_vec = b
    elif "touch_bits_115" in row:
        b = np.asarray(row["touch_bits_115"], dtype=np.float32).reshape(-1)
        if len(b) == 115:
            bits_vec = b
    return raw_vec, bits_vec


def _detect_anomalies(
    t_s: np.ndarray,
    q_rad: np.ndarray,
    target_rad: np.ndarray,
    current_ma: np.ndarray | None,
    touch_bits: np.ndarray | None,
    loop_lag_ms: np.ndarray,
    init_health: dict[str, Any],
    joint_order: list[str],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Scan a trial and emit timestamped anomaly spans + concise severity badges."""
    anomalies: list[dict[str, Any]] = []
    badges: list[str] = []
    n = len(t_s)
    if n == 0:
        return anomalies, badges

    # 1. Init pose error check
    q0_err = init_health.get("q0_max_error_deg")
    if q0_err is not None and q0_err >= 3.5:
        badges.append(f"init_err:{q0_err:.1f}deg")
        anomalies.append(
            {
                "type": "init_grasp_error",
                "severity": "warn" if q0_err < 6.0 else "critical",
                "t_start": 0.0,
                "t_end": min(1.0, float(t_s[-1])),
                "frame_start": 0,
                "frame_end": min(20, n - 1),
                "message": f"Initial joint error {q0_err:.2f} deg at grasp handover ({init_health.get('q0_worst_joint', '?')})",
            }
        )

    # 2. Tracking error / saturation spans (|target - q| > 10 deg)
    err_deg = np.rad2deg(np.abs(target_rad - q_rad))
    max_err_per_frame = err_deg.max(axis=1)
    worst_joint_idx = err_deg.argmax(axis=1)
    high_err = max_err_per_frame >= 10.0
    if np.any(high_err):
        frac = float(high_err.mean())
        peak_deg = float(max_err_per_frame.max())
        top_j = joint_order[int(np.bincount(worst_joint_idx[high_err]).argmax())]
        badges.append(f"track_err:{peak_deg:.0f}deg")
        # Group contiguous segments
        anomalies.extend(_contiguous_events(t_s, high_err, "joint_tracking_lag", "warn" if peak_deg < 16 else "critical",
                                            f"Tracking error >=10 deg (peak {peak_deg:.1f} deg, top {top_j}, {frac*100:.0f}% frames)"))

    # 3. Motor current saturation (|I| >= 510 mA = 85% of 600 mA)
    if current_ma is not None and current_ma.size:
        abs_cur = np.abs(current_ma)
        max_cur = abs_cur.max(axis=1)
        sat_mask = max_cur >= 510.0
        if np.any(sat_mask):
            peak_ma = float(max_cur.max())
            badges.append(f"cur_sat:{peak_ma:.0f}mA")
            anomalies.extend(_contiguous_events(t_s, sat_mask, "current_saturation", "critical" if peak_ma >= 570 else "warn",
                                                f"Motor current >= 85% cap (peak {peak_ma:.0f} mA)"))

    # 4. Tactile blank frames & per-finger zero-trigger
    if touch_bits is not None and len(touch_bits) == n:
        active_cnt = (touch_bits > 0.5).sum(axis=1)
        blank = active_cnt == 0
        blank_frac = float(blank.mean())
        if blank_frac >= 0.10:
            badges.append(f"touch_blank:{blank_frac*100:.0f}%")
            anomalies.extend(_contiguous_events(t_s, blank, "tactile_blank", "critical" if blank_frac >= 0.25 else "warn",
                                                f"Zero tactile contact across all 5 fingers ({int(blank.sum())}/{n} frames)"))
        splits = [0, 31, 52, 73, 94, 115]
        for idx, finger in enumerate(FINGERS):
            f_act = int((touch_bits[:, splits[idx] : splits[idx + 1]] > 0.5).any(axis=1).sum())
            if f_act == 0:
                badges.append(f"{finger}_0touch")
                anomalies.append(
                    {
                        "type": "finger_zero_touch",
                        "severity": "critical" if finger == "thumb" else "warn",
                        "t_start": 0.0,
                        "t_end": float(t_s[-1]),
                        "frame_start": 0,
                        "frame_end": n - 1,
                        "message": f"{finger} recorded 0/{n} active binary tactile frames (check threshold/map)",
                    }
                )

    # 5. Bus / timing jitter spikes (dt > 1.5 * nominal or loop_lag > 20 ms)
    dt = np.diff(t_s)
    med_dt = float(np.median(dt)) if len(dt) > 0 else 0.05
    jitter_mask = np.zeros(n, dtype=bool)
    if len(dt) > 0 and med_dt > 1e-4:
        jitter_mask[1:] = dt > max(med_dt * 1.6, 0.025)
    lag_mask = loop_lag_ms >= 20.0
    bus_mask = jitter_mask | lag_mask
    if np.any(bus_mask):
        max_dt_ms = float(dt.max() * 1000.0) if len(dt) else 0.0
        max_lag_ms = float(loop_lag_ms.max())
        badges.append(f"bus_jitter:{max(max_dt_ms, max_lag_ms):.0f}ms")
        anomalies.extend(_contiguous_events(t_s, bus_mask, "bus_timing_jitter", "warn",
                                            f"Bus/loop timing spike (max dt={max_dt_ms:.1f}ms, max lag={max_lag_ms:.1f}ms)"))

    return anomalies, badges[:6]


def _contiguous_events(
    t_s: np.ndarray,
    mask: np.ndarray,
    ev_type: str,
    severity: str,
    message: str,
    max_events: int = 12,
) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        return events
    start = int(idx[0])
    prev = int(idx[0])
    for cur in idx[1:]:
        cur_i = int(cur)
        if cur_i > prev + 2:
            events.append(
                {
                    "type": ev_type,
                    "severity": severity,
                    "t_start": round(float(t_s[start]), 3),
                    "t_end": round(float(t_s[prev]), 3),
                    "frame_start": start,
                    "frame_end": prev,
                    "message": message,
                }
            )
            start = cur_i
        prev = cur_i
    events.append(
        {
            "type": ev_type,
            "severity": severity,
            "t_start": round(float(t_s[start]), 3),
            "t_end": round(float(t_s[prev]), 3),
            "frame_start": start,
            "frame_end": prev,
            "message": message,
        }
    )
    return events[:max_events]


def load_trial_jsonl(path: Path) -> LoadedTrial:
    """Parse any Revo3 policy, SysID, or RevoStudio JSONL recording into a canonical LoadedTrial."""
    path = Path(path).resolve()
    raw_lines = [line for line in path.read_text(encoding="utf-8", errors="replace").splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError(f"Empty JSONL file: {path}")

    rows = [json.loads(line) for line in raw_lines]
    header = rows[0]
    trial_hash = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    trial_id = f"{path.parent.name}__{path.stem}__{trial_hash}"

    # Branch 1: RevoLab / RevoStudio policy format (record_type == header/frame)
    if header.get("record_type") == "header":
        source_format = "studio_jsonl" if str(header.get("schema_version", "")).startswith("revo3_studio") else "policy_jsonl"
        rc = header.get("runtime_config") or {}
        tr = header.get("trial") or {}
        created_ns = header.get("created_unix_ns")
        created_iso = (
            datetime.fromtimestamp(created_ns / 1e9).strftime("%Y-%m-%d %H:%M:%S")
            if isinstance(created_ns, (int, float))
            else datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        )
        rate_hz = float(header.get("rate_hz", 20.0))
        task = str(header.get("task") or rc.get("task") or "revo3_live")
        grasp_cfg = rc.get("grasp") or {}
        object_name = str(grasp_cfg.get("object") or rc.get("object") or tr.get("object") or "unknown")
        footer = rows[-1] if rows[-1].get("record_type") == "footer" else {}
        status = str(footer.get("status") or "completed")

        # Parse initialization stages for Init Health Card
        stages = {r.get("stage"): r.get("details", {}) for r in rows if r.get("record_type") == "initialization"}
        joint_order = list(DEFAULT_POLICY_JOINT_ORDER)
        if "device_joint_limits" in stages and "policy_joint_order" in stages["device_joint_limits"]:
            joint_order = list(stages["device_joint_limits"]["policy_joint_order"])

        init_health: dict[str, Any] = {}
        tb = stages.get("touch_baseline") or {}
        unloaded_touch_baseline: np.ndarray | None = None
        touch_offset_115: np.ndarray | None = None
        touch_th_on = float(tb.get("threshold_on") or rc.get("touch_threshold_on") or 120.0)
        touch_th_off = float(tb.get("threshold_off") or rc.get("touch_threshold_off") or 70.0)
        if tb:
            init_health["touch_threshold_on"] = touch_th_on
            init_health["touch_threshold_off"] = touch_th_off
            init_health["touch_baseline_max_span"] = tb.get("max_observed_span")
            init_health["touch_baseline_frames"] = tb.get("frames")
            raw_un = tb.get("raw_unloaded_policy_order")
            if isinstance(raw_un, list) and len(raw_un) >= 5 and isinstance(raw_un[0], list) and len(raw_un[0]) == 115:
                try:
                    unloaded_touch_baseline = np.asarray(raw_un, dtype=np.float64)
                except Exception:
                    unloaded_touch_baseline = None
            off_sdk = tb.get("offset_sdk")
            if isinstance(off_sdk, list) and len(off_sdk) == 115:
                try:
                    touch_offset_115 = np.asarray(off_sdk, dtype=np.float32)
                except Exception:
                    touch_offset_115 = None
            if touch_offset_115 is None and unloaded_touch_baseline is not None:
                touch_offset_115 = unloaded_touch_baseline.mean(axis=0).astype(np.float32)
        hi = stages.get("hand_initialized") or {}
        if hi and "q_rad" in hi and "q_rad" in grasp_cfg:
            q_init = np.asarray(hi["q_rad"], dtype=np.float64)
            q_tpl = np.asarray(grasp_cfg["q_rad"], dtype=np.float64)
            if q_init.shape == q_tpl.shape:
                errs = np.rad2deg(np.abs(q_init - q_tpl))
                wi = int(errs.argmax())
                init_health["q0_max_error_deg"] = round(float(errs[wi]), 2)
                init_health["q0_mean_error_deg"] = round(float(errs.mean()), 2)
                init_health["q0_worst_joint"] = joint_order[wi] if wi < len(joint_order) else str(wi)
        init_health["grasp_object"] = grasp_cfg.get("object") or object_name
        init_health["grasp_row"] = grasp_cfg.get("row")
        init_health["grasp_scale"] = grasp_cfg.get("scale")

        # MIT PD gains & hardware profile summary
        mit_cfg = rc.get("mit") or {}
        kp_vals = mit_cfg.get("kp")
        kd_vals = mit_cfg.get("kd")
        if isinstance(kp_vals, list) and kp_vals:
            k_arr = [float(x) for x in kp_vals]
            init_health["mit_kp_summary"] = (
                f"{k_arr[0]:.2f}" if max(k_arr) - min(k_arr) < 1e-4 else f"{min(k_arr):.2f}–{max(k_arr):.2f} (M16={k_arr[16]:.2f})" if len(k_arr) > 16 else f"{min(k_arr):.2f}–{max(k_arr):.2f}"
            )
        if isinstance(kd_vals, list) and kd_vals:
            d_arr = [float(x) for x in kd_vals]
            init_health["mit_kd_summary"] = (
                f"{d_arr[0]:.2f}" if max(d_arr) - min(d_arr) < 1e-4 else f"{min(d_arr):.2f}–{max(d_arr):.2f}"
            )
        hw_prof = rc.get("hardware_profile") or {}
        if isinstance(hw_prof, dict) and hw_prof.get("path"):
            init_health["hardware_profile"] = Path(str(hw_prof["path"])).name
        if rc.get("anti_windup_margin_deg") is not None:
            init_health["anti_windup_margin_deg"] = rc.get("anti_windup_margin_deg")
        if rc.get("preload_current_cap_ma") is not None:
            init_health["preload_current_cap_ma"] = rc.get("preload_current_cap_ma")
        arm_st = stages.get("arm_alignment") or {}
        if arm_st:
            init_health["arm_alignment_status"] = arm_st.get("status")
            fp = arm_st.get("final_palm_pose")
            if isinstance(fp, list) and len(fp) >= 6:
                init_health["arm_rotvec"] = [round(float(x), 4) for x in fp[3:6]]
            if arm_st.get("orientation_error_deg") is not None:
                init_health["arm_orient_err_deg"] = round(float(arm_st["orientation_error_deg"]), 3)
        post_tel = stages.get("post_init_telemetry") or stages.get("device_telemetry_init") or {}
        if isinstance(post_tel, dict):
            temps = post_tel.get("motor_temperatures_c") or post_tel.get("temperatures_c")
            if isinstance(temps, list) and temps:
                init_health["init_temp_max_c"] = round(float(max(temps)), 1)

        exp_cfg = rc.get("experiment") or {}
        if exp_cfg.get("method"):
            init_health["method"] = exp_cfg.get("method")
        if tr.get("model_group"):
            init_health["model_group"] = tr.get("model_group")
        if tr.get("pair_id"):
            init_health["pair_id"] = tr.get("pair_id")
        if rc.get("control_substeps") is not None:
            init_health["control_substeps"] = rc.get("control_substeps")
        init_health["velocity_source"] = rc.get("velocity_source", "unknown")

        frames = [r for r in rows if r.get("record_type") == "frame"]
        events = [r for r in rows if r.get("record_type") == "event"]
        n = len(frames)
        if n == 0:
            return LoadedTrial(
                trial_id=trial_id, path=path, source_format=source_format,
                title=f"{path.parent.name}/{path.name}", created_iso=created_iso,
                rate_hz=rate_hz, duration_s=0.0, num_frames=0, status=status,
                task=task, object_name=object_name, joint_order=joint_order,
                t_s=np.zeros(0), q_rad=np.zeros((0, 21)), target_rad=np.zeros((0, 21)),
                dq_rad_s=np.zeros((0, 21)), current_ma=None, touch_raw=None, touch_bits=None,
                loop_lag_ms=np.zeros(0), command_rad_s=None, action_rms=None,
                header=header, init_health=init_health, anomalies=[], anomaly_badges=[f"0_frames:{status}"],
                events=events,
            )

        t_mono = np.asarray([float(r.get("timestamp_monotonic_ns", i * 1e9 / rate_hz)) for i, r in enumerate(frames)], dtype=np.float64)
        t_s = (t_mono - t_mono[0]) * 1e-9
        q_rad = np.asarray([r["measured_policy_pos_rad"] for r in frames], dtype=np.float64)
        target_rad = np.asarray([r["policy_target_rad"] for r in frames], dtype=np.float64)

        dq_list = []
        for i, r in enumerate(frames):
            mi = r.get("model_inputs") or {}
            if "measured_velocity_rad_s" in mi:
                dq_list.append(mi["measured_velocity_rad_s"])
            elif "measured_policy_vel_rad_s" in r:
                dq_list.append(r["measured_policy_vel_rad_s"])
            else:
                dq_list.append([0.0] * q_rad.shape[1])
        dq_rad_s = np.asarray(dq_list, dtype=np.float64)

        # Optional motor current (deploy/revo3 MotorStateSnapshot.current_sdk_ma or RevoStudio recordings)
        cur_list = []
        has_cur = False
        for r in frames:
            mt = r.get("motor_telemetry") or {}
            cur_vec = mt.get("current_sdk_ma")
            if not (isinstance(cur_vec, list) and len(cur_vec) == 21):
                cur_vec = mt.get("currents_ma")
            if not (isinstance(cur_vec, list) and len(cur_vec) == 21):
                cur_vec = r.get("current_sdk_ma")
            if isinstance(cur_vec, list) and len(cur_vec) == 21:
                cur_list.append(cur_vec)
                has_cur = True
            else:
                cur_list.append([0.0] * 21)
        current_ma = (
            _reorder_to_policy(np.asarray(cur_list, dtype=np.float64), SDK_JOINT_ORDER, joint_order)
            if has_cur
            else None
        )

        # Tactile (apply init touch_baseline OR header sensor_map permutation when present)
        sensor_perm = _extract_sensor_channel_perm(header, stages=stages)
        raw_list, bits_list = [], []
        for r in frames:
            rv, bv = _extract_touch_115(r, sensor_perm=sensor_perm)
            if rv is not None:
                raw_list.append(rv)
            if bv is not None:
                bits_list.append(bv)
        touch_raw = np.stack(raw_list, axis=0) if len(raw_list) == n else None
        touch_bits = np.stack(bits_list, axis=0) if len(bits_list) == n else None
        touch_delta = (
            (touch_raw - touch_offset_115[None, :]).astype(np.float32)
            if (touch_raw is not None and touch_offset_115 is not None)
            else None
        )
        # Detect systematic baseline negative-drift channels (ΔADC < -120 for >= 5 frames)
        baseline_neg_drift_list: list[str] = []
        if touch_delta is not None and n >= 5:
            splits_f = [0, 31, 52, 73, 94, 115]
            neg_counts = (touch_delta < -120.0).sum(axis=0)
            for fi, fname in enumerate(FINGERS):
                s0, s1 = splits_f[fi], splits_f[fi + 1]
                for local_i, cnt in enumerate(neg_counts[s0:s1]):
                    if int(cnt) >= 5:
                        baseline_neg_drift_list.append(f"{fname}#{local_i + 1}({int(cnt)}f)")
            if baseline_neg_drift_list:
                init_health["baseline_neg_drift_count"] = len(baseline_neg_drift_list)
                init_health["baseline_neg_drift_channels"] = ", ".join(baseline_neg_drift_list[:8])

        # Dual error summary: real executed tracking residual u[t-1] - q[t] vs current command demand u[t] - q[t]
        if n >= 2:
            track_abs = np.abs(np.rad2deg(target_rad[:-1] - q_rad[1:]))
            cmd_abs = np.abs(np.rad2deg(target_rad - q_rad))
            init_health["track_err_med_deg"] = round(float(np.median(track_abs)), 3)
            init_health["track_err_p95_deg"] = round(float(np.percentile(track_abs, 95)), 3)
            init_health["cmd_demand_p95_deg"] = round(float(np.percentile(cmd_abs, 95)), 3)

        # Palm (M0) + 5 finger-pads (M2/M4/M6/M8/M10) peak delta over baseline
        pad_mids = (("Palm", "0"), ("Tpad", "2"), ("Ipad", "4"), ("Mpad", "6"), ("Rpad", "8"), ("Lpad", "10"))
        all_offs = tb.get("all_touch_modules_offset_sdk") if isinstance(tb.get("all_touch_modules_offset_sdk"), dict) else {}
        palm_pad_delta: dict[str, np.ndarray] | None = None
        if frames and isinstance(frames[0].get("all_touch_modules_sdk_order"), dict):
            pad_bufs: dict[str, list[float]] = {name: [] for name, _ in pad_mids}
            for r in frames:
                am = r.get("all_touch_modules_sdk_order") or {}
                for name, mid in pad_mids:
                    vals = am.get(mid) if isinstance(am, dict) else None
                    if vals is None and isinstance(am, dict):
                        vals = am.get(int(mid))
                    off = all_offs.get(mid) or all_offs.get(int(mid))
                    if isinstance(vals, list) and vals:
                        if isinstance(off, list) and len(off) == len(vals):
                            pk = max(float(v) - float(o) for v, o in zip(vals, off))
                        else:
                            pk = max(float(v) for v in vals)
                        pad_bufs[name].append(pk)
                    else:
                        pad_bufs[name].append(0.0)
            palm_pad_delta = {name: np.asarray(vals, dtype=np.float32) for name, vals in pad_bufs.items()}
            init_health["palm_pad_hit_pct"] = {
                name: round(float((arr > 120.0).mean() * 100.0), 1) for name, arr in palm_pad_delta.items()
            }

        # Motor error codes, real collision_active, 0x900 high-load status, and anti-windup (int OR list)
        err_mask_vals: list[bool] = []
        coll_mask_vals: list[bool] = []
        hl900_mask_vals: list[bool] = []
        aw_counts: list[int] = []
        aw_joints_list: list[list[str]] = []
        has_aw_field = False
        for r in frames:
            mt = r.get("motor_telemetry") or {}
            ec = mt.get("motor_error_code") or []
            ec_ints = [int(x) for x in ec] if isinstance(ec, list) else []
            coll_i = _has_collision_active(mt.get("collision_active", False))
            has_0x900 = any(x == 0x900 for x in ec_ints)
            has_other_fault = any(x not in (0, 0x800, 0x900) for x in ec_ints)
            coll_mask_vals.append(coll_i)
            hl900_mask_vals.append(has_0x900)
            err_mask_vals.append(coll_i or has_other_fault)
            diag = r.get("diagnostics") or {}
            aw = diag.get("anti_windup_clamped_joints")
            if aw is not None:
                has_aw_field = True
                if isinstance(aw, list):
                    jlist = [str(x) for x in aw]
                    aw_counts.append(len(jlist))
                    aw_joints_list.append(jlist)
                elif isinstance(aw, (int, float)):
                    aw_counts.append(max(0, int(aw)))
                    aw_joints_list.append([])
                else:
                    aw_counts.append(0)
                    aw_joints_list.append([])
            else:
                aw_counts.append(0)
                aw_joints_list.append([])
        motor_error_mask = np.asarray(err_mask_vals, dtype=bool)
        collision_mask = np.asarray(coll_mask_vals, dtype=bool)
        highload_0x900_mask = np.asarray(hl900_mask_vals, dtype=bool)
        anti_windup_count = np.asarray(aw_counts, dtype=np.int32) if has_aw_field else None
        anti_windup_joints = aw_joints_list if has_aw_field else None
        if has_aw_field:
            aw_act_f = int((anti_windup_count > 0).sum())
            init_health["anti_windup_active_frames"] = aw_act_f
            init_health["anti_windup_active_pct"] = round(float((anti_windup_count > 0).mean() * 100.0), 1)
        init_health["collision_frames"] = int(collision_mask.sum())
        if bool(highload_0x900_mask.any()):
            init_health["highload_0x900_frames"] = int(highload_0x900_mask.sum())
            init_health["highload_0x900_pct"] = round(float(highload_0x900_mask.mean() * 100.0), 1)
        if bool(motor_error_mask.any()):
            init_health["motor_fault_frames"] = int(motor_error_mask.sum())

        loop_lag_ms = np.asarray([float(r.get("loop_lag_s", 0.0)) * 1000.0 for r in frames], dtype=np.float64)

        cmd_vals, act_rms_vals = [], []
        has_cmd, has_act = False, False
        for r in frames:
            diag = r.get("diagnostics") or {}
            mi = r.get("model_inputs") or {}
            c = diag.get("command_rad_s")
            if c is None and "command_rad_s" in mi:
                c = mi["command_rad_s"][0] if isinstance(mi["command_rad_s"], list) else mi["command_rad_s"]
            if c is not None:
                has_cmd = True
                cmd_vals.append(float(c[0] if isinstance(c, list) else c))
            else:
                cmd_vals.append(0.0)
            a = diag.get("action")
            if isinstance(a, list) and a:
                has_act = True
                act_rms_vals.append(float(np.sqrt(np.mean(np.square(a)))))
            else:
                act_rms_vals.append(0.0)

        command_rad_s = np.asarray(cmd_vals, dtype=np.float64) if has_cmd else None
        action_rms = np.asarray(act_rms_vals, dtype=np.float64) if has_act else None

        # First-second tactile blank count
        if touch_bits is not None:
            first_sec = t_s <= 1.0
            init_health["first_second_blank_frames"] = int(((touch_bits[first_sec] > 0.5).sum(axis=1) == 0).sum())
            init_health["first_second_frames"] = int(first_sec.sum())

        anomalies, badges = _detect_anomalies(
            t_s, q_rad, target_rad, current_ma, touch_bits, loop_lag_ms, init_health, joint_order
        )
        if bool(motor_error_mask.any()):
            badges.insert(0, f"motor_fault:{int(motor_error_mask.sum())}f")
            anomalies.extend(
                _contiguous_events(
                    t_s,
                    motor_error_mask,
                    "motor_fault_or_collision",
                    "critical",
                    f"Real collision latch or abnormal motor fault status ({int(motor_error_mask.sum())}/{n} frames)",
                )
            )
        if bool(highload_0x900_mask.any()):
            badges.append(f"0x900:{int(highload_0x900_mask.sum())}f")
            anomalies.extend(
                _contiguous_events(
                    t_s,
                    highload_0x900_mask,
                    "motor_highload_0x900",
                    "warn",
                    f"Motor status 0x900 high-load / current-clamp diagnostic active ({int(highload_0x900_mask.sum())}/{n} frames; collision={int(collision_mask.sum())})",
                )
            )
        if baseline_neg_drift_list:
            badges.append(f"base_drift:{len(baseline_neg_drift_list)}ch")
            anomalies.append(
                {
                    "type": "baseline_negative_drift",
                    "severity": "warn",
                    "t_start": 0.0,
                    "t_end": round(float(t_s[-1]) if n > 1 else 0.0, 3),
                    "frame_start": 0,
                    "frame_end": max(0, n - 1),
                    "message": f"Baseline offset systematic negative drift (<-120 ΔADC): {', '.join(baseline_neg_drift_list[:6])}",
                }
            )
        if palm_pad_delta is not None and bool((palm_pad_delta["Palm"] > 120.0).any()):
            pmask = palm_pad_delta["Palm"] > 120.0
            badges.append(f"palm_hit:{int(pmask.sum())}f")
            anomalies.extend(
                _contiguous_events(
                    t_s,
                    pmask,
                    "palm_contact_real",
                    "warn",
                    f"Real palm sensor M0 triggered >120 ΔADC ({int(pmask.sum())}/{n} frames)",
                )
            )
        # Auto-attach paired PhysX Real2Sim replay (standardized bridge output OR sibling sim/joints.npz)
        sim_bundle = _load_paired_policy_sim(path, n, q_rad, target_rad, touch_bits)
        sim_src = sim_bundle["source"]
        if sim_src is not None:
            badges.insert(0, "real2sim:paired")
        return LoadedTrial(
            trial_id=trial_id, path=path, source_format=source_format,
            title=f"{path.parent.name}/{path.name}", created_iso=created_iso,
            rate_hz=rate_hz, duration_s=float(t_s[-1]) if n > 1 else 0.0, num_frames=n,
            status=status, task=task, object_name=object_name, joint_order=joint_order,
            t_s=t_s, q_rad=q_rad, target_rad=target_rad, dq_rad_s=dq_rad_s,
            current_ma=current_ma, touch_raw=touch_raw, touch_bits=touch_bits,
            loop_lag_ms=loop_lag_ms, command_rad_s=command_rad_s, action_rms=action_rms,
            sim_paired_source=sim_src, sim_q_rad=sim_bundle["q_sim"], sim_touch_bits=sim_bundle["sim_bits"],
            sim_obj_speed_rad_s=sim_bundle["sim_speed"], sim_object=sim_bundle["sim_object"],
            sim_video_path=sim_bundle["video_path"], sim_parity_summary=sim_bundle["parity"],
            unloaded_touch_baseline=unloaded_touch_baseline,
            touch_offset_115=touch_offset_115,
            touch_delta=touch_delta,
            touch_threshold_on=touch_th_on,
            touch_threshold_off=touch_th_off,
            palm_pad_delta=palm_pad_delta,
            motor_error_mask=motor_error_mask,
            collision_mask=collision_mask,
            highload_0x900_mask=highload_0x900_mask,
            anti_windup_count=anti_windup_count,
            anti_windup_joints=anti_windup_joints,
            header=header, init_health=init_health, anomalies=anomalies, anomaly_badges=badges[:6],
            events=events,
        )

    # Branch 2: SysID unloaded/loaded sweep format (kind == header/frame)
    if header.get("kind") == "header":
        joint_order = list(header.get("joint_names") or DEFAULT_POLICY_JOINT_ORDER)
        dt_s = float(header.get("dt_s", 0.01))
        rate_hz = float(header.get("feedback_hz") or round(1.0 / max(dt_s, 1e-6), 2))
        frames = [r for r in rows if r.get("kind") == "frame" and "measured_rad" in r]
        n = len(frames)
        created_iso = datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S")
        if n == 0:
            raise ValueError(f"SysID log contains 0 frames: {path}")

        t_mono = []
        for i, r in enumerate(frames):
            ex = r.get("extra") or {}
            t_mono.append(float(ex.get("measured_monotonic_ns", i * dt_s * 1e9)))
        t_mono_arr = np.asarray(t_mono, dtype=np.float64)
        t_s = (t_mono_arr - t_mono_arr[0]) * 1e-9

        q_rad = np.asarray([r["measured_rad"] for r in frames], dtype=np.float64)
        target_rad = np.asarray([r["target_rad"] for r in frames], dtype=np.float64)
        dq_rad_s = np.asarray(
            [(r.get("extra") or {}).get("velocity_policy_rad_s", [0.0] * q_rad.shape[1]) for r in frames],
            dtype=np.float64,
        )
        cur_rows = [(r.get("extra") or {}).get("current_sdk_ma") for r in frames]
        current_ma = (
            _reorder_to_policy(np.asarray(cur_rows, dtype=np.float64), SDK_JOINT_ORDER, joint_order)
            if all(isinstance(c, list) and len(c) == 21 for c in cur_rows)
            else None
        )
        loop_lag_ms = np.zeros(n, dtype=np.float64)
        if n > 1:
            dt_actual = np.diff(t_s)
            loop_lag_ms[1:] = np.maximum(0.0, (dt_actual - dt_s) * 1000.0)

        init_health = {
            "mode": header.get("mode", "real"),
            "trajectory_mode": header.get("trajectory_mode", "sysid"),
            "command_hz": header.get("command_hz"),
            "feedback_hz": header.get("feedback_hz"),
        }
        anomalies, badges = _detect_anomalies(
            t_s, q_rad, target_rad, current_ma, None, loop_lag_ms, init_health, joint_order
        )
        sim_src, sim_q = _load_paired_sysid_sim(path, t_s, q_rad, header)
        if sim_src is not None:
            badges.insert(0, "real2sim:paired")
        return LoadedTrial(
            trial_id=trial_id, path=path, source_format="sysid_jsonl",
            title=f"{path.parent.name}/{path.name}", created_iso=created_iso,
            rate_hz=rate_hz, duration_s=float(t_s[-1]) if n > 1 else 0.0, num_frames=n,
            status=str(rows[-1].get("kind", "completed")),
            task=f"sysid:{header.get('trajectory_mode', 'sweep')}",
            object_name="unloaded", joint_order=joint_order,
            t_s=t_s, q_rad=q_rad, target_rad=target_rad, dq_rad_s=dq_rad_s,
            current_ma=current_ma, touch_raw=None, touch_bits=None,
            loop_lag_ms=loop_lag_ms, command_rad_s=None, action_rms=None,
            sim_paired_source=sim_src, sim_q_rad=sim_q,
            header=header, init_health=init_health, anomalies=anomalies, anomaly_badges=badges[:6],
            events=[],
        )

    raise ValueError(f"Unrecognized JSONL schema in {path}")


def _compute_tilt_deg(rot6d: np.ndarray, world_z: np.ndarray) -> np.ndarray:
    """Compute object Z-axis tilt angle (deg) relative to world vertical axis in hand frame."""
    c0 = rot6d[:, 0:3]
    c1 = rot6d[:, 3:6]
    c2 = np.cross(c0, c1)
    c2_norm = np.linalg.norm(c2, axis=1, keepdims=True)
    c2 = c2 / np.maximum(c2_norm, 1e-8)
    wz = np.asarray(world_z, dtype=np.float64).reshape(1, 3)
    wz = wz / max(float(np.linalg.norm(wz)), 1e-8)
    cos_ang = np.clip(np.abs(np.sum(c2 * wz, axis=1)), 0.0, 1.0)
    return np.rad2deg(np.arccos(cos_ang))


def _compute_parity_summary(
    env_id: int,
    q_real: np.ndarray,
    u_real: np.ndarray,
    sim_q: np.ndarray,
    sim_u: np.ndarray | None,
    real_bits: np.ndarray | None,
    sim_bits: np.ndarray | None,
    align_offset: int,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "env_id": env_id,
        "align_offset": align_offset,
        "mean_q_diff_deg": round(float(np.rad2deg(np.abs(q_real - sim_q)).mean()), 2),
        "max_q_diff_deg": round(float(np.rad2deg(np.abs(q_real - sim_q)).max()), 2),
    }
    if sim_u is not None and len(u_real) > 1:
        n_chk = min(len(u_real) - 1, len(sim_u) - 1)
        out["target_align_err_deg"] = round(float(np.rad2deg(np.abs(u_real[:n_chk] - sim_u[:n_chk])).max()), 4)
    if real_bits is not None and sim_bits is not None and real_bits.shape == sim_bits.shape:
        br = (real_bits > 0.5).astype(np.float64)
        bs = (sim_bits > 0.5).astype(np.float64)
        tp = float(np.sum((br == 1) & (bs == 1)))
        fp = float(np.sum((br == 0) & (bs == 1)))
        fn = float(np.sum((br == 1) & (bs == 0)))
        a_r = float(br.sum(axis=1).mean())
        a_s = float(bs.sum(axis=1).mean())
        out.update(
            {
                "taxel_iou": round(tp / max(tp + fp + fn, 1.0), 4),
                "taxel_f1": round((2.0 * tp) / max(2.0 * tp + fp + fn, 1.0), 4),
                "mean_active_real": round(a_r, 2),
                "mean_active_sim": round(a_s, 2),
                "area_ratio_sim_over_real": round(a_s / max(a_r, 1e-6), 2),
                "afr_real_pct": round(float((br.sum(axis=1) > 0).mean() * 100.0), 1),
                "afr_sim_pct": round(float((bs.sum(axis=1) > 0).mean() * 100.0), 1),
            }
        )
    return out


def _pad_slice(arr: np.ndarray, start: int, length: int) -> np.ndarray:
    """Slice ``arr[start : start + length]`` and pad tail with last element if 1 frame short."""
    end = min(arr.shape[0], start + length)
    chunk = arr[start:end]
    if chunk.shape[0] < length and chunk.shape[0] > 0:
        pad_n = length - chunk.shape[0]
        pad = np.repeat(chunk[-1:], pad_n, axis=0)
        chunk = np.concatenate([chunk, pad], axis=0)
    return chunk


def _load_paired_policy_sim(
    real_path: Path,
    n_frames: int,
    q_real: np.ndarray,
    target_rad: np.ndarray,
    real_bits: np.ndarray | None,
) -> dict[str, Any]:
    """Auto-load paired PhysX Real2Sim replay (bridge NPZ first, fallback to sibling sim/joints.npz)."""
    empty: dict[str, Any] = {
        "source": None,
        "q_sim": None,
        "sim_bits": None,
        "sim_speed": None,
        "sim_object": None,
        "video_path": None,
        "parity": None,
    }
    if n_frames == 0:
        return empty

    # Priority 1: Standardized RevoLab bridge output (`real2sim_replay/<stem>_*/real2sim_replay.npz`)
    bridge_root = real_path.parent / "real2sim_replay"
    if bridge_root.exists():
        cands = sorted(
            bridge_root.glob(f"{real_path.stem}_*/real2sim_replay.npz"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for npz_p in cands:
            try:
                d = np.load(npz_p)
                meta_p = npz_p.parent / "replay_meta.json"
                meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
                sim_q = _pad_slice(np.asarray(d["q_sim"], dtype=np.float64), 0, n_frames)
                sim_u = _pad_slice(np.asarray(d["u_sim"], dtype=np.float64), 0, n_frames) if "u_sim" in d else None
                sim_bits = _pad_slice(np.asarray(d["sim_touch_bits"], dtype=np.float32), 0, n_frames) if "sim_touch_bits" in d else None
                sim_spd = _pad_slice(np.asarray(d["object_speed_z"], dtype=np.float64), 0, n_frames) if "object_speed_z" in d else None
                sim_obj = None
                if "object_pos_h_mm" in d and "object_rot6d_h" in d:
                    pos_mm = _pad_slice(np.asarray(d["object_pos_h_mm"], dtype=np.float64), 0, n_frames)
                    rot6d = _pad_slice(np.asarray(d["object_rot6d_h"], dtype=np.float64), 0, n_frames)
                    wz = np.asarray(d["world_z_in_hand"], dtype=np.float64) if "world_z_in_hand" in d else np.array([0.9063, 0.0, 0.4226])
                    bc = np.asarray(d["boundary_center_mm"], dtype=np.float64) if "boundary_center_mm" in d else pos_mm[0]
                    palm = _pad_slice(np.asarray(d["palm_contact"], dtype=bool), 0, n_frames) if "palm_contact" in d else np.zeros(n_frames, dtype=bool)
                    sim_obj = {
                        "shape": str(meta.get("object_shape", "cylinder")),
                        "radius_mm": float(meta.get("object_radius_mm", 30.0)),
                        "height_mm": float(meta.get("object_height_mm", 60.0)),
                        "pos_mm": pos_mm,
                        "rot6d": rot6d,
                        "tilt_deg": _compute_tilt_deg(rot6d, wz),
                        "boundary_center_mm": bc,
                        "world_z_in_hand": wz,
                        "palm_contact": palm,
                    }
                vid = (npz_p.parent / meta["video_file"]) if meta.get("video_file") else None
                if vid is not None and not vid.exists():
                    vid = None
                mode_lbl = meta.get("mode", "target")
                parity = _compute_parity_summary(
                    int(meta.get("best_env_id", 0)), q_real, target_rad, sim_q, sim_u, real_bits, sim_bits, 0
                )
                parity["mode"] = mode_lbl
                # Also compute causal time-aligned parity: sim[k] vs real[k+1] (matching deploy log order read-then-send)
                if real_bits is not None and sim_bits is not None and len(real_bits) >= 3 and len(sim_bits) >= 3:
                    br_al = (real_bits[1:] > 0.5).astype(np.float64)
                    bs_al = (sim_bits[:-1] > 0.5).astype(np.float64)
                    tp_a = float(np.sum((br_al == 1) & (bs_al == 1)))
                    fp_a = float(np.sum((br_al == 0) & (bs_al == 1)))
                    fn_a = float(np.sum((br_al == 1) & (bs_al == 0)))
                    parity["time_aligned_taxel_iou"] = round(tp_a / max(tp_a + fp_a + fn_a, 1.0), 4)
                    parity["time_aligned_area_ratio"] = round(
                        float(bs_al.sum(axis=1).mean()) / max(float(br_al.sum(axis=1).mean()), 1e-6), 2
                    )
                    parity["time_aligned_q_rmse_deg"] = round(
                        float(np.sqrt(np.mean(np.rad2deg(q_real[1:] - sim_q[:-1]) ** 2))), 2
                    )
                # Parse replay physics/tactile provenance from replay_meta.json + session_raw/environment_input.yaml
                env_yaml_p = npz_p.parent / "session_raw" / "environment_input.yaml"
                low_torque_meta = meta.get("low_torque_cfg")
                env_name = Path(str(meta.get("environment") or "")).parent.name if meta.get("environment") else None
                replay_clearance_mm = None
                replay_tactile_profile = None
                replay_mass_kg = None
                if env_yaml_p.exists():
                    try:
                        ey = yaml.safe_load(env_yaml_p.read_text(encoding="utf-8")) or {}
                        ts_cfg = ey.get("tactile_sensing") or {}
                        if ts_cfg.get("tactile_surface_clearance") is not None:
                            replay_clearance_mm = round(float(ts_cfg["tactile_surface_clearance"]) * 1000.0, 2)
                        if ts_cfg.get("profile"):
                            replay_tactile_profile = str(ts_cfg["profile"])
                        lt_cfg = ey.get("low_torque_sysid") or {}
                        if lt_cfg.get("object_mass_kg") is not None:
                            replay_mass_kg = float(lt_cfg["object_mass_kg"])
                    except Exception:
                        pass
                parity["replay_low_torque_cfg"] = str(low_torque_meta) if low_torque_meta else None
                parity["replay_env_name"] = env_name
                parity["replay_tactile_profile"] = replay_tactile_profile
                parity["replay_clearance_mm"] = replay_clearance_mm
                parity["replay_mass_kg"] = replay_mass_kg
                mismatch_notes: list[str] = []
                if not low_torque_meta:
                    mismatch_notes.append("low_torque_cfg=null (旧高力矩/默认200g环境，非30–60g低力矩配置)")
                elif replay_mass_kg is not None and replay_mass_kg >= 0.15:
                    mismatch_notes.append(f"回放物体质量 {replay_mass_kg*1000:.0f}g 与 30–60g 真机域不一致")
                if mode_lbl == "kinematic":
                    mismatch_notes.append("kinematic 强写关节角可能与仿真物体轨迹产生几何穿模")
                if mismatch_notes:
                    parity["physics_mismatch_warning"] = "；".join(mismatch_notes)
                return {
                    "source": f"RevoLab ({mode_lbl} · env #{meta.get('best_env_id', 0)})",
                    "q_sim": sim_q,
                    "sim_bits": sim_bits,
                    "sim_speed": sim_spd,
                    "sim_object": sim_obj,
                    "video_path": vid,
                    "parity": parity,
                }
            except Exception:
                continue

    # Priority 2: Legacy sibling PhysX replay (`sim/joints.npz`, `sim/groups.json`, `sim/phase_traces.npz`)
    sim_dir = real_path.parent / "sim"
    grp_path = sim_dir / "groups.json"
    j_path = sim_dir / "joints.npz"
    pt_path = sim_dir / "phase_traces.npz"
    tr_path = sim_dir / "traces.npz"
    if not (grp_path.exists() and j_path.exists()):
        return empty
    try:
        groups = json.loads(grp_path.read_text(encoding="utf-8"))
        env_ids = groups.get(real_path.stem)
        if not env_ids:
            return empty
        env_id = int(env_ids[0])
        j_data = np.load(j_path)
        q_all = j_data["q"]  # (T_sim, N_env, 21)
        u_all = j_data["u"] if "u" in j_data else None

        # Auto-select exact 0-frame-offset alignment (replay.py logs u BEFORE applying action -> offset = hold + 1 = 61!)
        base_off = q_all.shape[0] - n_frames
        if base_off < 0:
            return empty
        offset = base_off
        if u_all is not None and base_off + 1 < u_all.shape[0] and n_frames > 2:
            n_cmp = min(n_frames - 1, u_all.shape[0] - (base_off + 1))
            err0 = float(np.abs(target_rad[:n_cmp] - u_all[base_off : base_off + n_cmp, env_id, :]).max())
            err1 = float(np.abs(target_rad[:n_cmp] - u_all[base_off + 1 : base_off + 1 + n_cmp, env_id, :]).max())
            if err1 < err0:
                offset = base_off + 1

        sim_q = _pad_slice(np.asarray(q_all[:, env_id, :], dtype=np.float64), offset, n_frames)
        sim_u = _pad_slice(np.asarray(u_all[:, env_id, :], dtype=np.float64), offset, n_frames) if u_all is not None else None

        sim_bits = None
        sim_speed = None
        sim_obj = None
        if pt_path.exists():
            pt = np.load(pt_path)
            if "public_bits" in pt:
                sim_bits = _pad_slice(np.asarray(pt["public_bits"][:, env_id, :], dtype=np.float32), offset, n_frames)
            elif "clean_bits" in pt:
                sim_bits = _pad_slice(np.asarray(pt["clean_bits"][:, env_id, :], dtype=np.float32), offset, n_frames)
            if "speed" in pt:
                sim_speed = _pad_slice(np.asarray(pt["speed"][:, env_id], dtype=np.float64).reshape(-1), offset, n_frames)

            # Extract full 3D object pose + environment reference frame from TransitionCapture state [63:72]
            if "state" in pt and pt["state"].shape[-1] >= 72:
                st = _pad_slice(np.asarray(pt["state"][:, env_id, :], dtype=np.float64), offset, n_frames)
                pos_mm = st[:, 63:66] * 1000.0
                rot6d = st[:, 66:72]
                wz = (
                    np.asarray(pt["boundary_tilt_reference"][min(offset, pt["boundary_tilt_reference"].shape[0] - 1), env_id], dtype=np.float64)
                    if "boundary_tilt_reference" in pt
                    else np.array([0.9063, 0.0, 0.4226], dtype=np.float64)
                )
                bc = (
                    np.asarray(pt["boundary_center"][min(offset, pt["boundary_center"].shape[0] - 1), env_id], dtype=np.float64) * 1000.0
                    if "boundary_center" in pt
                    else pos_mm[0].copy()
                )
                cohort_names = ("cylinder", "hex_prism", "capsule", "ball", "cube")
                geom_id = int(pt["geometry"][env_id]) if "geometry" in pt else 0
                shape = cohort_names[geom_id] if 0 <= geom_id < len(cohort_names) else "cylinder"
                scale_levels = (0.9, 1.0, 1.1)
                sz_id = int(pt["size"][env_id]) if "size" in pt else 1
                scale = scale_levels[sz_id] if 0 <= sz_id < len(scale_levels) else 1.0
                radius_mm, height_mm = (30.0 * scale, 60.0 * scale) if shape == "cylinder" else (32.5 * scale, 45.0 * scale)
                env_yaml = sim_dir / "environment_input.yaml"
                if env_yaml.exists():
                    try:
                        import yaml
                        ey = yaml.safe_load(env_yaml.read_text(encoding="utf-8")) or {}
                        ro = (ey.get("rotation_objects") or {}).get(shape) or {}
                        if "radius_m" in ro:
                            radius_mm = float(ro["radius_m"]) * 1000.0 * scale
                        if "height_m" in ro:
                            height_mm = float(ro["height_m"]) * 1000.0 * scale
                    except Exception:
                        pass
                palm = np.zeros(n_frames, dtype=bool)
                if tr_path.exists():
                    tr_npz = np.load(tr_path)
                    if "palm_contact" in tr_npz:
                        palm = _pad_slice(np.asarray(tr_npz["palm_contact"][:, env_id], dtype=bool), offset, n_frames)
                sim_obj = {
                    "shape": shape,
                    "radius_mm": round(radius_mm, 2),
                    "height_mm": round(height_mm, 2),
                    "pos_mm": pos_mm,
                    "rot6d": rot6d,
                    "tilt_deg": _compute_tilt_deg(rot6d, wz),
                    "boundary_center_mm": bc,
                    "world_z_in_hand": wz,
                    "palm_contact": palm,
                }

        parity = _compute_parity_summary(env_id, q_real, target_rad, sim_q, sim_u, real_bits, sim_bits, offset)
        parity["mode"] = "target"
        return {
            "source": f"PhysX 历史回放 (env #{env_id})",
            "q_sim": sim_q,
            "sim_bits": sim_bits,
            "sim_speed": sim_speed,
            "sim_object": sim_obj,
            "video_path": None,
            "parity": parity,
        }
    except Exception:
        return empty


def _load_paired_sysid_sim(
    real_path: Path,
    t_real: np.ndarray,
    q_real: np.ndarray,
    real_header: dict[str, Any],
) -> tuple[str | None, np.ndarray | None]:
    """Auto-load sibling SysID simulation (`sim100.jsonl` / `sim20.jsonl`) interpolated to real timestamps."""
    stem = real_path.stem
    cand_name = stem.replace("real", "sim", 1) + ".jsonl" if stem.startswith("real") else None
    if not cand_name:
        return None, None
    cand = real_path.parent / cand_name
    if not cand.exists():
        return None, None
    try:
        rows = [json.loads(l) for l in cand.read_text(encoding="utf-8", errors="ignore").splitlines() if l.strip()]
        if not rows or rows[0].get("kind") != "header":
            return None, None
        frames = [r for r in rows[1:] if r.get("kind") == "frame" and "measured_rad" in r]
        if len(frames) < 2:
            return None, None
        q_sim_raw = np.asarray([r["measured_rad"] for r in frames], dtype=np.float64)
        if q_sim_raw.shape[1] != q_real.shape[1]:
            return None, None
        # Interpolate sim trace onto real frame progression (matching normalized span when sim has subset frames)
        t_sim = np.asarray(
            [(r.get("extra") or {}).get("sim_time_s", i * float(rows[0].get("dt_s", 0.01))) for i, r in enumerate(frames)],
            dtype=np.float64,
        )
        t_sim = t_sim - t_sim[0]
        if t_sim[-1] < t_real[-1] * 0.5:
            # Sim file covers a shorter prefix (e.g. 15s subset); align on matching t_s <= t_sim[-1]
            sim_q = np.full_like(q_real, np.nan)
            valid = t_real <= t_sim[-1] + 1e-6
            for d in range(q_real.shape[1]):
                sim_q[valid, d] = np.interp(t_real[valid], t_sim, q_sim_raw[:, d])
            # Fill tail with last value so FK never gets NaN
            if not np.all(valid):
                last_idx = int(np.flatnonzero(valid)[-1]) if np.any(valid) else 0
                sim_q[~valid] = sim_q[last_idx]
        else:
            sim_q = np.empty_like(q_real)
            for d in range(q_real.shape[1]):
                sim_q[:, d] = np.interp(t_real, t_sim, q_sim_raw[:, d])
        return cand.name, sim_q
    except Exception:
        return None, None


def discover_jsonl_files(search_roots: Sequence[Path], max_depth: int = 3) -> list[Path]:
    """Bounded, symlink-safe discovery of Revo3 JSONL recordings (protects HDD IO)."""
    found: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        root = Path(root)
        if not root.exists():
            continue
        if root.is_file() and root.suffix == ".jsonl":
            rp = root.resolve()
            if rp not in seen:
                seen.add(rp)
                found.append(rp)
            continue

        def _walk(cur: Path, depth: int) -> None:
            if depth > max_depth:
                return
            try:
                entries = sorted(cur.iterdir())
            except OSError:
                return
            for entry in entries:
                if entry.is_symlink():
                    continue
                if entry.is_dir():
                    if entry.name in (".git", "__pycache__", "node_modules", ".worktrees", "sim", "paired", "touch", "real2sim_replay"):
                        continue
                    _walk(entry, depth + 1)
                elif entry.is_file() and entry.suffix == ".jsonl":
                    if entry.name in ("memory.jsonl", "stage2_supervised_memory.jsonl"):
                        continue
                    if entry.stat().st_size < 128:
                        continue
                    # Quick header sniff to ensure it's a Revo3 trial/sysid log
                    try:
                        first_line = entry.open("r", encoding="utf-8", errors="ignore").readline()
                        hdr = json.loads(first_line)
                        if hdr.get("record_type") == "header" or (hdr.get("kind") == "header" and hdr.get("mode") == "real"):
                            rp = entry.resolve()
                            if rp not in seen:
                                seen.add(rp)
                                found.append(rp)
                    except Exception:
                        continue

        _walk(root, 0)
    found.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return found
