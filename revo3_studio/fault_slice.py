"""Export lightweight, self-contained AI Fault Slice bundles for rapid human-to-Agent diagnosis.

Mirrors the Slide-8 Sim2Real2Sim workflow:
  Human locates an anomaly window on the timeline -> clicks "Export AI Fault Slice" ->
  Revo3 Studio produces a compact bundle (< 2 MB) containing:
    - slice_manifest.json   (provenance, time window, human tags/notes, auto anomaly flags)
    - slice_summary.md      (concise quantitative triage report formatted for instant Agent read)
    - slice_data.npz        (aligned numeric arrays strictly for [t_start, t_end])
    - anomaly_report.json   (per-joint tracking/saturation & per-finger tactile breakdown)
    - keyframes_mosaic.png  (optional matplotlib diagnostic strip if matplotlib is installed)
"""
from __future__ import annotations

import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .hardware_spec import FINGERS, Revo3HandModel
from .trial_loader import LoadedTrial


def _safe_slug(text: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", text).strip("_")[:64] or "slice"


def export_fault_slice(
    trial: LoadedTrial,
    *,
    t_start: float,
    t_end: float,
    out_root: Path,
    tags: Sequence[str] = (),
    note: str = "",
    hand_model: Revo3HandModel | None = None,
) -> dict[str, Any]:
    """Slice a loaded trial to ``[t_start, t_end]`` and write a complete AI diagnosis bundle."""
    if trial.num_frames == 0:
        raise ValueError("Cannot export a fault slice from a 0-frame trial")

    t0 = max(0.0, float(min(t_start, t_end)))
    t1 = min(float(trial.t_s[-1]), float(max(t_start, t_end)))
    mask = (trial.t_s >= t0 - 1e-6) & (trial.t_s <= t1 + 1e-6)
    idx = np.flatnonzero(mask)
    if len(idx) == 0:
        # Fallback to nearest frame
        nearest = int(np.argmin(np.abs(trial.t_s - t0)))
        idx = np.array([nearest], dtype=np.int64)

    ts = trial.t_s[idx]
    q = trial.q_rad[idx]
    u = trial.target_rad[idx]
    dq = trial.dq_rad_s[idx]
    lag = trial.loop_lag_ms[idx]
    cur = trial.current_ma[idx] if trial.current_ma is not None else None
    t_raw = trial.touch_raw[idx] if trial.touch_raw is not None else None
    t_bits = trial.touch_bits[idx] if trial.touch_bits is not None else None
    cmd = trial.command_rad_s[idx] if trial.command_rad_s is not None else None

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    slice_name = f"slice_{stamp}_{_safe_slug(trial.path.stem)}_t{t0:.1f}_{t1:.1f}".replace(".", "p")
    slice_dir = Path(out_root) / slice_name
    slice_dir.mkdir(parents=True, exist_ok=True)

    # Quantitative diagnostics inside slice window
    err_deg = np.rad2deg(u - q)
    abs_err_deg = np.abs(err_deg)
    mean_signed_err = err_deg.mean(axis=0)
    max_abs_err = abs_err_deg.max(axis=0)
    top_err_order = np.argsort(max_abs_err)[::-1][:5]
    top_tracking_joints = [
        {
            "joint": trial.joint_order[int(j)],
            "max_abs_err_deg": round(float(max_abs_err[j]), 2),
            "mean_signed_err_deg": round(float(mean_signed_err[j]), 2),
            "q_min_deg": round(float(np.rad2deg(q[:, j].min())), 2),
            "q_max_deg": round(float(np.rad2deg(q[:, j].max())), 2),
        }
        for j in top_err_order
    ]

    top_current_joints: list[dict[str, Any]] = []
    if cur is not None:
        peak_cur = np.abs(cur).max(axis=0)
        sat_frac = (np.abs(cur) >= 510.0).mean(axis=0)
        for j in np.argsort(peak_cur)[::-1][:5]:
            top_current_joints.append(
                {
                    "joint": trial.joint_order[int(j)],
                    "peak_abs_ma": round(float(peak_cur[j]), 1),
                    "sat85_pct": round(float(sat_frac[j] * 100.0), 1),
                }
            )

    tactile_stats: dict[str, Any] = {}
    if t_bits is not None:
        splits = [0, 31, 52, 73, 94, 115]
        active_per_frame = (t_bits > 0.5).sum(axis=1)
        tactile_stats["blank_frames"] = int((active_per_frame == 0).sum())
        tactile_stats["blank_pct"] = round(float((active_per_frame == 0).mean() * 100.0), 1)
        tactile_stats["mean_active_taxels"] = round(float(active_per_frame.mean()), 2)
        tactile_stats["per_finger"] = {}
        for f_idx, finger in enumerate(FINGERS):
            s0, s1 = splits[f_idx], splits[f_idx + 1]
            fb = t_bits[:, s0:s1] > 0.5
            raw_peak = float(t_raw[:, s0:s1].max()) if t_raw is not None else None
            tactile_stats["per_finger"][finger] = {
                "active_frame_pct": round(float(fb.any(axis=1).mean() * 100.0), 1),
                "mean_active_taxels": round(float(fb.sum(axis=1).mean()), 2),
                "raw_peak_sdk": round(raw_peak, 1) if raw_peak is not None else None,
            }

    dt_ms = np.diff(ts) * 1000.0 if len(ts) > 1 else np.zeros(0)
    timing_stats = {
        "frames": int(len(idx)),
        "duration_s": round(float(ts[-1] - ts[0]), 3) if len(ts) > 1 else 0.0,
        "dt_p50_ms": round(float(np.percentile(dt_ms, 50)), 2) if len(dt_ms) else None,
        "dt_p95_ms": round(float(np.percentile(dt_ms, 95)), 2) if len(dt_ms) else None,
        "dt_max_ms": round(float(dt_ms.max()), 2) if len(dt_ms) else None,
        "loop_lag_max_ms": round(float(lag.max()), 2),
    }

    overlapping_anomalies = [
        a for a in trial.anomalies if not (a["t_end"] < t0 or a["t_start"] > t1)
    ]

    # 1. Save slice_data.npz (including paired PhysX sim & palm/pad arrays when present)
    npz_payload: dict[str, Any] = {
        "t_s": ts,
        "q_rad": q,
        "target_rad": u,
        "dq_rad_s": dq,
        "loop_lag_ms": lag,
        "joint_order": np.asarray(trial.joint_order),
    }
    if cur is not None:
        npz_payload["current_ma"] = cur
    if t_raw is not None:
        npz_payload["touch_raw"] = t_raw
    if t_bits is not None:
        npz_payload["touch_bits"] = t_bits
    if cmd is not None:
        npz_payload["command_rad_s"] = cmd
    if trial.palm_pad_delta:
        for pname, parr in trial.palm_pad_delta.items():
            npz_payload[f"pad_delta_{pname.lower()}"] = parr[idx]
    if trial.anti_windup_count is not None:
        npz_payload["anti_windup_count"] = trial.anti_windup_count[idx]

    sim_window_summary: dict[str, Any] | None = None
    if trial.sim_q_rad is not None:
        sim_q = trial.sim_q_rad[idx]
        npz_payload["sim_q_rad"] = sim_q
        q_diff_deg = np.rad2deg(np.abs(q - sim_q))
        sim_window_summary = {
            "source": trial.sim_paired_source,
            "mean_q_diff_deg": round(float(q_diff_deg.mean()), 2),
            "max_q_diff_deg": round(float(q_diff_deg.max()), 2),
        }
        if trial.sim_touch_bits is not None:
            sim_bits = trial.sim_touch_bits[idx]
            npz_payload["sim_touch_bits"] = sim_bits
            if t_bits is not None and hand_model is not None:
                from .tactile_calibration import evaluate_binary_tactile_parity

                try:
                    sim_window_summary["tactile_parity"] = evaluate_binary_tactile_parity(t_bits, sim_bits, hand_model)
                except Exception:
                    pass
        if trial.sim_obj_speed_rad_s is not None:
            sim_spd = trial.sim_obj_speed_rad_s[idx]
            npz_payload["sim_obj_speed_rad_s"] = sim_spd
            sim_window_summary["mean_obj_speed_rad_s"] = round(float(sim_spd.mean()), 3)
            sim_window_summary["min_obj_speed_rad_s"] = round(float(sim_spd.min()), 3)
        if trial.sim_object is not None:
            sim_tilt = trial.sim_object["tilt_deg"][idx]
            sim_palm = trial.sim_object["palm_contact"][idx]
            npz_payload["sim_obj_tilt_deg"] = sim_tilt
            npz_payload["sim_palm_contact"] = sim_palm
            sim_window_summary["max_obj_tilt_deg"] = round(float(sim_tilt.max()), 2)
            sim_window_summary["palm_contact_frames"] = int(np.sum(sim_palm))

    npz_path = slice_dir / "slice_data.npz"
    np.savez_compressed(npz_path, **npz_payload)

    # 2. Save anomaly_report.json
    report = {
        "window_s": [round(t0, 3), round(t1, 3)],
        "frame_range": [int(idx[0]), int(idx[-1])],
        "timing": timing_stats,
        "init_health": trial.init_health,
        "top_tracking_joints": top_tracking_joints,
        "top_current_joints": top_current_joints,
        "tactile": tactile_stats,
        "sim_window_parity": sim_window_summary,
        "trial_sim_parity": trial.sim_parity_summary,
        "overlapping_anomalies": overlapping_anomalies,
    }
    report_path = slice_dir / "anomaly_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Optional diagnostic mosaic PNG
    mosaic_path = slice_dir / "keyframes_mosaic.png"
    has_mosaic = _render_diagnostic_mosaic(mosaic_path, ts, q, u, cur, t_bits, lag, trial.joint_order, top_tracking_joints)

    # 4. Save slice_manifest.json
    manifest = {
        "schema": "revo3_fault_slice_v1",
        "slice_id": slice_name,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "source_trial_path": str(trial.path),
        "source_format": trial.source_format,
        "task": trial.task,
        "object": trial.object_name,
        "rate_hz": trial.rate_hz,
        "window_s": [round(t0, 3), round(t1, 3)],
        "frame_range": [int(idx[0]), int(idx[-1])],
        "human_tags": list(tags),
        "human_note": note,
        "artifacts": {
            "summary_md": "slice_summary.md",
            "anomaly_report_json": "anomaly_report.json",
            "slice_data_npz": "slice_data.npz",
            "keyframes_mosaic_png": "keyframes_mosaic.png" if has_mosaic else None,
        },
    }
    manifest_path = slice_dir / "slice_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # 5. Save concise slice_summary.md for instant Agent reading
    md_lines = [
        f"# Revo3 Fault Slice: `{slice_name}`",
        "",
        f"- **Source Log**: `{trial.path}` (`{trial.source_format}`)",
        f"- **Task / Object**: `{trial.task}` / `{trial.object_name}` ({trial.rate_hz:.1f} Hz)",
        f"- **Window**: `{t0:.2f}s -> {t1:.2f}s` (frames `{int(idx[0])}..{int(idx[-1])}`, N=`{len(idx)}`)",
        f"- **Human Tags**: `{', '.join(tags) if tags else 'none'}`",
        f"- **Human Note**: {note or '(none)'}",
        "",
        "## 1. Timing & Bus Health",
        f"- dt P50 / P95 / Max: `{timing_stats['dt_p50_ms']}` / `{timing_stats['dt_p95_ms']}` / `{timing_stats['dt_max_ms']}` ms | Max loop lag: `{timing_stats['loop_lag_max_ms']}` ms",
        f"- Init Health: `{json.dumps(trial.init_health, ensure_ascii=False)}`",
        "",
        "## 2. Top-5 Tracking Error Joints",
        "| Joint | Max |Err| (deg) | Mean Signed Err (deg) | q Range (deg) |",
        "|---|---:|---:|---|",
    ]
    for row in top_tracking_joints:
        md_lines.append(
            f"| `{row['joint']}` | {row['max_abs_err_deg']:.2f} | {row['mean_signed_err_deg']:+.2f} | [{row['q_min_deg']:.1f}, {row['q_max_deg']:.1f}] |"
        )
    if top_current_joints:
        md_lines.extend(["", "## 3. Top-5 Peak Current Joints", "| Joint | Peak |I| (mA) | >=85% Sat (%) |", "|---|---:|---:|"])
        for row in top_current_joints:
            md_lines.append(f"| `{row['joint']}` | {row['peak_abs_ma']:.1f} | {row['sat85_pct']:.1f}% |")
    if tactile_stats:
        md_lines.extend(
            [
                "",
                "## 4. Binary Tactile Summary",
                f"- All-blank frames: `{tactile_stats['blank_frames']}/{len(idx)}` (`{tactile_stats['blank_pct']}%`) | Mean active taxels: `{tactile_stats['mean_active_taxels']}` / 115",
                "| Finger | Active Frames (%) | Mean Active Taxels | Peak Raw SDK |",
                "|---|---:|---:|---:|",
            ]
        )
        for f, fs in tactile_stats["per_finger"].items():
            md_lines.append(
                f"| `{f}` | {fs['active_frame_pct']:.1f}% | {fs['mean_active_taxels']:.2f} | {fs['raw_peak_sdk']} |"
            )
    if sim_window_summary is not None:
        md_lines.extend(
            [
                "",
                "## 5. Paired PhysX Real2Sim Alignment (Window)",
                f"- Source: `{sim_window_summary.get('source')}` | Mean/Max |q_sim - q_real|: `{sim_window_summary.get('mean_q_diff_deg')}` / `{sim_window_summary.get('max_q_diff_deg')}` deg",
            ]
        )
        if "mean_obj_speed_rad_s" in sim_window_summary:
            md_lines.append(
                f"- Sim Object ωz (mean/min): `{sim_window_summary['mean_obj_speed_rad_s']}` / `{sim_window_summary['min_obj_speed_rad_s']}` rad/s"
            )
        if "max_obj_tilt_deg" in sim_window_summary:
            md_lines.append(
                f"- Sim Object Max Tilt: `{sim_window_summary['max_obj_tilt_deg']}` deg | Sim Palm Contact Frames: `{sim_window_summary['palm_contact_frames']}/{len(idx)}`"
            )
        tp = sim_window_summary.get("tactile_parity")
        if tp:
            ov = tp["overall"]
            md_lines.append(
                f"- Window Binary Tactile Parity: IoU=`{ov['taxel_iou']}`, F1=`{ov['taxel_f1']}`, Area(Sim/Real)=`{ov['area_ratio_sim_over_real']}x`, Mean CoP Error=`{ov['mean_cop_error_mm']}` mm"
            )
            md_lines.extend(["| Finger | IoU | Area Real/Sim | AFR Gap (Sim-Real) | CoP Err (mm) |", "|---|---:|---:|---:|---:|"])
            for f, fs in tp["per_finger"].items():
                md_lines.append(
                    f"| `{f}` | {fs['iou']:.3f} | {fs['area_real_mean']:.1f} / {fs['area_sim_mean']:.1f} | {fs['afr_gap']:+.3f} | {fs['cop_error_mm']} |"
                )
    if overlapping_anomalies:
        md_lines.extend(["", "## 6. Auto-Detected Anomalies in Window"])
        for a in overlapping_anomalies:
            md_lines.append(f"- **[{a['severity'].upper()}] `{a['type']}`** (`{a['t_start']:.2f}s–{a['t_end']:.2f}s`): {a['message']}")
    summary_path = slice_dir / "slice_summary.md"
    summary_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    return {
        "slice_id": slice_name,
        "slice_dir": str(slice_dir),
        "summary_md": str(summary_path),
        "manifest": manifest,
        "report": report,
    }


def _render_diagnostic_mosaic(
    out_path: Path,
    ts: np.ndarray,
    q: np.ndarray,
    u: np.ndarray,
    cur: np.ndarray | None,
    t_bits: np.ndarray | None,
    lag: np.ndarray,
    joint_order: list[str],
    top_joints: list[dict[str, Any]],
) -> bool:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, axes = plt.subplots(3, 1, figsize=(9.5, 6.4), sharex=True, constrained_layout=True)
    fig.patch.set_facecolor("#11141a")
    for ax in axes:
        ax.set_facecolor("#171b22")
        ax.tick_params(colors="#cbd5e1", labelsize=8)
        ax.grid(True, color="#2a3140", lw=0.6)
        for sp in ax.spines.values():
            sp.set_color("#2a3140")

    # Panel 1: Top-3 worst tracking error joints
    colors = ["#38bdf8", "#f59e0b", "#f43f5e"]
    for c, row in zip(colors, top_joints[:3]):
        j = joint_order.index(row["joint"])
        short = row["joint"].replace("right_", "").replace("_joint", "")
        axes[0].plot(ts, np.rad2deg(u[:, j] - q[:, j]), color=c, lw=1.3, label=f"{short} err")
    axes[0].axhline(0.0, color="#64748b", lw=0.7, ls="--")
    axes[0].set_ylabel("Target - q (deg)", color="#e2e8f0", fontsize=8.5)
    axes[0].set_title("Revo3 Fault Slice Diagnostic Strip", color="#f8fafc", fontsize=10, fontweight="bold")
    axes[0].legend(loc="upper right", fontsize=7.5, facecolor="#11141a", edgecolor="#2a3140", labelcolor="#e2e8f0")

    # Panel 2: Tactile active taxels per finger (or peak current if no tactile)
    if t_bits is not None:
        splits = [0, 31, 52, 73, 94, 115]
        fcolors = ["#ef4444", "#38bdf8", "#22c55e", "#eab308", "#a855f7"]
        for f_idx, (finger, fc) in enumerate(zip(FINGERS, fcolors)):
            cnt = (t_bits[:, splits[f_idx] : splits[f_idx + 1]] > 0.5).sum(axis=1)
            axes[1].plot(ts, cnt, color=fc, lw=1.2, label=finger)
        axes[1].set_ylabel("Active Taxels", color="#e2e8f0", fontsize=8.5)
        axes[1].legend(loc="upper right", ncol=5, fontsize=7.5, facecolor="#11141a", edgecolor="#2a3140", labelcolor="#e2e8f0")
    elif cur is not None:
        axes[1].plot(ts, np.abs(cur).max(axis=1), color="#f97316", lw=1.3, label="Peak |I| (mA)")
        axes[1].axhline(510.0, color="#ef4444", lw=0.8, ls="--", label="85% Sat")
        axes[1].set_ylabel("Current (mA)", color="#e2e8f0", fontsize=8.5)
        axes[1].legend(loc="upper right", fontsize=7.5, facecolor="#11141a", edgecolor="#2a3140", labelcolor="#e2e8f0")
    else:
        axes[1].text(0.5, 0.5, "No tactile or current telemetry in this log", transform=axes[1].transAxes,
                     color="#94a3b8", ha="center", va="center")

    # Panel 3: Frame dt / loop lag
    dt_ms = np.r_[0.0, np.diff(ts) * 1000.0] if len(ts) > 1 else np.zeros_like(ts)
    axes[2].plot(ts, dt_ms, color="#2dd4bf", lw=1.2, label="Sample dt (ms)")
    if lag.max() > 0.1:
        axes[2].plot(ts, lag, color="#fb7185", lw=1.0, ls="--", label="Loop lag (ms)")
    axes[2].set_ylabel("Timing (ms)", color="#e2e8f0", fontsize=8.5)
    axes[2].set_xlabel("Elapsed Time (s)", color="#e2e8f0", fontsize=8.5)
    axes[2].legend(loc="upper right", fontsize=7.5, facecolor="#11141a", edgecolor="#2a3140", labelcolor="#e2e8f0")

    fig.savefig(out_path, dpi=140, facecolor=fig.get_facecolor())
    plt.close(fig)
    return True
