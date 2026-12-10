"""FastAPI + WebSocket backend for Revo3 Studio (universal Revo3 U21T workbench)."""
from __future__ import annotations

import asyncio
import json
import os
import subprocess
import uuid
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .fault_slice import export_fault_slice
from .hardware_spec import FINGERS, PACKAGE_ROOT, Revo3HandModel
from .live_source import LiveRevo3Manager
from .probe_stl import generate_all_probes
from .revolab_replay_bridge import (
    REPO_ROOT,
    build_replay_command,
    check_revolab_runtime,
    default_replay_output_dir,
)
from .tactile_calibration import (
    BijectionVerificationResult,
    evaluate_binary_tactile_parity,
    export_sensor_map_yaml,
    simulate_finger_press_matrix,
    solve_and_verify_finger_bijection,
    solve_current_referenced_thresholds,
)
from .trial_loader import LoadedTrial, discover_jsonl_files, load_trial_jsonl

STATIC_DIR = Path(__file__).resolve().parent / "static"


class RecordStartRequest(BaseModel):
    task: str = "revo3_u21t_live"
    object_name: str = "cylinder"
    note: str = ""


class EventTagRequest(BaseModel):
    label: str
    detail: str = ""


class ModeSwitchRequest(BaseModel):
    mode: str = "mock"
    port: str | None = None
    slave_id: int = 127


class SliceExportRequest(BaseModel):
    trial_id: str
    t_start: float
    t_end: float
    tags: list[str] = Field(default_factory=list)
    note: str = ""


class BijectionCalibRequest(BaseModel):
    finger: str
    response_matrix: list[list[float]]
    baseline_std: list[float]


class MockBijectionRequest(BaseModel):
    finger: str = "thumb"
    true_psf_sigma_mm: float = 1.7
    inject_swap: bool = False
    seed: int = 42


class ParityCheckRequest(BaseModel):
    trial_id: str
    sim_clearance_mm: float = 1.0
    sim_psf_sigma_mm: float = 1.7
    sim_threshold_ratio: float = 0.25


class RevolabReplayRequest(BaseModel):
    trial_id: str
    mode: str = "target"  # "target" | "kinematic" | "ensemble"
    environment: str | None = None
    low_torque_cfg: str | None = None
    gui: bool = False
    record_video: bool = True


def create_app(
    data_dirs: Sequence[Path] | None = None,
    slices_dir: Path | None = None,
    recordings_dir: Path | None = None,
    probes_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Revo3 Studio — Universal U21T Workbench", version="0.1.0")
    hand_model = Revo3HandModel()

    default_dirs: list[Path] = []
    if data_dirs:
        default_dirs.extend(Path(d) for d in data_dirs)
    else:
        # Auto-discover standard RevoLab real-robot directories if present, plus local recordings
        repo_root = REPO_ROOT
        for cand in (
            PACKAGE_ROOT / "recordings",
            repo_root / "paper/experimental_results/mechanism_analysis/sim2real_sysid_yjl",
            repo_root / "paper/experimental_results/mechanism_analysis/real_grasp_tracking/runs",
            repo_root / "outputs/ctwm/diagnostics/real_deploy",
        ):
            if cand.exists():
                default_dirs.append(cand)

    rec_dir = Path(recordings_dir or (PACKAGE_ROOT / "recordings"))
    rec_dir.mkdir(parents=True, exist_ok=True)
    if rec_dir not in default_dirs:
        default_dirs.insert(0, rec_dir)

    slice_out_dir = Path(slices_dir or (PACKAGE_ROOT / "slices"))
    slice_out_dir.mkdir(parents=True, exist_ok=True)

    probe_out_dir = Path(probes_dir or (PACKAGE_ROOT / "probes"))
    if not (probe_out_dir / "revo3_probe_point_1p8mm.stl").exists():
        generate_all_probes(probe_out_dir)

    live_mgr = LiveRevo3Manager(hand_model, rec_dir)
    trial_cache: dict[str, LoadedTrial] = {}
    calib_results: dict[str, BijectionVerificationResult] = {}
    replay_jobs: dict[str, dict[str, Any]] = {}

    def _refresh_trials(force: bool = False) -> list[dict[str, Any]]:
        if force:
            trial_cache.clear()
        paths = discover_jsonl_files(default_dirs, max_depth=3)
        summaries: list[dict[str, Any]] = []
        for p in paths:
            try:
                cached = next((t for t in trial_cache.values() if t.path == p), None)
                if cached is None:
                    tr = load_trial_jsonl(p)
                    trial_cache[tr.trial_id] = tr
                else:
                    tr = cached
                summaries.append(
                    {
                        "trial_id": tr.trial_id,
                        "title": tr.title,
                        "path": str(tr.path),
                        "source_format": tr.source_format,
                        "created_iso": tr.created_iso,
                        "rate_hz": tr.rate_hz,
                        "duration_s": round(tr.duration_s, 2),
                        "num_frames": tr.num_frames,
                        "status": tr.status,
                        "task": tr.task,
                        "object": tr.object_name,
                        "has_tactile": tr.touch_bits is not None or tr.touch_raw is not None,
                        "has_current": tr.current_ma is not None,
                        "has_paired_sim": tr.sim_paired_source is not None,
                        "has_sim_object": tr.sim_object is not None,
                        "has_sim_video": tr.sim_video_path is not None,
                        "anomaly_count": len(tr.anomalies),
                        "anomaly_badges": tr.anomaly_badges,
                    }
                )
            except Exception:
                continue
        return summaries

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC_DIR / "index.html").read_text(encoding="utf-8")

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/api/meta")
    def get_meta():
        probe_specs_path = probe_out_dir / "revo3_probe_specs.json"
        probe_specs = json.loads(probe_specs_path.read_text()) if probe_specs_path.exists() else {}
        return {
            "version": "0.1.0",
            "hardware": hand_model.export_metadata(),
            "data_dirs": [str(d) for d in default_dirs],
            "slices_dir": str(slice_out_dir),
            "recordings_dir": str(rec_dir),
            "probe_specs": probe_specs,
        }

    # ---------- Workspace 1: Live Console ----------
    @app.post("/api/live/mode")
    async def api_live_mode(req: ModeSwitchRequest):
        return await live_mgr.switch_mode(req.mode, port=req.port, slave_id=req.slave_id)

    @app.post("/api/live/record/start")
    def api_record_start(req: RecordStartRequest):
        return live_mgr.start_recording(task=req.task, object_name=req.object_name, note=req.note)

    @app.post("/api/live/record/stop")
    def api_record_stop():
        res = live_mgr.stop_recording()
        _refresh_trials()
        return res

    @app.post("/api/live/event")
    def api_live_event(req: EventTagRequest):
        return live_mgr.tag_event(req.label, req.detail)

    @app.get("/api/live/thresholds")
    def api_get_thresholds():
        return {"threshold_on": live_mgr.threshold_on, "threshold_off": live_mgr.threshold_off}

    @app.post("/api/live/thresholds")
    def api_set_thresholds(on: float = Query(120.0), off: float = Query(70.0)):
        if off >= on:
            raise HTTPException(status_code=400, detail="threshold_off must be strictly less than threshold_on")
        live_mgr.threshold_on = float(on)
        live_mgr.threshold_off = float(off)
        return {"threshold_on": live_mgr.threshold_on, "threshold_off": live_mgr.threshold_off}

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket):
        await websocket.accept()
        try:
            while True:
                frame = await live_mgr.sample_frame()
                await websocket.send_json(frame)
                await asyncio.sleep(1.0 / max(live_mgr.rate_hz, 5.0))
        except WebSocketDisconnect:
            return

    # ---------- Workspace 2: Replay & Fault Inspector ----------
    @app.get("/api/trials")
    def api_list_trials():
        return {"trials": _refresh_trials()}

    @app.get("/api/trials/{trial_id}")
    def api_get_trial(trial_id: str, max_points: int = Query(1200, ge=100, le=8000)):
        if trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail=f"Unknown trial_id: {trial_id}")

        # Downsample cleanly for responsive browser oscilloscopes if > max_points (e.g. 7510-frame 100Hz sysid)
        n = tr.num_frames
        stride = max(1, (n + max_points - 1) // max_points) if n > 0 else 1
        idx = np.arange(0, n, stride, dtype=np.int64)

        err_deg = np.rad2deg(tr.target_rad - tr.q_rad) if n > 0 else np.zeros((0, 21))
        sim_err_deg = (
            np.rad2deg(tr.sim_q_rad - tr.q_rad)
            if (tr.sim_q_rad is not None and n > 0)
            else None
        )
        per_finger_active = {}
        if tr.touch_bits is not None and n > 0:
            splits = [0, 31, 52, 73, 94, 115]
            for f_i, finger in enumerate(FINGERS):
                per_finger_active[finger] = (
                    (tr.touch_bits[idx, splits[f_i] : splits[f_i + 1]] > 0.5).sum(axis=1).astype(int).tolist()
                )

        sim_total_active = (
            (tr.sim_touch_bits[idx] > 0.5).sum(axis=1).astype(int).tolist()
            if (tr.sim_touch_bits is not None and n > 0)
            else []
        )
        real_total_active = (
            (tr.touch_bits[idx] > 0.5).sum(axis=1).astype(int).tolist()
            if (tr.touch_bits is not None and n > 0)
            else []
        )
        thumb_idx = tr.joint_order.index("right_thumb_MCP_joint") if "right_thumb_MCP_joint" in tr.joint_order else 0

        return {
            "trial_id": tr.trial_id,
            "title": tr.title,
            "path": str(tr.path),
            "source_format": tr.source_format,
            "task": tr.task,
            "object": tr.object_name,
            "rate_hz": tr.rate_hz,
            "duration_s": round(tr.duration_s, 3),
            "num_frames": tr.num_frames,
            "stride": stride,
            "status": tr.status,
            "joint_order": tr.joint_order,
            "init_health": tr.init_health,
            "sim_paired_source": tr.sim_paired_source,
            "sim_parity_summary": tr.sim_parity_summary,
            "has_sim_object": tr.sim_object is not None,
            "has_sim_video": tr.sim_video_path is not None,
            "sim_object_meta": (
                {
                    "shape": tr.sim_object["shape"],
                    "radius_mm": tr.sim_object["radius_mm"],
                    "height_mm": tr.sim_object["height_mm"],
                }
                if tr.sim_object is not None
                else None
            ),
            "anomalies": tr.anomalies,
            "anomaly_badges": tr.anomaly_badges,
            "events": tr.events,
            "series": {
                "frame_indices": idx.tolist(),
                "t_s": np.round(tr.t_s[idx], 4).tolist(),
                "max_abs_err_deg": np.round(np.abs(err_deg[idx]).max(axis=1), 2).tolist() if n else [],
                "thumb_mcp_err_deg": np.round(err_deg[idx, thumb_idx], 2).tolist() if n else [],
                "thumb_mcp_q_real_deg": np.round(np.rad2deg(tr.q_rad[idx, thumb_idx]), 2).tolist() if n else [],
                "thumb_mcp_target_deg": np.round(np.rad2deg(tr.target_rad[idx, thumb_idx]), 2).tolist() if n else [],
                "thumb_mcp_q_sim_deg": (
                    np.round(np.rad2deg(tr.sim_q_rad[idx, thumb_idx]), 2).tolist()
                    if (tr.sim_q_rad is not None and n)
                    else []
                ),
                "real2sim_max_q_diff_deg": (
                    np.round(np.abs(sim_err_deg[idx]).max(axis=1), 2).tolist()
                    if sim_err_deg is not None
                    else []
                ),
                "sim_obj_speed_rad_s": (
                    np.round(tr.sim_obj_speed_rad_s[idx], 3).tolist()
                    if (tr.sim_obj_speed_rad_s is not None and n)
                    else []
                ),
                "real_total_active_taxels": real_total_active,
                "sim_total_active_taxels": sim_total_active,
                "peak_current_ma": (
                    np.round(np.abs(tr.current_ma[idx]).max(axis=1), 1).tolist()
                    if (tr.current_ma is not None and n)
                    else []
                ),
                "loop_lag_ms": np.round(tr.loop_lag_ms[idx], 2).tolist(),
                "command_rad_s": (
                    np.round(tr.command_rad_s[idx], 3).tolist()
                    if (tr.command_rad_s is not None and n)
                    else []
                ),
                "action_rms": (
                    np.round(tr.action_rms[idx], 3).tolist()
                    if (tr.action_rms is not None and n)
                    else []
                ),
                "finger_active_taxels": per_finger_active,
            },
        }

    @app.get("/api/trials/{trial_id}/frame/{frame_idx}")
    def api_get_trial_frame(trial_id: str, frame_idx: int):
        if trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail="Trial not found")
        if tr.num_frames == 0:
            raise HTTPException(status_code=400, detail="Trial has 0 frames")
        k = max(0, min(int(frame_idx), tr.num_frames - 1))
        q_k = tr.q_rad[k]
        u_k = tr.target_rad[k]
        sim_q_k = tr.sim_q_rad[k] if tr.sim_q_rad is not None else None
        sim_obj_frame = None
        if tr.sim_object is not None:
            r6 = tr.sim_object["rot6d"][k]
            c0 = np.asarray(r6[0:3], dtype=np.float64)
            c1 = np.asarray(r6[3:6], dtype=np.float64)
            c2 = np.cross(c0, c1)
            c2 = c2 / max(float(np.linalg.norm(c2)), 1e-8)
            sim_obj_frame = {
                "shape": tr.sim_object["shape"],
                "radius_mm": tr.sim_object["radius_mm"],
                "height_mm": tr.sim_object["height_mm"],
                "center_mm": np.round(tr.sim_object["pos_mm"][k], 2).tolist(),
                "axis_x": np.round(c0, 4).tolist(),
                "axis_y": np.round(c1, 4).tolist(),
                "axis_z": np.round(c2, 4).tolist(),
                "tilt_deg": round(float(tr.sim_object["tilt_deg"][k]), 2),
                "palm_contact": bool(tr.sim_object["palm_contact"][k]),
                "boundary_center_mm": np.round(tr.sim_object["boundary_center_mm"], 2).tolist(),
                "world_z": np.round(tr.sim_object["world_z_in_hand"], 4).tolist(),
            }
        return {
            "frame": k,
            "t_s": round(float(tr.t_s[k]), 4),
            "q_deg": np.round(np.rad2deg(q_k), 2).tolist(),
            "target_deg": np.round(np.rad2deg(u_k), 2).tolist(),
            "sim_q_deg": np.round(np.rad2deg(sim_q_k), 2).tolist() if sim_q_k is not None else None,
            "err_deg": np.round(np.rad2deg(u_k - q_k), 2).tolist(),
            "sim_diff_deg": np.round(np.rad2deg(sim_q_k - q_k), 2).tolist() if sim_q_k is not None else None,
            "dq_rad_s": np.round(tr.dq_rad_s[k], 3).tolist(),
            "current_ma": np.round(tr.current_ma[k], 1).tolist() if tr.current_ma is not None else None,
            "touch_raw_115": np.round(tr.touch_raw[k], 1).tolist() if tr.touch_raw is not None else None,
            "touch_bits_115": [int(b > 0.5) for b in tr.touch_bits[k]] if tr.touch_bits is not None else None,
            "sim_touch_bits_115": [int(b > 0.5) for b in tr.sim_touch_bits[k]] if tr.sim_touch_bits is not None else None,
            "sim_obj_speed_rad_s": round(float(tr.sim_obj_speed_rad_s[k]), 3) if tr.sim_obj_speed_rad_s is not None else None,
            "sim_object": sim_obj_frame,
            "loop_lag_ms": round(float(tr.loop_lag_ms[k]), 2),
            "command_rad_s": round(float(tr.command_rad_s[k]), 3) if tr.command_rad_s is not None else None,
            "fk": hand_model.fk_skeleton_and_taxels(q_k, tr.joint_order),
            "fk_target": hand_model.fk_skeleton_and_taxels(u_k, tr.joint_order),
            "fk_sim": hand_model.fk_skeleton_and_taxels(sim_q_k, tr.joint_order) if sim_q_k is not None else None,
        }

    @app.get("/api/trials/{trial_id}/video")
    def api_get_trial_video(trial_id: str):
        if trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(trial_id)
        if tr is None or tr.sim_video_path is None or not tr.sim_video_path.exists():
            raise HTTPException(status_code=404, detail="No rendered Isaac Sim video for this trial")
        return FileResponse(str(tr.sim_video_path), media_type="video/mp4")

    # ---------- RevoLab Live PhysX Action Replay Bridge ----------
    @app.get("/api/revolab/status")
    def api_revolab_status():
        return check_revolab_runtime(REPO_ROOT)

    @app.post("/api/revolab/replay")
    def api_revolab_replay(req: RevolabReplayRequest):
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail="Trial not found")
        if tr.num_frames == 0 or tr.source_format == "sysid_jsonl":
            raise HTTPException(status_code=400, detail="仅支持含有效策略帧的真机任务数据包进行 PhysX 物体交互复现")

        rt = check_revolab_runtime(REPO_ROOT)
        env_arg = str((REPO_ROOT / req.environment).resolve()) if req.environment else (
            str((REPO_ROOT / rt["default_environment"]).resolve()) if rt["default_environment"] else None
        )
        lt_arg = str((REPO_ROOT / req.low_torque_cfg).resolve()) if req.low_torque_cfg else None
        out_dir = default_replay_output_dir(tr.path, req.mode)
        cmd = build_replay_command(
            tr.path,
            mode=req.mode,
            environment=env_arg,
            low_torque_cfg=lt_arg,
            gui=req.gui,
            record_video=req.record_video,
            output_dir=out_dir,
        )
        cmd_str = " ".join(cmd)
        if not rt["ready"]:
            return {
                "launched": False,
                "reason": rt["diagnosis_zh"],
                "command": cmd_str,
                "runtime": rt,
            }

        job_id = uuid.uuid4().hex[:10]
        log_path = out_dir / "bridge.log"
        out_dir.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(PACKAGE_ROOT) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        log_fh = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_fh, stderr=subprocess.STDOUT, cwd=str(REPO_ROOT), env=env)
        replay_jobs[job_id] = {
            "job_id": job_id,
            "trial_id": tr.trial_id,
            "mode": req.mode,
            "gui": req.gui,
            "proc": proc,
            "log_fh": log_fh,
            "log_path": log_path,
            "command": cmd_str,
        }
        return {"launched": True, "job_id": job_id, "command": cmd_str}

    @app.get("/api/revolab/jobs/{job_id}")
    def api_revolab_job(job_id: str):
        job = replay_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown replay job")
        code = job["proc"].poll()
        status = "running" if code is None else ("completed" if code == 0 else "failed")
        if code is not None and not job["log_fh"].closed:
            job["log_fh"].close()
            if code == 0:
                _refresh_trials(force=True)
        tail = ""
        if job["log_path"].exists():
            lines = job["log_path"].read_text(encoding="utf-8", errors="ignore").splitlines()
            tail = "\n".join(lines[-20:])
        return {
            "job_id": job_id,
            "status": status,
            "returncode": code,
            "trial_id": job["trial_id"],
            "log_tail": tail,
        }

    @app.post("/api/slices/export")
    def api_export_slice(req: SliceExportRequest):
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail="Trial not found")
        try:
            return export_fault_slice(
                tr,
                t_start=req.t_start,
                t_end=req.t_end,
                out_root=slice_out_dir,
                tags=req.tags,
                note=req.note,
                hand_model=hand_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/slices")
    def api_list_slices():
        items = []
        if slice_out_dir.exists():
            for d in sorted(slice_out_dir.iterdir(), reverse=True):
                mp = d / "slice_manifest.json"
                if d.is_dir() and mp.exists():
                    try:
                        items.append(json.loads(mp.read_text(encoding="utf-8")) | {"slice_dir": str(d)})
                    except Exception:
                        continue
        return {"slices": items[:50]}

    # ---------- Workspace 3: Tactile Calibration Lab ----------
    @app.post("/api/calibration/bijection/solve")
    def api_solve_bijection(req: BijectionCalibRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        try:
            res = solve_and_verify_finger_bijection(
                req.finger,
                np.asarray(req.response_matrix, dtype=np.float64),
                np.asarray(req.baseline_std, dtype=np.float64),
                hand_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        calib_results[req.finger] = res
        return res.to_dict()

    @app.post("/api/calibration/bijection/simulate")
    def api_simulate_bijection(req: MockBijectionRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        swap = (2, 14) if req.inject_swap else None
        R_sdk, b_std, true_perm = simulate_finger_press_matrix(
            req.finger,
            hand_model,
            true_psf_sigma_mm=req.true_psf_sigma_mm,
            swap_pair=swap,
            seed=req.seed,
        )
        res = solve_and_verify_finger_bijection(req.finger, R_sdk, b_std, hand_model)
        calib_results[req.finger] = res
        return {
            "result": res.to_dict(),
            "ground_truth_perm_1based": true_perm,
            "injected_swap": list(swap) if swap else None,
            "response_matrix_preview": np.round(R_sdk, 1).tolist(),
        }

    @app.get("/api/calibration/sensor_map.yaml", response_class=PlainTextResponse)
    def api_download_sensor_map():
        if not calib_results:
            raise HTTPException(status_code=400, detail="Run bijection calibration for at least one finger first.")
        return export_sensor_map_yaml(calib_results)

    @app.post("/api/calibration/parity/demo")
    def api_parity_demo(req: ParityCheckRequest):
        """Demonstrate how simulation clearance/PSF inflation vs calibrated PSF changes parity metrics."""
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None or tr.touch_bits is None:
            raise HTTPException(status_code=400, detail="Selected trial has no binary tactile data")
        br = tr.touch_bits
        # Construct an illustrative inflated sim mask (mimicking current clearance/geodesic dilation)
        # vs calibrated PSF mask on the real trial's contact support so user sees exact 4-metric behavior
        splits = [0, 31, 52, 73, 94, 115]
        sim_inflated = np.zeros_like(br)
        sim_calibrated = np.zeros_like(br)
        for idx, finger in enumerate(FINGERS):
            s0, s1 = splits[idx], splits[idx + 1]
            D = hand_model.fingers[finger].dist_matrix_mm
            fb = (br[:, s0:s1] > 0.5).astype(np.float64)
            # Current inflated radius (~8mm geodesic + 1mm clearance proxy)
            dil_r = max(3.5, req.sim_clearance_mm * 5.0)
            sim_inflated[:, s0:s1] = ((fb @ (D <= dil_r).astype(np.float64)) > 0.5).astype(np.float32)
            # Calibrated PSF kernel
            K = np.exp(-0.5 * (D / max(req.sim_psf_sigma_mm, 0.5)) ** 2)
            sim_calibrated[:, s0:s1] = ((fb @ K) >= req.sim_threshold_ratio).astype(np.float32)
        return {
            "note": "Synthetic sensitivity demo comparing over-dilated vs PSF-calibrated binary spread on selected trial; replace with true fixed-cylinder paired sim trace for final sign-off.",
            "inflated_proxy": evaluate_binary_tactile_parity(br, sim_inflated, hand_model),
            "psf_calibrated_proxy": evaluate_binary_tactile_parity(br, sim_calibrated, hand_model),
        }

    @app.get("/api/probes/{probe_name}")
    def api_download_probe(probe_name: str):
        mapping = {
            "point_1p8mm": probe_out_dir / "revo3_probe_point_1p8mm.stl",
            "spread_6p0mm": probe_out_dir / "revo3_probe_spread_6p0mm.stl",
            "specs": probe_out_dir / "revo3_probe_specs.json",
        }
        p = mapping.get(probe_name)
        if p is None or not p.exists():
            raise HTTPException(status_code=404, detail="Probe file not found")
        return FileResponse(path=str(p), filename=p.name)

    return app
