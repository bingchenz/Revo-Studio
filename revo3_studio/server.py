"""FastAPI + WebSocket backend for Revo3 Studio (universal Revo3 U21T workbench)."""
from __future__ import annotations

import asyncio
import hashlib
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

from . import __version__ as STUDIO_VERSION
from .fault_slice import export_fault_slice
from .hardware_spec import FINGER_TIP_COUNTS, FINGERS, PACKAGE_ROOT, Revo3HandModel
from .joint_calibration import audit_joint_sweep_jsonl
from .live_source import LiveRevo3Manager, parse_profile_yaml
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
    export_tactile_thresholds_yaml,
    simulate_finger_press_matrix,
    solve_and_verify_finger_bijection,
    solve_current_referenced_thresholds,
    solve_per_finger_current_thresholds,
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
    baudrate: int = 5000000
    backend: str = "revo3"
    profile_path: str | None = None
    tail_path: str | None = None


class TrialUploadRequest(BaseModel):
    filename: str
    content: str


class JointAuditRequest(BaseModel):
    trial_id: str | None = None
    jsonl_content: str | None = None
    fit_scale: bool = False
    window_ms: float = 35.0


class RealParityRequest(BaseModel):
    trial_id: str


class ApplySolvedThresholdsRequest(BaseModel):
    use_per_taxel: bool = True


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


class LiveCapturePointRequest(BaseModel):
    finger: str
    official_sensor_id: int
    window_frames: int = 20


class LiveCalibFingerRequest(BaseModel):
    finger: str


class LiveDeletePointRequest(BaseModel):
    finger: str
    official_sensor_id: int


class PulseConfigRequest(BaseModel):
    enabled: bool = True
    finger: str | None = None
    trigger_th: float = 100.0
    release_ratio: float = 0.40


class LiveCommitPulseRequest(BaseModel):
    finger: str
    official_sensor_id: int
    pulse: dict[str, Any] | None = None


class CalibrationPoseRequest(BaseModel):
    pose: str
    duration_s: float = 1.0


class MockBijectionRequest(BaseModel):
    finger: str = "thumb"
    true_psf_sigma_mm: float = 1.7
    inject_swap: bool = False
    seed: int = 42


class ThresholdSolveRequest(BaseModel):
    unloaded_adc: list[list[float]]
    loaded_adc: list[list[float]]
    motor_current_ma: list[float]
    contact_current_delta_ma: float = 45.0


class ThresholdFromTrialRequest(BaseModel):
    trial_id: str
    unloaded_seconds: float = 1.0
    contact_current_delta_ma: float = 45.0


class ParityCheckRequest(BaseModel):
    trial_id: str
    inflated_radius_mm: float = 8.0
    sim_clearance_mm: float | None = None
    sim_psf_sigma_mm: float = 1.7
    sim_threshold_ratio: float = 0.35


class RevolabReplayRequest(BaseModel):
    trial_id: str
    mode: str = "target"  # "target" | "kinematic" | "ensemble"
    environment: str | None = None
    low_torque_cfg: str | None = None
    gui: bool = False
    record_video: bool = False
    tactile_gui_vis: bool = False
    gui_hold_s: float = 30.0
    max_frames: int | None = None


def create_app(
    data_dirs: Sequence[Path] | None = None,
    slices_dir: Path | None = None,
    recordings_dir: Path | None = None,
    probes_dir: Path | None = None,
) -> FastAPI:
    app = FastAPI(title="Revo3 Studio — Universal U21T Workbench", version=STUDIO_VERSION)
    hand_model = Revo3HandModel()

    default_dirs: list[Path] = []
    if data_dirs:
        default_dirs.extend(Path(d) for d in data_dirs)
    else:
        repo_root = REPO_ROOT
        for cand in (
            PACKAGE_ROOT / "recordings",
            repo_root / "outputs/ctwm/diagnostics/real_deploy",
            repo_root / "paper/experimental_results/mechanism_analysis/sim2real_sysid_yjl",
            repo_root / "paper/experimental_results/mechanism_analysis/real_grasp_tracking/runs",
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
    demo_calib_results: dict[str, BijectionVerificationResult] = {}
    live_calib_sessions: dict[str, dict[str, Any]] = {}
    last_solved_thresholds: dict[str, Any] = {}
    replay_jobs: dict[str, dict[str, Any]] = {}

    calib_state_path = rec_dir / "calibration_state.json"

    def _session_matrix_sha256(finger: str) -> str | None:
        sess = live_calib_sessions.get(finger)
        n_taxels = FINGER_TIP_COUNTS[finger]
        if not sess or len(sess.get("rows") or {}) < n_taxels:
            return None
        try:
            mat = np.asarray([sess["rows"][i] for i in range(1, n_taxels + 1)], dtype=np.float64)
            return hashlib.sha256(np.round(mat, 3).astype(np.float64).tobytes()).hexdigest()[:16]
        except Exception:
            return None

    def _save_calib_state() -> None:
        payload = {
            "schema": "revo3_studio_calib_state_v2",
            "studio_version": STUDIO_VERSION,
            "live_sessions": {
                f: {
                    "rows": {str(k): v for k, v in sess["rows"].items()},
                    "baseline_std": sess["baseline_std"],
                    "baseline_id": sess.get("baseline_id"),
                    "events": {str(k): v for k, v in (sess.get("events") or {}).items()},
                    "history": list(sess.get("history") or [])[-40:],
                }
                for f, sess in live_calib_sessions.items()
            },
            "calib_results": {
                f: {
                    "finger": r.finger,
                    "module_id": r.module_id,
                    "n_taxels": r.n_taxels,
                    "sdk_channel_ids_1based": r.sdk_channel_ids_1based,
                    "passed": r.passed,
                    "solver_version": r.solver_version,
                    "matrix_sha256": r.matrix_sha256,
                    "gate_bijection": r.gate_bijection,
                    "gate_snr_and_separation": r.gate_snr_and_separation,
                    "gate_spatial_monotonicity": r.gate_spatial_monotonicity,
                    "min_snr": r.min_snr,
                    "min_separation_ratio": r.min_separation_ratio,
                    "spearman_r_dist_crosstalk": r.spearman_r_dist_crosstalk,
                    "fitted_psf_sigma_mm": r.fitted_psf_sigma_mm,
                    "psf_fit_r2": r.psf_fit_r2,
                    "psf_fit_r2_offdiag": r.psf_fit_r2_offdiag,
                    "reciprocal_pair_count": r.reciprocal_pair_count,
                    "sigma_hit_bound": r.sigma_hit_bound,
                    "direct_hit_count": r.direct_hit_count,
                    "flagged_official_ids": r.flagged_official_ids,
                    "per_taxel_diagnostics": r.per_taxel_diagnostics,
                    "local_coupling_pairs": r.local_coupling_pairs,
                    "gain_summary": r.gain_summary,
                }
                for f, r in calib_results.items()
            },
            "last_solved_thresholds": last_solved_thresholds,
        }
        tmp = calib_state_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(calib_state_path)

    def _load_calib_state() -> None:
        if not calib_state_path.exists():
            return
        try:
            raw = json.loads(calib_state_path.read_text(encoding="utf-8"))
        except Exception:
            return
        for f, sess in (raw.get("live_sessions") or {}).items():
            if f in FINGERS and isinstance(sess, dict):
                rows_int = {int(k): v for k, v in (sess.get("rows") or {}).items()}
                events_int = {int(k): v for k, v in (sess.get("events") or {}).items()} if isinstance(sess.get("events"), dict) else {}
                live_calib_sessions[f] = {
                    "rows": rows_int,
                    "baseline_std": sess.get("baseline_std") or [1.0] * FINGER_TIP_COUNTS[f],
                    "baseline_id": sess.get("baseline_id"),
                    "events": events_int,
                    "history": [int(x) for x in (sess.get("history") or [])],
                }
        for f, rd in (raw.get("calib_results") or {}).items():
            if f in FINGERS and isinstance(rd, dict):
                try:
                    res = BijectionVerificationResult(
                        finger=str(rd["finger"]),
                        module_id=int(rd["module_id"]),
                        n_taxels=int(rd["n_taxels"]),
                        sdk_channel_ids_1based=[int(x) for x in rd["sdk_channel_ids_1based"]],
                        passed=bool(rd["passed"]),
                        gate_bijection=bool(rd["gate_bijection"]),
                        gate_snr_and_separation=bool(rd["gate_snr_and_separation"]),
                        gate_spatial_monotonicity=bool(rd["gate_spatial_monotonicity"]),
                        min_snr=float(rd["min_snr"]),
                        min_separation_ratio=float(rd["min_separation_ratio"]),
                        spearman_r_dist_crosstalk=float(rd["spearman_r_dist_crosstalk"]),
                        fitted_psf_sigma_mm=float(rd["fitted_psf_sigma_mm"]),
                        psf_fit_r2=float(rd["psf_fit_r2"]),
                        flagged_official_ids=[int(x) for x in rd.get("flagged_official_ids") or []],
                        per_taxel_diagnostics=list(rd.get("per_taxel_diagnostics") or []),
                        local_coupling_pairs=list(rd.get("local_coupling_pairs") or []),
                        gain_summary=dict(rd.get("gain_summary") or {}),
                        psf_fit_r2_offdiag=float(rd.get("psf_fit_r2_offdiag", 0.0)),
                        reciprocal_pair_count=int(rd.get("reciprocal_pair_count", 0)),
                        sigma_hit_bound=bool(rd.get("sigma_hit_bound", False)),
                        direct_hit_count=int(rd.get("direct_hit_count", 0)),
                        matrix_sha256=str(rd.get("matrix_sha256") or ""),
                        solver_version=str(rd.get("solver_version") or "legacy"),
                    )
                    calib_results[f] = res
                    if res.passed:
                        live_mgr.apply_sensor_map(f, res.sdk_channel_ids_1based)
                except Exception:
                    continue
        if isinstance(raw.get("last_solved_thresholds"), dict):
            last_solved_thresholds.update(raw["last_solved_thresholds"])

    _load_calib_state()

    # Single-producer latest-frame-wins WebSocket fan-out (loop-safe, zero backpressure deadlock, zero duplicate polling)
    ws_subs: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()
    ws_task_holder: dict[str, asyncio.Task[None] | None] = {"task": None}

    def _put_latest(q: asyncio.Queue[dict[str, Any]], item: dict[str, Any]) -> None:
        if q.full():
            try:
                q.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            q.put_nowait(item)
        except asyncio.QueueFull:
            pass

    async def _broadcast_loop() -> None:
        producer_loop = asyncio.get_running_loop()
        try:
            while ws_subs:
                try:
                    frame = await live_mgr.sample_frame()
                except Exception as exc:
                    frame = {
                        "seq": live_mgr._frame_seq,
                        "mode": live_mgr.mode,
                        "error": f"采集异常: {exc}",
                        "resources": live_mgr._read_system_resources(),
                    }
                for sub_loop, q in list(ws_subs):
                    if sub_loop.is_closed():
                        ws_subs.discard((sub_loop, q))
                        continue
                    if sub_loop is producer_loop:
                        _put_latest(q, frame)
                    else:
                        try:
                            sub_loop.call_soon_threadsafe(_put_latest, q, frame)
                        except RuntimeError:
                            ws_subs.discard((sub_loop, q))
                if not ws_subs:
                    break
                await asyncio.sleep(1.0 / max(live_mgr.rate_hz, 5.0))
        except asyncio.CancelledError:
            return

    def _refresh_trials(force: bool = False) -> list[dict[str, Any]]:
        if force:
            trial_cache.clear()
        # Re-check REPO_ROOT real_deploy directory dynamically in case user synced logs while server is running
        if not data_dirs:
            dyn_real = REPO_ROOT / "outputs/ctwm/diagnostics/real_deploy"
            if dyn_real.exists() and dyn_real not in default_dirs:
                default_dirs.append(dyn_real)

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
                        "grasp_scale": (tr.init_health or {}).get("grasp_scale"),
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
            "version": "0.3.0",
            "hardware": hand_model.export_metadata(),
            "data_dirs": [str(d) for d in default_dirs],
            "slices_dir": str(slice_out_dir),
            "recordings_dir": str(rec_dir),
            "probe_specs": probe_specs,
        }

    @app.get("/api/docs/guide", response_class=PlainTextResponse)
    def api_docs_guide():
        guide_path = PACKAGE_ROOT / "docs/USER_GUIDE_ZH.md"
        if guide_path.exists():
            return guide_path.read_text(encoding="utf-8")
        return "# Revo3 Studio 使用指南\n未找到 docs/USER_GUIDE_ZH.md。"

    # ---------- Workspace 1: Live Console ----------
    @app.get("/api/live/profiles")
    def api_live_profiles():
        profiles: list[dict[str, Any]] = [
            {
                "name": "内置 YJL 默认 (MPR=-1, 零偏=0)",
                "path": "",
                "nonzero_offsets_deg": {},
                "flipped_joints": ["little_MPR", "ring_MPR", "middle_MPR", "index_MPR"],
            }
        ]
        cfg_dir = REPO_ROOT / "deploy/revo3/config"
        if cfg_dir.exists():
            for p in sorted(cfg_dir.glob("revo3_right*.yaml")):
                if "tactile" in p.name or "sensor_map" in p.name:
                    continue
                try:
                    info = parse_profile_yaml(p)
                    profiles.append(
                        {
                            "name": p.name,
                            "path": str(p.resolve()),
                            "nonzero_offsets_deg": info["nonzero_offsets_deg"],
                            "baudrate": info["baudrate"],
                            "slave_id": info["slave_id"],
                        }
                    )
                except Exception:
                    continue
        return {"active_profile": live_mgr.profile_name, "active_path": live_mgr.profile_path or "", "profiles": profiles}

    @app.get("/api/live/health")
    async def api_live_health():
        return await live_mgr.read_device_health_snapshot()

    @app.get("/api/live/tail_candidates")
    def api_tail_candidates():
        paths = discover_jsonl_files(default_dirs, max_depth=3)[:25]
        return {
            "active_tail_path": str(live_mgr.tail_path) if live_mgr.tail_path else None,
            "candidates": [
                {"name": f"{p.parent.name}/{p.name}", "path": str(p), "size_kb": round(p.stat().st_size / 1024.0, 1)}
                for p in paths
            ],
        }

    @app.post("/api/live/mode")
    async def api_live_mode(req: ModeSwitchRequest):
        return await live_mgr.switch_mode(
            req.mode,
            port=req.port,
            slave_id=req.slave_id,
            baudrate=req.baudrate,
            backend=req.backend,
            profile_path=req.profile_path,
            tail_path=req.tail_path,
            tail_search_dirs=default_dirs,
        )

    @app.post("/api/live/baseline/capture")
    async def api_live_baseline_capture(frames: int = Query(20, ge=5, le=100)):
        try:
            return await live_mgr.capture_baseline(num_frames=frames)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/live/baseline/clear")
    def api_live_baseline_clear():
        return live_mgr.clear_baseline()

    @app.post("/api/live/record/start")
    def api_record_start(req: RecordStartRequest):
        return live_mgr.start_recording(task=req.task, object_name=req.object_name, note=req.note)

    @app.post("/api/live/record/stop")
    def api_record_stop():
        res = live_mgr.stop_recording()
        summaries = _refresh_trials()
        rec_path = res.get("path")
        if rec_path:
            matched = next((s for s in summaries if s["path"] == str(Path(rec_path).resolve())), None)
            if matched:
                res["trial_id"] = matched["trial_id"]
        return res

    @app.post("/api/live/event")
    def api_live_event(req: EventTagRequest):
        return live_mgr.tag_event(req.label, req.detail)

    @app.get("/api/live/thresholds")
    def api_get_thresholds():
        return {
            "threshold_on": live_mgr.threshold_on,
            "threshold_off": live_mgr.threshold_off,
            "per_taxel": live_mgr.threshold_on_115 is not None,
            "baseline_active": live_mgr.baseline_mean_115 is not None,
        }

    @app.post("/api/live/thresholds")
    def api_set_thresholds(on: float = Query(120.0), off: float = Query(70.0)):
        try:
            return live_mgr.set_thresholds(on=on, off=off)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket):
        await websocket.accept()
        cur_loop = asyncio.get_running_loop()
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=1)
        sub = (cur_loop, q)
        ws_subs.add(sub)
        task = ws_task_holder["task"]
        if task is None or task.done():
            ws_task_holder["task"] = asyncio.create_task(_broadcast_loop())
        try:
            while True:
                frame = await q.get()
                await websocket.send_json(frame)
        except WebSocketDisconnect:
            pass
        except Exception:
            pass
        finally:
            ws_subs.discard(sub)
            if not ws_subs:
                t = ws_task_holder["task"]
                if t is not None and not t.done():
                    try:
                        t.get_loop().call_soon_threadsafe(t.cancel)
                    except RuntimeError:
                        pass
                ws_task_holder["task"] = None

    # ---------- Workspace 2: Replay & Fault Inspector ----------
    @app.get("/api/trials")
    def api_list_trials(refresh: bool = Query(False)):
        return {"trials": _refresh_trials(force=refresh)}

    @app.post("/api/trials/upload")
    def api_upload_trial(req: TrialUploadRequest):
        safe_name = Path(req.filename).name
        if not safe_name.endswith(".jsonl"):
            raise HTTPException(status_code=400, detail="仅支持上传 .jsonl 格式的 Revo3 日志文件")
        up_dir = rec_dir / "uploaded"
        up_dir.mkdir(parents=True, exist_ok=True)
        dest = up_dir / safe_name
        if dest.exists():
            dest = up_dir / f"{dest.stem}_{uuid.uuid4().hex[:6]}.jsonl"
        dest.write_text(req.content, encoding="utf-8")
        try:
            tr = load_trial_jsonl(dest)
        except Exception as exc:
            dest.unlink(missing_ok=True)
            raise HTTPException(status_code=400, detail=f"JSONL 解析失败: {exc}")
        trial_cache[tr.trial_id] = tr
        return {"trial_id": tr.trial_id, "title": tr.title, "num_frames": tr.num_frames, "path": str(dest)}

    @app.get("/api/trials/{trial_id}/joint_series/{joint_idx}")
    def api_get_trial_joint_series(trial_id: str, joint_idx: int, max_points: int = Query(1200, ge=100, le=8000)):
        if trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail=f"Unknown trial_id: {trial_id}")
        n = tr.num_frames
        if not 0 <= joint_idx < len(tr.joint_order):
            raise HTTPException(status_code=400, detail=f"joint_idx must be in 0..{len(tr.joint_order)-1}")
        stride = max(1, (n + max_points - 1) // max_points) if n > 0 else 1
        idx = np.arange(0, n, stride, dtype=np.int64)
        return {
            "joint_idx": joint_idx,
            "joint_name": tr.joint_order[joint_idx],
            "q_real_deg": np.round(np.rad2deg(tr.q_rad[idx, joint_idx]), 2).tolist() if n else [],
            "target_deg": np.round(np.rad2deg(tr.target_rad[idx, joint_idx]), 2).tolist() if n else [],
            "q_sim_deg": (
                np.round(np.rad2deg(tr.sim_q_rad[idx, joint_idx]), 2).tolist()
                if (tr.sim_q_rad is not None and n)
                else []
            ),
            "err_deg": np.round(np.rad2deg(tr.target_rad[idx, joint_idx] - tr.q_rad[idx, joint_idx]), 2).tolist() if n else [],
            "current_ma": (
                np.round(tr.current_ma[idx, joint_idx], 1).tolist()
                if (tr.current_ma is not None and n)
                else []
            ),
        }

    @app.get("/api/trials/{trial_id}")
    def api_get_trial(trial_id: str, max_points: int = Query(1200, ge=100, le=8000)):
        if trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail=f"Unknown trial_id: {trial_id}")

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
            "has_current": tr.current_ma is not None,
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
            "has_unloaded_baseline": tr.unloaded_touch_baseline is not None,
            "has_touch_delta": tr.touch_delta is not None,
            "touch_threshold_on": tr.touch_threshold_on,
            "touch_threshold_off": tr.touch_threshold_off,
            "has_palm_pads": tr.palm_pad_delta is not None,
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
                "palm_delta": (
                    np.round(tr.palm_pad_delta["Palm"][idx], 1).tolist()
                    if (tr.palm_pad_delta is not None and "Palm" in tr.palm_pad_delta and n)
                    else []
                ),
                "anti_windup_count": (
                    tr.anti_windup_count[idx].astype(int).tolist()
                    if (tr.anti_windup_count is not None and n)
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
        track_err_deg = (
            np.round(np.rad2deg(tr.target_rad[k - 1] - q_k), 2).tolist()
            if k >= 1
            else None
        )
        aw_cnt_k = int(tr.anti_windup_count[k]) if tr.anti_windup_count is not None else 0
        return {
            "frame": k,
            "t_s": round(float(tr.t_s[k]), 4),
            "q_deg": np.round(np.rad2deg(q_k), 2).tolist(),
            "target_deg": np.round(np.rad2deg(u_k), 2).tolist(),
            "sim_q_deg": np.round(np.rad2deg(sim_q_k), 2).tolist() if sim_q_k is not None else None,
            "err_deg": np.round(np.rad2deg(u_k - q_k), 2).tolist(),
            "track_err_deg": track_err_deg,
            "sim_diff_deg": np.round(np.rad2deg(sim_q_k - q_k), 2).tolist() if sim_q_k is not None else None,
            "dq_rad_s": np.round(tr.dq_rad_s[k], 3).tolist(),
            "current_ma": np.round(tr.current_ma[k], 1).tolist() if tr.current_ma is not None else None,
            "touch_raw_115": np.round(tr.touch_raw[k], 1).tolist() if tr.touch_raw is not None else None,
            "touch_delta_115": np.round(tr.touch_delta[k], 1).tolist() if tr.touch_delta is not None else None,
            "touch_threshold_on": tr.touch_threshold_on,
            "touch_threshold_off": tr.touch_threshold_off,
            "touch_bits_115": [int(b > 0.5) for b in tr.touch_bits[k]] if tr.touch_bits is not None else None,
            "sim_touch_bits_115": [int(b > 0.5) for b in tr.sim_touch_bits[k]] if tr.sim_touch_bits is not None else None,
            "sim_obj_speed_rad_s": round(float(tr.sim_obj_speed_rad_s[k]), 3) if tr.sim_obj_speed_rad_s is not None else None,
            "sim_object": sim_obj_frame,
            "loop_lag_ms": round(float(tr.loop_lag_ms[k]), 2),
            "command_rad_s": round(float(tr.command_rad_s[k]), 3) if tr.command_rad_s is not None else None,
            "palm_pads_delta": (
                {name: round(float(arr[k]), 1) for name, arr in tr.palm_pad_delta.items()}
                if tr.palm_pad_delta is not None
                else None
            ),
            "anti_windup_clamped": tr.anti_windup_joints[k] if tr.anti_windup_joints is not None else [],
            "anti_windup_count": aw_cnt_k,
            "motor_fault": bool(tr.motor_error_mask[k]) if tr.motor_error_mask is not None else False,
            "collision_active": bool(tr.collision_mask[k]) if tr.collision_mask is not None else False,
            "motor_highload_0x900": bool(tr.highload_0x900_mask[k]) if tr.highload_0x900_mask is not None else False,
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
    def _active_replay_job() -> dict[str, Any] | None:
        for job in replay_jobs.values():
            if job["proc"].poll() is None:
                return job
        return None

    @app.get("/api/revolab/status")
    def api_revolab_status():
        rt = check_revolab_runtime(REPO_ROOT)
        active = _active_replay_job()
        rt["active_job_id"] = active["job_id"] if active else None
        return rt

    @app.get("/api/revolab/jobs")
    def api_list_revolab_jobs():
        items = []
        for jid, job in replay_jobs.items():
            code = job["proc"].poll()
            status = "running" if code is None else ("completed" if code == 0 else "failed")
            items.append(
                {
                    "job_id": jid,
                    "trial_id": job["trial_id"],
                    "mode": job["mode"],
                    "gui": job["gui"],
                    "status": status,
                    "returncode": code,
                }
            )
        return {"jobs": items}

    @app.post("/api/revolab/replay")
    def api_revolab_replay(req: RevolabReplayRequest):
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail="Trial not found")
        if tr.num_frames == 0 or tr.source_format == "sysid_jsonl":
            raise HTTPException(status_code=400, detail="仅支持含有效策略帧的真机任务数据包进行 PhysX 物体交互复现")

        running = _active_replay_job()
        if running is not None:
            raise HTTPException(
                status_code=409,
                detail=f"已有 PhysX/Isaac Sim 复现任务运行中 (job_id={running['job_id']})，请先等待完成或点击停止后再启动新任务。",
            )

        rt = check_revolab_runtime(REPO_ROOT)
        env_arg = str((REPO_ROOT / req.environment).resolve()) if req.environment else (
            str((REPO_ROOT / rt["default_environment"]).resolve()) if rt["default_environment"] else None
        )
        lt_arg = str((REPO_ROOT / req.low_torque_cfg).resolve()) if req.low_torque_cfg else None
        out_dir = default_replay_output_dir(tr.path, req.mode, gui=req.gui)
        cmd = build_replay_command(
            tr.path,
            mode=req.mode,
            environment=env_arg,
            low_torque_cfg=lt_arg,
            gui=req.gui,
            record_video=req.record_video,
            tactile_gui_vis=req.tactile_gui_vis,
            gui_hold_s=req.gui_hold_s,
            max_frames=req.max_frames,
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
        out_dir.mkdir(parents=True, exist_ok=True)
        log_path = out_dir / f"bridge_{job_id}.log"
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
            "gui": job["gui"],
            "log_tail": tail,
        }

    @app.post("/api/revolab/jobs/{job_id}/stop")
    def api_stop_revolab_job(job_id: str):
        job = replay_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Unknown replay job")
        proc = job["proc"]
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=4.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if not job["log_fh"].closed:
            job["log_fh"].close()
        _refresh_trials(force=True)
        return {"job_id": job_id, "stopped": True, "returncode": proc.poll()}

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
    @app.get("/api/calibration/status")
    def api_calib_status():
        stale_fingers: list[str] = []
        for f, res in calib_results.items():
            cur_hash = _session_matrix_sha256(f)
            if cur_hash and res.matrix_sha256 and cur_hash != res.matrix_sha256:
                stale_fingers.append(f)
        return {
            "studio_version": STUDIO_VERSION,
            "real_calibrated_fingers": {f: r.passed for f, r in calib_results.items()},
            "real_results": {f: r.to_dict() for f, r in calib_results.items()},
            "stale_fingers": stale_fingers,
            "complete_5_fingers": (
                len(calib_results) == len(FINGERS)
                and all(r.passed for r in calib_results.values())
                and len(stale_fingers) == 0
            ),
            "demo_fingers": {f: r.passed for f, r in demo_calib_results.items()},
            "live_sessions": {
                f: {
                    "captured_ids": sorted(s["rows"].keys()),
                    "captured_count": len(s["rows"]),
                    "valid_hit_count": sum(
                        1 for v in s["rows"].values() if len(v) > 0 and float(np.max(v)) >= 15.0
                    ),
                    "zero_hit_ids": sorted(
                        k for k, v in s["rows"].items() if len(v) == 0 or float(np.max(v)) < 15.0
                    ),
                    "waveform_event_count": len(s.get("events") or {}),
                    "last_captured_id": (s.get("history") or [None])[-1],
                    "baseline_id": s.get("baseline_id"),
                    "total_taxels": FINGER_TIP_COUNTS[f],
                    "captured_peaks": {
                        str(k): int(np.argmax(v)) + 1
                        for k, v in s["rows"].items()
                        if len(v) > 0 and float(np.max(v)) > 0.0
                    },
                    "captured_details": {
                        str(k): (
                            lambda arr, ev: {
                                "peak_ch": int(np.argmax(arr)) + 1 if float(arr.max()) > 0 else 0,
                                "peak_val": round(float(arr.max()), 1),
                                "top2_ch": int(np.argsort(-arr)[1]) + 1 if len(arr) > 1 and float(arr[np.argsort(-arr)[1]]) > 10 else 0,
                                "top2_val": round(float(arr[np.argsort(-arr)[1]]), 1) if len(arr) > 1 else 0.0,
                                "duration_ms": ev.get("duration_ms") if isinstance(ev, dict) else None,
                                "rise_ms": ev.get("rise_ms") if isinstance(ev, dict) else None,
                                "first_ch": ev.get("first_channel_1based") if isinstance(ev, dict) else None,
                                "has_waveform": isinstance(ev, dict),
                            }
                        )(np.asarray(v, dtype=np.float64), (s.get("events") or {}).get(k))
                        for k, v in s["rows"].items()
                        if len(v) > 0
                    },
                }
                for f, s in live_calib_sessions.items()
            },
            "has_solved_thresholds": bool(last_solved_thresholds.get("threshold_on")),
            "baseline_active": live_mgr.baseline_mean_115 is not None,
            "baseline_id": live_mgr.baseline_id,
            "live_mode": live_mgr.mode,
            "live_port": live_mgr.port,
            "pulse_enabled": live_mgr._pulse_enabled,
            "pulse_finger": live_mgr._pulse_finger,
            "state_file": str(calib_state_path),
        }

    @app.post("/api/calibration/bijection/solve")
    def api_solve_bijection(req: BijectionCalibRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        try:
            mat = np.asarray(req.response_matrix, dtype=np.float64)
            res = solve_and_verify_finger_bijection(
                req.finger,
                mat,
                np.asarray(req.baseline_std, dtype=np.float64),
                hand_model,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        calib_results[req.finger] = res
        if res.passed:
            live_mgr.apply_sensor_map(req.finger, res.sdk_channel_ids_1based)
        _save_calib_state()
        return {
            "source": "real_measurement",
            "result": res.to_dict(),
            "response_matrix_preview": np.round(mat, 1).tolist(),
        }

    @app.post("/api/calibration/live/capture_point")
    async def api_calib_live_capture_point(req: LiveCapturePointRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        n_taxels = FINGER_TIP_COUNTS[req.finger]
        if not 1 <= int(req.official_sensor_id) <= n_taxels:
            raise HTTPException(status_code=400, detail=f"official_sensor_id must be in 1..{n_taxels}")
        if not live_mgr._recent_raw_115:
            await live_mgr.sample_frame()
        try:
            snap = live_mgr.get_recent_finger_peak(req.finger, window_frames=req.window_frames)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        sess = live_calib_sessions.setdefault(
            req.finger, {"rows": {}, "baseline_std": snap["baseline_std"], "events": {}, "history": []}
        )
        pt_id = int(req.official_sensor_id)
        sess["rows"][pt_id] = snap["peak_vector"]
        sess["baseline_std"] = snap["baseline_std"]
        sess["baseline_id"] = snap.get("baseline_id")
        sess.setdefault("events", {}).pop(pt_id, None)
        sess.setdefault("history", []).append(pt_id)
        # Invalidate any stale previous solve whenever raw rows mutate (P0-7)
        calib_results.pop(req.finger, None)
        _save_calib_state()
        return {
            "finger": req.finger,
            "official_sensor_id": pt_id,
            "peak_max": snap["peak_max"],
            "peak_channel_1based": snap["peak_channel_1based"],
            "captured_count": len(sess["rows"]),
            "total_taxels": n_taxels,
            "captured_ids": sorted(sess["rows"].keys()),
            "baseline_active": snap["baseline_active"],
            "baseline_id": snap.get("baseline_id"),
            "solve_invalidated": True,
        }

    @app.post("/api/calibration/live/pulse_config")
    def api_calib_pulse_config(req: PulseConfigRequest):
        try:
            return live_mgr.configure_pulse(
                enabled=req.enabled,
                finger=req.finger,
                trigger_th=req.trigger_th,
                release_ratio=req.release_ratio,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calibration/live/commit_pulse")
    def api_calib_commit_pulse(req: LiveCommitPulseRequest):
        """Commit a backend-segmented short-pulse event (tap-peak-release + raw waveform) to a hole."""
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        n_taxels = FINGER_TIP_COUNTS[req.finger]
        pt_id = int(req.official_sensor_id)
        if not 1 <= pt_id <= n_taxels:
            raise HTTPException(status_code=400, detail=f"official_sensor_id must be in 1..{n_taxels}")
        pulse = req.pulse or live_mgr._last_completed_pulse
        if not isinstance(pulse, dict) or not isinstance(pulse.get("peak_vector"), list):
            raise HTTPException(status_code=400, detail="没有可提交的短脉冲事件，请先完成一次轻触并松开。")
        if pulse.get("finger") and pulse.get("finger") != req.finger:
            raise HTTPException(status_code=400, detail=f"短脉冲手指 {pulse.get('finger')} 与目标 {req.finger} 不匹配")
        if len(pulse["peak_vector"]) != n_taxels:
            raise HTTPException(status_code=400, detail=f"脉冲通道数 {len(pulse['peak_vector'])} != {n_taxels}")
        b_std = pulse.get("baseline_std") or [1.0] * n_taxels
        sess = live_calib_sessions.setdefault(
            req.finger, {"rows": {}, "baseline_std": b_std, "events": {}, "history": []}
        )
        sess["rows"][pt_id] = [float(x) for x in pulse["peak_vector"]]
        sess["baseline_std"] = [float(x) for x in b_std]
        sess["baseline_id"] = pulse.get("baseline_id") or live_mgr.baseline_id
        sess.setdefault("events", {})[pt_id] = {
            "pulse_seq": pulse.get("pulse_seq"),
            "duration_ms": pulse.get("duration_ms"),
            "rise_ms": pulse.get("rise_ms"),
            "n_frames": pulse.get("n_frames"),
            "first_channel_1based": pulse.get("first_channel_1based"),
            "peak_channel_1based": pulse.get("peak_channel_1based"),
            "peak_max": pulse.get("peak_max"),
            "top2_channel_1based": pulse.get("top2_channel_1based"),
            "top2_val": pulse.get("top2_val"),
            "pre_base_max": pulse.get("pre_base_max"),
            "post_base_max": pulse.get("post_base_max"),
            "baseline_id": pulse.get("baseline_id"),
            "waveform_trace": pulse.get("waveform_trace") or [],
        }
        sess.setdefault("history", []).append(pt_id)
        calib_results.pop(req.finger, None)
        _save_calib_state()
        return {
            "finger": req.finger,
            "official_sensor_id": pt_id,
            "peak_max": float(pulse.get("peak_max", 0.0)),
            "peak_channel_1based": int(pulse.get("peak_channel_1based", 1)),
            "duration_ms": pulse.get("duration_ms"),
            "rise_ms": pulse.get("rise_ms"),
            "captured_count": len(sess["rows"]),
            "total_taxels": n_taxels,
            "captured_ids": sorted(sess["rows"].keys()),
            "solve_invalidated": True,
        }

    @app.post("/api/calibration/live/undo")
    def api_calib_live_undo(req: LiveCalibFingerRequest):
        """Undo the most recently captured hole on one finger and invalidate stale solve."""
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        n_taxels = FINGER_TIP_COUNTS[req.finger]
        sess = live_calib_sessions.get(req.finger)
        undone_id = None
        if sess:
            hist = sess.get("history") or []
            while hist:
                cand = int(hist.pop())
                if cand in sess["rows"]:
                    undone_id = cand
                    sess["rows"].pop(cand, None)
                    (sess.get("events") or {}).pop(cand, None)
                    break
            if undone_id is None and sess["rows"]:
                undone_id = max(sess["rows"].keys())
                sess["rows"].pop(undone_id, None)
                (sess.get("events") or {}).pop(undone_id, None)
            if undone_id is not None:
                calib_results.pop(req.finger, None)
                if not sess["rows"]:
                    live_calib_sessions.pop(req.finger, None)
                _save_calib_state()
        cur_rows = live_calib_sessions.get(req.finger, {}).get("rows", {})
        return {
            "finger": req.finger,
            "undone_id": undone_id,
            "captured_count": len(cur_rows),
            "total_taxels": n_taxels,
            "captured_ids": sorted(cur_rows.keys()),
        }

    @app.post("/api/calibration/live/delete_point")
    def api_calib_live_delete_point(req: LiveDeletePointRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        n_taxels = FINGER_TIP_COUNTS[req.finger]
        pt_id = int(req.official_sensor_id)
        if not 1 <= pt_id <= n_taxels:
            raise HTTPException(status_code=400, detail=f"official_sensor_id must be in 1..{n_taxels}")
        sess = live_calib_sessions.get(req.finger)
        existed = False
        if sess and pt_id in sess["rows"]:
            sess["rows"].pop(pt_id, None)
            existed = True
            calib_results.pop(req.finger, None)
            if not sess["rows"]:
                live_calib_sessions.pop(req.finger, None)
            _save_calib_state()
        cur_rows = live_calib_sessions.get(req.finger, {}).get("rows", {})
        return {
            "finger": req.finger,
            "deleted_id": pt_id,
            "existed": existed,
            "captured_count": len(cur_rows),
            "total_taxels": n_taxels,
            "captured_ids": sorted(cur_rows.keys()),
        }

    @app.post("/api/calibration/live/reset")
    def api_calib_live_reset(req: LiveCalibFingerRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        live_calib_sessions.pop(req.finger, None)
        calib_results.pop(req.finger, None)
        _save_calib_state()
        return {"finger": req.finger, "captured_count": 0, "solve_invalidated": True}

    @app.post("/api/calibration/hand_pose")
    async def api_calib_hand_pose(req: CalibrationPoseRequest):
        try:
            return await live_mgr.apply_calibration_pose(req.pose, duration_s=req.duration_s)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"姿态控制异常: {exc}")

    @app.post("/api/calibration/live/solve")
    def api_calib_live_solve(req: LiveCalibFingerRequest):
        if req.finger not in FINGERS:
            raise HTTPException(status_code=400, detail=f"Invalid finger: {req.finger}")
        n_taxels = FINGER_TIP_COUNTS[req.finger]
        sess = live_calib_sessions.get(req.finger)
        if not sess or len(sess["rows"]) < n_taxels:
            missing = [i for i in range(1, n_taxels + 1) if not sess or i not in sess["rows"]]
            raise HTTPException(
                status_code=400,
                detail=f"{req.finger} 尚未采满全部 {n_taxels} 个点位，缺少官方 ID: {missing[:10]}{'...' if len(missing) > 10 else ''}",
            )
        mat = np.asarray([sess["rows"][i] for i in range(1, n_taxels + 1)], dtype=np.float64)
        b_std = np.asarray(sess["baseline_std"], dtype=np.float64)
        res = solve_and_verify_finger_bijection(req.finger, mat, b_std, hand_model)
        calib_results[req.finger] = res
        if res.passed:
            live_mgr.apply_sensor_map(req.finger, res.sdk_channel_ids_1based)
        _save_calib_state()
        return {
            "source": "real_live_capture",
            "result": res.to_dict(),
            "response_matrix_preview": np.round(mat, 1).tolist(),
        }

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
        demo_calib_results[req.finger] = res
        return {
            "source": "synthetic_demo",
            "result": res.to_dict(),
            "ground_truth_perm_1based": true_perm,
            "injected_swap": list(swap) if swap else None,
            "response_matrix_preview": np.round(R_sdk, 1).tolist(),
        }

    @app.get("/api/calibration/sensor_map.yaml", response_class=PlainTextResponse)
    def api_download_sensor_map(allow_demo: bool = Query(False), allow_partial: bool = Query(False)):
        if calib_results:
            stale = []
            for f, res in calib_results.items():
                cur_hash = _session_matrix_sha256(f)
                if cur_hash and res.matrix_sha256 and cur_hash != res.matrix_sha256:
                    stale.append(f)
            if stale and not allow_partial:
                raise HTTPException(
                    status_code=400,
                    detail=f"以下手指在求解后被重新修改过采点，求解结果已过期：{stale}。请先重新点击“求解”后再导出 verified: true 配置。",
                )
            complete = len(calib_results) == len(FINGERS) and all(r.passed for r in calib_results.values())
            if not complete and not allow_partial:
                missing = [f for f in FINGERS if f not in calib_results]
                failed = [f for f, r in calib_results.items() if not r.passed]
                raise HTTPException(
                    status_code=400,
                    detail=f"当前仅完成 {len(calib_results)}/5 指真机标定（缺失={missing}，未通过={failed}）。请补齐全部 5 指后再导出 verified: true 配置，或加 ?allow_partial=true 导出部分排查 YAML。",
                )
            return export_sensor_map_yaml(calib_results)
        if allow_demo and demo_calib_results:
            yaml_txt = export_sensor_map_yaml(demo_calib_results).replace("verified: true", "verified: false")
            return (
                "# WARNING: SYNTHETIC DEMO CALIBRATION ONLY — DO NOT DEPLOY TO REAL HARDWARE!\n"
                "# Complete real probe press calibration via /api/calibration/bijection/solve first.\n"
                + yaml_txt
            )
        raise HTTPException(
            status_code=400,
            detail="尚未完成真实硬件触觉双射标定（仅运行过算法演示）。请通过真机采集或导入实测矩阵求解后再导出真机 sensor_map.yaml；如需导出演示样例可加 ?allow_demo=true。",
        )

    @app.post("/api/calibration/thresholds/solve")
    def api_solve_thresholds(req: ThresholdSolveRequest):
        try:
            return solve_current_referenced_thresholds(
                np.asarray(req.unloaded_adc, dtype=np.float64),
                np.asarray(req.loaded_adc, dtype=np.float64),
                np.asarray(req.motor_current_ma, dtype=np.float64),
                contact_current_delta_ma=req.contact_current_delta_ma,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/calibration/thresholds/from_trial")
    def api_solve_thresholds_from_trial(req: ThresholdFromTrialRequest):
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail="Trial not found")
        if tr.touch_raw is None or tr.current_ma is None or tr.num_frames < 10:
            raise HTTPException(
                status_code=400,
                detail="该试验记录缺少原始 ADC 触觉或 21 维电机电流，无法执行电流参考阈值标定。",
            )
        # Priority 1: real unloaded 40-frame window from initialization[stage="touch_baseline"]
        if tr.unloaded_touch_baseline is not None and len(tr.unloaded_touch_baseline) >= 5:
            unloaded_adc = tr.unloaded_touch_baseline
            unloaded_source = f"initialization.touch_baseline ({len(unloaded_adc)} 帧真机空载窗口)"
        else:
            unloaded_mask = tr.t_s <= max(0.25, float(req.unloaded_seconds))
            if int(unloaded_mask.sum()) < 5:
                unloaded_mask = np.zeros(tr.num_frames, dtype=bool)
                unloaded_mask[: min(10, tr.num_frames // 5)] = True
            unloaded_adc = tr.touch_raw[unloaded_mask]
            unloaded_source = f"回退前 {req.unloaded_seconds:.1f}s ({int(unloaded_mask.sum())} 帧，注意：闭环日志 t=0 已带预抓负载)"
        try:
            solved = solve_per_finger_current_thresholds(
                unloaded_adc,
                tr.touch_raw,
                tr.current_ma,
                tr.joint_order,
                contact_current_delta_ma=req.contact_current_delta_ma,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

        result = {
            "role": "diagnostic_candidate",
            "warning": "闭环电机电流受 M2/M6 非指尖指腹载荷与动力学影响，仅供候选参考与基线诊断；当前二值学生推荐保持 120/70 并优先核查多姿态空载基线。",
            "trial_id": tr.trial_id,
            "trial_title": tr.title,
            "unloaded_source": unloaded_source,
            "used_init_baseline": tr.unloaded_touch_baseline is not None,
            **solved,
        }
        last_solved_thresholds.clear()
        last_solved_thresholds.update(result)
        _save_calib_state()
        return result

    @app.get("/api/calibration/thresholds.yaml", response_class=PlainTextResponse)
    def api_download_thresholds_yaml():
        if not last_solved_thresholds.get("threshold_on"):
            raise HTTPException(status_code=400, detail="请先运行“按电流标定五指滞回阈值”后再导出 YAML。")
        return export_tactile_thresholds_yaml(
            last_solved_thresholds["threshold_on"],
            last_solved_thresholds["threshold_off"],
            source_note=f"revo3_studio_from_{last_solved_thresholds.get('trial_title', 'trial')}",
        )

    @app.post("/api/calibration/thresholds/apply_live")
    def api_apply_thresholds_live(req: ApplySolvedThresholdsRequest):
        if not last_solved_thresholds.get("threshold_on"):
            raise HTTPException(status_code=400, detail="请先完成一次滞回阈值标定。")
        if req.use_per_taxel:
            return live_mgr.set_thresholds(
                on=last_solved_thresholds["threshold_on"],
                off=last_solved_thresholds["threshold_off"],
            )
        on_med = float(np.median(last_solved_thresholds["threshold_on"]))
        off_med = float(np.median(last_solved_thresholds["threshold_off"]))
        return live_mgr.set_thresholds(on=on_med, off=off_med)

    @app.post("/api/calibration/parity/real")
    def api_parity_real(req: RealParityRequest):
        """Run formal 4-metric lossless tactile parity audit on a trial with paired PhysX sim_touch_bits."""
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None:
            raise HTTPException(status_code=404, detail="Trial not found")
        if tr.touch_bits is None or tr.sim_touch_bits is None:
            raise HTTPException(
                status_code=400,
                detail="该日志尚未配对 PhysX 仿真二值触觉，请先在“仿真对齐回放”页运行后台 PhysX 复现。",
            )
        parity = evaluate_binary_tactile_parity(tr.touch_bits, tr.sim_touch_bits, hand_model)
        return {
            "trial_id": tr.trial_id,
            "trial_title": tr.title,
            "sim_paired_source": tr.sim_paired_source,
            **parity,
        }

    @app.post("/api/calibration/joints/audit")
    def api_joint_calibration_audit(req: JointAuditRequest):
        """Offline unloaded-sweep joint affine offset/scale fit & velocity-source RMSE audit."""
        if req.jsonl_content:
            lines = req.jsonl_content.splitlines()
            src_name = "uploaded_sweep.jsonl"
        elif req.trial_id:
            if req.trial_id not in trial_cache:
                _refresh_trials()
            tr = trial_cache.get(req.trial_id)
            if tr is None:
                raise HTTPException(status_code=404, detail="Trial not found")
            lines = tr.path.read_text(encoding="utf-8", errors="replace").splitlines()
            src_name = tr.title
        else:
            raise HTTPException(status_code=400, detail="请提供 trial_id（空载 SysID 日志）或上传 sweep JSONL 内容。")
        try:
            res = audit_joint_sweep_jsonl(lines, fit_scale=req.fit_scale, window_ms=req.window_ms)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        return {"source": src_name, **res}

    @app.post("/api/calibration/parity/demo")
    def api_parity_demo(req: ParityCheckRequest):
        """Synthetic offline sensitivity demo: over-dilated radius vs Gaussian PSF on selected real bits."""
        if req.trial_id not in trial_cache:
            _refresh_trials()
        tr = trial_cache.get(req.trial_id)
        if tr is None or tr.touch_bits is None:
            raise HTTPException(status_code=400, detail="Selected trial has no binary tactile data")
        br = tr.touch_bits
        dil_r = float(req.inflated_radius_mm)
        if req.sim_clearance_mm is not None:
            dil_r = max(3.5, float(req.sim_clearance_mm) * 8.0)

        splits = [0, 31, 52, 73, 94, 115]
        sim_inflated = np.zeros_like(br)
        sim_calibrated = np.zeros_like(br)
        for idx, finger in enumerate(FINGERS):
            s0, s1 = splits[idx], splits[idx + 1]
            D = hand_model.fingers[finger].dist_matrix_mm
            fb = (br[:, s0:s1] > 0.5).astype(np.float64)
            sim_inflated[:, s0:s1] = ((fb @ (D <= dil_r).astype(np.float64)) > 0.5).astype(np.float32)
            K = np.exp(-0.5 * (D / max(req.sim_psf_sigma_mm, 0.5)) ** 2)
            sim_calibrated[:, s0:s1] = ((fb @ K) >= req.sim_threshold_ratio).astype(np.float32)
        return {
            "note": "合成敏感度试算（非真机二次修正，也非配对 PhysX 仿真）：基于所选真机二值支撑对比硬膨胀与高斯 PSF 核；最终签收请用固定圆柱配对仿真轨迹。",
            "inflated_radius_mm": round(dil_r, 2),
            "inflated_proxy": evaluate_binary_tactile_parity(br, sim_inflated, hand_model),
            "psf_calibrated_proxy": evaluate_binary_tactile_parity(br, sim_calibrated, hand_model),
        }

    @app.get("/api/probes/{probe_name}")
    def api_download_probe(probe_name: str):
        mapping = {
            "point_1p6mm": probe_out_dir / "revo3_probe_point_1p6mm.stl",
            "point_1p8mm": probe_out_dir / "revo3_probe_point_1p8mm.stl",
            "spread_6p0mm": probe_out_dir / "revo3_probe_spread_6p0mm.stl",
            "jig_thumb": probe_out_dir / "revo3_jig_thumb_31pt.stl",
            "jig_four_finger": probe_out_dir / "revo3_jig_four_finger_21pt.stl",
            "jig_id_map": probe_out_dir / "revo3_jig_hole_id_map.png",
            "jig_cutaway": probe_out_dir / "revo3_jig_verification_cutaway.png",
            "specs": probe_out_dir / "revo3_probe_specs.json",
        }
        p = mapping.get(probe_name)
        if p is None or not p.exists():
            raise HTTPException(status_code=404, detail="Probe or jig file not found")
        return FileResponse(path=str(p), filename=p.name)

    return app
