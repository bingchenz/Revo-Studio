"""RevoLab Isaac Lab PhysX Real2Sim action-replay bridge (optional GPU add-on).

Kept strictly decoupled from the lightweight Revo3 Studio web server so the
workbench runs with zero Isaac Lab / GPU dependencies on robot stations, while
enabling full interactive hand+object PhysX replay (headless or Isaac Sim GUI)
on workstations equipped with RevoLab + CUDA.

Supported replay modes:
  - ``target``: Inject real robot ``policy_target_rad`` frame-by-frame into
    RevoLab's matched object environment (tests actuator + contact + object).
  - ``kinematic``: Force simulated joint positions directly to real
    ``measured_policy_pos_rad`` every step (isolates contact geometry & binary
    tactile parity from actuator tracking lag).
  - ``ensemble``: Run ``num_envs`` parallel copies with small object pose
    perturbations and automatically select the trajectory best matching real
    joint & tactile telemetry (compensates for unmeasured real object 6D pose).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from .hardware_spec import PACKAGE_ROOT


def resolve_revolab_root() -> Path:
    env_root = os.environ.get("REVOLAB_ROOT")
    if env_root:
        return Path(env_root).expanduser().resolve()
    for cand in (PACKAGE_ROOT.parent, Path.home() / "RevoLab"):
        if (cand / "scripts/hora/session_cli.py").exists():
            return cand.resolve()
    return (Path.home() / "RevoLab").resolve()


REPO_ROOT = resolve_revolab_root()
_PYTHON_PROBE_CACHE: dict[tuple[str, str], tuple[bool, str]] = {}


def resolve_revolab_python() -> str:
    """Resolve Python executable for RevoLab Isaac Lab subprocess (supports REVOLAB_PYTHON override)."""
    env_py = os.environ.get("REVOLAB_PYTHON", "").strip()
    if env_py:
        return str(Path(env_py).expanduser())
    return sys.executable


def _probe_revolab_python(python_exe: str, repo_root: Path) -> tuple[bool, str]:
    key = (python_exe, str(repo_root))
    if key in _PYTHON_PROBE_CACHE:
        return _PYTHON_PROBE_CACHE[key]
    if not Path(python_exe).exists() and shutil.which(python_exe) is None:
        res = (False, f"未找到指定解释器: {python_exe}")
        _PYTHON_PROBE_CACHE[key] = res
        return res
    probe_code = (
        "import sys; "
        f"sys.path.insert(0, {str(repo_root / 'source/BrainCo_DexHand')!r}); "
        "import torch, BrainCo_DexHand; "
        "print('ok', torch.__version__, torch.cuda.is_available())"
    )
    try:
        proc = subprocess.run(
            [python_exe, "-c", probe_code],
            capture_output=True,
            text=True,
            timeout=6,
            check=False,
        )
        if proc.returncode == 0:
            res = (True, (proc.stdout or "ok").strip())
        else:
            err = (proc.stderr or proc.stdout or f"exit {proc.returncode}").strip().splitlines()
            res = (False, err[-1] if err else f"exit {proc.returncode}")
    except Exception as exc:
        res = (False, str(exc))
    _PYTHON_PROBE_CACHE[key] = res
    return res
DEFAULT_ENV_CANDIDATES = (
    "model/servo_narrow_world_z_surface_area_133_20261119_200m/environment.pt",
    "model/servo_narrow_world_z_surface_area_133_20261118/environment.pt",
    "model/servo_narrow_20261114/environment.pt",
)
DEFAULT_CKPT_CANDIDATES = (
    "model/dagger_narrow_133_28213248/student.pt",
    "model/servo_narrow_world_z_surface_area_133_20261119_200m/teacher_200m_last.pt",
)
COHORT_NAMES = ("cylinder", "hex_prism", "capsule", "ball", "cube")
SCALE_LEVELS = (0.9, 1.0, 1.1)


def check_revolab_runtime(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Inspect whether RevoLab Isaac Lab + CUDA PhysX can launch on this host."""
    env_files = sorted(
        str(p.relative_to(repo_root))
        for p in (repo_root / "model").glob("*/environment.pt")
        if p.is_file()
    ) if (repo_root / "model").exists() else []
    low_torque_cfgs = sorted(
        str(p.relative_to(repo_root))
        for p in (repo_root / "configs/hora/teacher_tasks").glob("*low_torque_sysid*.yaml")
        if p.is_file()
    ) if (repo_root / "configs/hora/teacher_tasks").exists() else []

    default_env = next(
        (c for c in DEFAULT_ENV_CANDIDATES if (repo_root / c).exists()),
        env_files[0] if env_files else None,
    )
    default_ckpt = next(
        (c for c in DEFAULT_CKPT_CANDIDATES if (repo_root / c).exists()),
        None,
    )

    cuda_ok = False
    cuda_error = ""
    driver_kernel = ""
    driver_user = ""
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.free,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=3,
            check=False,
        )
        out = (proc.stdout + "\n" + proc.stderr).strip()
        if proc.returncode == 0 and out:
            cuda_ok = True
            cuda_error = out.splitlines()[0]
        else:
            cuda_error = out or f"nvidia-smi exit {proc.returncode}"
            m_u = re.search(r"NVML library version:\s*([0-9.]+)", out)
            if m_u:
                driver_user = m_u.group(1)
    except Exception as exc:
        cuda_error = str(exc)

    proc_nv = Path("/proc/driver/nvidia/version")
    if proc_nv.exists():
        txt = proc_nv.read_text(encoding="utf-8", errors="ignore")
        m_k = re.search(r"Kernel Module\s+([0-9.]+)", txt)
        if m_k:
            driver_kernel = m_k.group(1)

    has_session_cli = (repo_root / "scripts/hora/session_cli.py").exists()
    revolab_python = resolve_revolab_python()
    py_ok, py_detail = _probe_revolab_python(revolab_python, repo_root) if (cuda_ok and has_session_cli) else (False, "CUDA 或 session_cli 未就绪")
    ready = bool(cuda_ok and has_session_cli and default_env and default_ckpt and py_ok)
    if ready:
        diagnosis_zh = f"GPU 与 RevoLab 环境就绪（{cuda_error}），可直接启动 PhysX 动作复现"
    elif "version mismatch" in cuda_error.lower():
        diagnosis_zh = (
            f"本机 NVIDIA 内核驱动（{driver_kernel or '未知'}）与用户态库（{driver_user or '未知'}）版本不一致，CUDA 暂不可用；重启本机后即可直接启动 PhysX/Isaac Sim 复现。"
        )
    elif cuda_ok and has_session_cli and not py_ok:
        diagnosis_zh = (
            f"GPU 可用，但当前 Python ({revolab_python}) 无法导入 torch/BrainCo_DexHand（{py_detail}）；请设置 REVOLAB_PYTHON 指向 revolab 环境的 python。"
        )
    else:
        diagnosis_zh = f"当前环境暂无法启动 GPU 仿真：{cuda_error or '未检测到 RevoLab session_cli'}"
    return {
        "ready": ready,
        "cuda_ok": cuda_ok,
        "python_ok": py_ok,
        "revolab_python": revolab_python,
        "python_detail": py_detail,
        "has_session_cli": has_session_cli,
        "driver_kernel": driver_kernel,
        "driver_user": driver_user,
        "cuda_detail": cuda_error,
        "diagnosis_zh": diagnosis_zh,
        "default_environment": default_env,
        "default_checkpoint": default_ckpt,
        "available_environments": env_files,
        "available_low_torque_cfgs": low_torque_cfgs,
    }


def _extract_frame_touch_bits(frame: dict[str, Any]) -> list[float]:
    mi = frame.get("model_inputs")
    if isinstance(mi, dict) and isinstance(mi.get("student_tactile_frame"), list):
        vec = mi["student_tactile_frame"]
        if len(vec) == 115:
            return [float(x) for x in vec]
    bits = frame.get("touch_bits_115")
    if isinstance(bits, list) and len(bits) == 115:
        return [float(x) for x in bits]
    return [0.0] * 115


def parse_trial_replay_spec(trial_path: Path, max_frames: int | None = None) -> dict[str, Any]:
    """Extract replayable targets, measured joints, touch bits, and object spec from a real JSONL log."""
    rows = [json.loads(line) for line in trial_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    header = next((r for r in rows if r.get("record_type") == "header"), {})
    frames = [r for r in rows if r.get("record_type") == "frame"]
    if not frames:
        raise ValueError(f"{trial_path.name} 不包含任何有效策略帧（0 frames），无法执行仿真复现。")
    if max_frames is not None and max_frames > 0:
        frames = frames[: int(max_frames)]

    run_cfg = header.get("runtime_config") or {}
    trial_meta = header.get("trial") or {}
    grasp = run_cfg.get("grasp") or {}
    raw_obj_name = str(grasp.get("object") or run_cfg.get("object") or trial_meta.get("object") or "cylinder").lower()
    object_fallback_warning = None
    if raw_obj_name not in COHORT_NAMES:
        object_fallback_warning = f"日志物体 '{raw_obj_name}' 不在内置队列 {COHORT_NAMES} 中，已显式回退至 cylinder。"
        obj_name = "cylinder"
    else:
        obj_name = raw_obj_name
    scale_val = float(grasp.get("scale", 1.0))
    scale_id = int(np.argmin([abs(scale_val - s) for s in SCALE_LEVELS]))

    q_real = np.asarray([f["measured_policy_pos_rad"] for f in frames], dtype=np.float32)
    u_real = np.asarray([f["policy_target_rad"] for f in frames], dtype=np.float32)
    touch_bits = np.asarray([_extract_frame_touch_bits(f) for f in frames], dtype=np.float32)

    cmd_vals: list[float] = []
    for f in frames:
        diag = f.get("diagnostics") or {}
        mi = f.get("model_inputs") or {}
        raw_c = diag.get("command_rad_s")
        if raw_c is None:
            raw_c = mi.get("command_rad_s", 0.0)
        if isinstance(raw_c, list):
            cmd_vals.append(float(raw_c[0]) if raw_c else 0.0)
        else:
            cmd_vals.append(float(raw_c))
    cmd = np.asarray(cmd_vals, dtype=np.float32)
    return {
        "trial_path": str(trial_path.resolve()),
        "trial_stem": trial_path.stem,
        "num_frames": len(frames),
        "object_name": obj_name,
        "raw_object_name": raw_obj_name,
        "object_fallback_warning": object_fallback_warning,
        "scale_val": scale_val,
        "scale_id": scale_id,
        "hold_target_rad": grasp.get("target_rad"),
        "hold_q_rad": grasp.get("q_rad"),
        "q_real": q_real,
        "u_real": u_real,
        "touch_bits": touch_bits,
        "command_rad_s": cmd,
    }


def default_replay_output_dir(trial_path: Path, mode: str, *, gui: bool = False) -> Path:
    """Standard sibling output directory auto-discovered by Revo3 Studio (isolates GUI vs headless)."""
    suffix = f"{mode}_gui" if gui else mode
    return trial_path.parent / "real2sim_replay" / f"{trial_path.stem}_{suffix}"


def build_replay_command(
    trial_path: Path,
    *,
    mode: str = "target",
    environment: str | None = None,
    checkpoint: str | None = None,
    low_torque_cfg: str | None = None,
    gui: bool = False,
    record_video: bool = False,
    tactile_gui_vis: bool = False,
    gui_hold_s: float = 30.0,
    max_frames: int | None = None,
    num_envs: int | None = None,
    output_dir: Path | None = None,
) -> list[str]:
    """Build the reproducible CLI command for running RevoLab PhysX replay."""
    out = output_dir or default_replay_output_dir(trial_path, mode, gui=gui)
    cmd = [
        resolve_revolab_python(),
        "-m",
        "revo3_studio.revolab_replay_bridge",
        "--trial",
        str(trial_path.resolve()),
        "--mode",
        mode,
        "--output",
        str(out.resolve()),
    ]
    if environment:
        cmd.extend(["--environment", environment])
    if checkpoint:
        cmd.extend(["--checkpoint", checkpoint])
    if low_torque_cfg:
        cmd.extend(["--low-torque-cfg", low_torque_cfg])
    if num_envs is not None:
        cmd.extend(["--num-envs", str(num_envs)])
    if max_frames is not None and max_frames > 0:
        cmd.extend(["--max-frames", str(int(max_frames))])
    if gui:
        cmd.append("--gui")
        cmd.extend(["--gui-hold-s", str(float(gui_hold_s))])
        if tactile_gui_vis:
            cmd.append("--tactile-gui-vis")
    if record_video:
        cmd.append("--record-video")
    return cmd


def _load_low_torque_profile(cfg_path: Path) -> dict[str, Any]:
    """Resolve an extends-chain YAML under configs/hora/teacher_tasks into a low_torque_sysid dict."""
    import yaml

    def _load(p: Path) -> dict[str, Any]:
        data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        parent = data.pop("extends", None)
        if parent:
            base = _load((p.parent / parent).resolve())
            for k, v in data.items():
                if isinstance(v, dict) and isinstance(base.get(k), dict):
                    base[k] = {**base[k], **v}
                else:
                    base[k] = v
            return base
        return data

    merged = _load(cfg_path.resolve())
    return dict(merged.get("low_torque_sysid") or {})


def _patch_tactile_vis_passive_sensors() -> None:
    """Prevent TactileVizWrapper from touching passive phase contact sensors patched by @session_sensor_cache.

    RevoLab's evaluation_sensor_cache replaces passive phase contact sensors'
    ``_update_outdated_buffers`` with a sentinel that raises RuntimeError when ``.data``
    is accessed. ``TactileVizWrapper._discover_force_sensors`` inspects ``sensor.data``
    before checking the sensor name prefix, causing ``--record-video`` to crash.
    """
    try:
        import tactile_vis  # type: ignore
    except Exception:
        return

    cls = getattr(tactile_vis, "TactileVizWrapper", None)
    if cls is None or getattr(cls, "_revo3_studio_patched", False):
        return

    finger_order = getattr(tactile_vis, "_FINGER_ORDER", ("thumb", "index", "middle", "ring", "little"))

    def _safe_discover_force_sensors(self) -> list[tuple[str, object]]:
        scene = getattr(self._root_env(), "scene", None)
        sensors = getattr(scene, "sensors", None)
        if sensors is None:
            return []
        found = {}
        for name, sensor in sensors.items():
            # Filter by force-sensor naming BEFORE touching .data so passive phase sensors are skipped.
            if not (name.startswith("contact_sensor_") or name.endswith("_tactile_force")):
                continue
            try:
                data = getattr(sensor, "data", None)
            except RuntimeError:
                continue
            if data is None:
                continue
            has_force = (
                getattr(data, "net_forces_w", None) is not None
                or getattr(data, "force_matrix_w", None) is not None
            )
            if has_force:
                found[name] = sensor

        def sort_key(name: str) -> tuple[int, str]:
            if name.startswith("contact_sensor_"):
                try:
                    return (int(name.rsplit("_", 1)[-1]), name)
                except ValueError:
                    return (len(finger_order), name)
            for idx, finger in enumerate(finger_order):
                if name.startswith(finger):
                    return (idx, name)
            return (len(finger_order), name)

        return [(name, found[name]) for name in sorted(found, key=sort_key)]

    cls._discover_force_sensors = _safe_discover_force_sensors
    cls._revo3_studio_patched = True


def _patch_scene_capture_warmup() -> None:
    """Allow RTX headless capture to warm up on initial frames instead of failing on max_attempts=1."""
    try:
        from BrainCo_DexHand.algo.hora.analysis import omega_axis_arrows  # type: ignore
    except Exception:
        return
    orig = getattr(omega_axis_arrows, "write_scene_png", None)
    if orig is None or getattr(orig, "_revo3_studio_patched", False):
        return
    warmed = {"ok": False}

    def _warm_write_scene_png(sim_env: Any, path: str | Path, *, max_attempts: int = 40):
        attempts = max(int(max_attempts), 3 if warmed["ok"] else 25)
        res = orig(sim_env, path, max_attempts=attempts)
        if res is not None:
            warmed["ok"] = True
        return res

    _warm_write_scene_png._revo3_studio_patched = True  # type: ignore[attr-defined]
    omega_axis_arrows.write_scene_png = _warm_write_scene_png


def _pick_rendered_video(session_out: Path) -> Path | None:
    """Select the cleanest Isaac Sim MP4 video (preferring scene.mp4 over stacked combined.mp4)."""
    mp4s = sorted(session_out.rglob("*.mp4"))
    if not mp4s:
        return None
    for preferred in ("scene.mp4", "combined.mp4"):
        for p in mp4s:
            if p.name == preferred and p.stat().st_size > 0:
                return p
    for p in mp4s:
        if p.stat().st_size > 0:
            return p
    return None


def run_revolab_replay(
    trial_path: Path,
    *,
    mode: str = "target",
    environment: Path | None = None,
    checkpoint: Path | None = None,
    low_torque_cfg: Path | None = None,
    gui: bool = False,
    record_video: bool = False,
    tactile_gui_vis: bool = False,
    gui_hold_s: float = 30.0,
    max_frames: int | None = None,
    num_envs: int | None = None,
    hold_steps: int = 60,
    output_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Execute real-log action replay inside the live RevoLab Isaac Lab PhysX environment."""
    if mode not in ("target", "kinematic", "ensemble"):
        raise ValueError(f"Unsupported replay mode: {mode}")

    spec = parse_trial_replay_spec(trial_path, max_frames=max_frames)
    rt = check_revolab_runtime(REPO_ROOT)
    env_path = environment or (REPO_ROOT / rt["default_environment"] if rt["default_environment"] else None)
    ckpt_path = checkpoint or (REPO_ROOT / rt["default_checkpoint"] if rt["default_checkpoint"] else None)
    if env_path is None or not env_path.exists():
        raise FileNotFoundError(f"未找到 RevoLab environment.pt: {env_path}")
    if ckpt_path is None or not ckpt_path.exists():
        raise FileNotFoundError(f"未找到 RevoLab checkpoint: {ckpt_path}")

    out_dir = (output_dir or default_replay_output_dir(trial_path, mode, gui=gui)).resolve()
    # Always spawn >=9 envs on rotate_mixed_tactile so every (geometry x scale) cell exists in both GUI & headless.
    n_envs = num_envs or (27 if mode == "ensemble" else 9)
    total_steps = hold_steps + spec["num_frames"]
    record_hz = 5

    plan = {
        "trial": spec["trial_path"],
        "mode": mode,
        "gui": gui,
        "record_video": record_video,
        "tactile_gui_vis": tactile_gui_vis,
        "gui_hold_s": gui_hold_s,
        "num_envs": n_envs,
        "hold_steps": hold_steps,
        "replay_frames": spec["num_frames"],
        "total_steps": total_steps,
        "record_hz": record_hz,
        "object": spec["object_name"],
        "scale": spec["scale_val"],
        "environment": str(env_path),
        "checkpoint": str(ckpt_path),
        "low_torque_cfg": str(low_torque_cfg) if low_torque_cfg else None,
        "output_dir": str(out_dir),
        "runtime": rt,
        "command": " ".join(
            build_replay_command(
                trial_path,
                mode=mode,
                environment=str(env_path),
                checkpoint=str(ckpt_path),
                low_torque_cfg=str(low_torque_cfg) if low_torque_cfg else None,
                gui=gui,
                record_video=record_video,
                tactile_gui_vis=tactile_gui_vis,
                gui_hold_s=gui_hold_s,
                max_frames=max_frames,
                num_envs=n_envs,
                output_dir=out_dir,
            )
        ),
    }
    if dry_run:
        return plan

    if not rt["cuda_ok"]:
        raise RuntimeError(rt["diagnosis_zh"])

    # Enable RevoLab's CUDA FrameGraph + fused surface tactile backend in ALL modes (including GUI & video),
    # matching headless session_eval performance instead of falling back to slow eager Python surface loops.
    os.environ.setdefault("REVO3_TACTILE_SURFACE_FRAME_GRAPH", "1")
    os.environ.setdefault("REVO3_TACTILE_SURFACE_FUSED_FORCE", "1")

    # Clean previous replay run directory so session_cli's non-overwrite guard succeeds cleanly
    session_out = out_dir / "session_raw"
    if session_out.exists():
        shutil.rmtree(session_out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Wire RevoLab into sys.path strictly inside this bridge process
    for p in (REPO_ROOT / "scripts/rsl_rl", REPO_ROOT / "scripts/hora", REPO_ROOT / "source/BrainCo_DexHand", REPO_ROOT):
        ps = str(p)
        if ps not in sys.path:
            sys.path.insert(0, ps)

    import torch
    from session_cli import main as session_main
    from BrainCo_DexHand.benchmark import session_runtime
    from BrainCo_DexHand.algo.hora.ctwm.collection import TransitionCapture

    _patch_tactile_vis_passive_sensors()
    _patch_scene_capture_warmup()

    low_torque_profile = _load_low_torque_profile(low_torque_cfg) if low_torque_cfg else None
    native_run = session_runtime.run_session

    def hooked_run(env, raw, policy, request):
        if low_torque_profile:
            raw.cfg.low_torque_sysid = low_torque_profile
            raw._low_torque_sysid = None

        # Match exact geometry cohort & scale BEFORE native_run initializes camera / media / tactile view
        cohort_specs = getattr(raw, "_cohort_specs", None)
        if cohort_specs:
            cohort_names = [s.name for s in cohort_specs]
            cohort_idx = cohort_names.index(spec["object_name"]) if spec["object_name"] in cohort_names else 0
        else:
            cohort_idx = COHORT_NAMES.index(spec["object_name"]) if spec["object_name"] in COHORT_NAMES else 0

        if hasattr(raw, "object_cohort_ids") and hasattr(raw, "object_size_scale_ids"):
            mask = (
                (raw.object_cohort_ids.to(raw.device) == cohort_idx)
                & (raw.object_size_scale_ids.to(raw.device) == spec["scale_id"])
            )
            matched_ids = mask.nonzero().flatten().tolist()
            if not matched_ids:
                mask_geom = raw.object_cohort_ids.to(raw.device) == cohort_idx
                matched_ids = mask_geom.nonzero().flatten().tolist()
        else:
            matched_ids = list(range(raw.num_envs))
        matched_ids = matched_ids or [0]
        focus_env = int(matched_ids[0])

        # Direct Isaac Sim viewport camera, RGB capture, tactile view, and contact timeline to matched env
        request["tactile_gui_env_index"] = focus_env
        request["timeline_env_index"] = focus_env
        if hasattr(raw, "cfg"):
            raw.cfg.tactile_vis_env_index = focus_env
            if getattr(raw.cfg, "viewer", None) is not None:
                raw.cfg.viewer.env_index = focus_env
            # Match render cadence to control rate (1 render per 20 Hz step instead of 6x sub-step renders in GUI)
            if (gui or record_video) and getattr(raw.cfg, "sim", None) is not None and getattr(raw.cfg, "decimation", None):
                raw.cfg.sim.render_interval = int(raw.cfg.decimation)
        print(
            f"[revo3_studio_bridge] object={spec['object_name']} scale={spec['scale_val']} "
            f"matched_envs={matched_ids} focus_env={focus_env}",
            flush=True,
        )

        # Force deterministic grasp hold target if compatible with library shape
        if hasattr(raw, "_cohort_libraries") and cohort_idx < len(raw._cohort_libraries):
            lib = raw._cohort_libraries[cohort_idx]
            if (
                spec["hold_target_rad"] is not None
                and getattr(lib, "hold_targets", None) is not None
                and spec["scale_id"] < lib.hold_targets.shape[0]
            ):
                hold_t = torch.tensor(spec["hold_target_rad"], device=raw.device, dtype=lib.hold_targets.dtype)
                if hold_t.shape == lib.hold_targets[spec["scale_id"], 0].shape:
                    lib.hold_targets[spec["scale_id"], 0].copy_(hold_t)
            if getattr(lib, "counts", None) is not None:
                lib.counts.fill_(1)

        targets_t = torch.tensor(spec["u_real"], device=raw.device, dtype=torch.float32)
        q_real_t = torch.tensor(spec["q_real"], device=raw.device, dtype=torch.float32)
        act_orig = policy.act
        capture = TransitionCapture(raw, power_deadband=1e-4, slip_threshold=0.01)

        rec_q: list[np.ndarray] = []
        rec_u: list[np.ndarray] = []
        rec_bits: list[np.ndarray] = []
        rec_state: list[np.ndarray] = []
        rec_speed: list[np.ndarray] = []
        rec_palm: list[np.ndarray] = []
        rec_b_center: list[np.ndarray] = []
        rec_b_tilt: list[np.ndarray] = []
        step_counter = {"k": 0}

        def replay_act(obs, public):
            k = step_counter["k"]
            step_counter["k"] += 1
            if k > 0 and (k % 25 == 0 or k == total_steps):
                print(f"[revo3_studio_bridge] step {k}/{total_steps}", flush=True)
            current = raw.cur_targets[:, raw.actuated_dof_indices]
            if k == 0 and mode == "ensemble" and len(matched_ids) > 1:
                rng = np.random.default_rng(42)
                obj_state = raw.object.data.root_state_w.clone()
                for idx_e in matched_ids[1:]:
                    obj_state[idx_e, 0] += float(rng.uniform(-0.003, 0.003))
                    obj_state[idx_e, 1] += float(rng.uniform(-0.003, 0.003))
                    obj_state[idx_e, 2] += float(rng.uniform(-0.002, 0.002))
                raw.object.write_root_state_to_sim(obj_state)

            if k >= hold_steps:
                rec_q.append(raw.hand.data.joint_pos[:, raw.actuated_dof_indices].detach().cpu().numpy().copy())
                rec_u.append(current.detach().cpu().numpy().copy())
                rec_bits.append(public["public_contact"].detach().cpu().numpy().astype(np.float32).copy())
                rec_state.append(capture.state().detach().cpu().numpy().copy())
                rec_speed.append(raw.object.data.root_ang_vel_w[:, 2].detach().cpu().numpy().copy())
                palm = getattr(raw, "_palm_contact_any", None)
                rec_palm.append(
                    palm.detach().cpu().numpy().astype(bool).copy()
                    if palm is not None
                    else np.zeros(raw.num_envs, dtype=bool)
                )
                if not rec_b_center:
                    bounds = capture.boundaries()
                    rec_b_center.append(bounds["center"].detach().cpu().numpy().copy())
                    rec_b_tilt.append(bounds["tilt_reference"].detach().cpu().numpy().copy())

            if k < hold_steps:
                return torch.zeros_like(public["previous_action"])

            f_idx = min(k - hold_steps, len(targets_t) - 1)
            out = act_orig(obs, public)
            if mode == "kinematic":
                q_des = q_real_t[f_idx].unsqueeze(0).expand(len(matched_ids), -1)
                raw.hand.write_joint_position_to_sim(
                    q_des,
                    joint_ids=raw.actuated_dof_indices,
                    env_ids=torch.tensor(matched_ids, device=raw.device, dtype=torch.long),
                )
                out[matched_ids] = ((q_des - current[matched_ids]) / raw.cfg.action_scale).clamp(-1.0, 1.0)
            else:
                u_des = targets_t[f_idx].unsqueeze(0).expand(len(matched_ids), -1)
                out[matched_ids] = ((u_des - current[matched_ids]) / raw.cfg.action_scale).clamp(-1.0, 1.0)
            return out

        policy.act = replay_act
        try:
            native_run(env, raw, policy, request)
        finally:
            capture.close()

        # Stack arrays & align 0-frame offset
        q_arr = np.asarray(rec_q, dtype=np.float32)  # (T, E, 21)
        u_arr = np.asarray(rec_u, dtype=np.float32)
        b_arr = np.asarray(rec_bits, dtype=np.float32)
        s_arr = np.asarray(rec_state, dtype=np.float32)
        spd_arr = np.asarray(rec_speed, dtype=np.float32)
        palm_arr = np.asarray(rec_palm, dtype=bool)

        if q_arr.shape[0] > 1:
            q_arr = np.concatenate([q_arr[1:], q_arr[-1:]], axis=0)
            u_arr = np.concatenate([u_arr[1:], u_arr[-1:]], axis=0)
            b_arr = np.concatenate([b_arr[1:], b_arr[-1:]], axis=0)
            s_arr = np.concatenate([s_arr[1:], s_arr[-1:]], axis=0)
            spd_arr = np.concatenate([spd_arr[1:], spd_arr[-1:]], axis=0)
            palm_arr = np.concatenate([palm_arr[1:], palm_arr[-1:]], axis=0)

        T = min(spec["num_frames"], q_arr.shape[0])
        best_env = matched_ids[0]
        best_score = float("inf")
        rb = spec["touch_bits"][:T] > 0.5
        for e in matched_ids:
            q_err = float(np.rad2deg(np.abs(q_arr[:T, e] - spec["q_real"][:T])).mean())
            sb = b_arr[:T, e] > 0.5
            inter = float(np.logical_and(rb, sb).sum())
            union = float(np.logical_or(rb, sb).sum())
            iou = inter / max(union, 1.0)
            score = q_err - 10.0 * iou
            if score < best_score:
                best_score = score
                best_env = e

        radius_mm, height_mm = 30.0 * spec["scale_val"], 60.0 * spec["scale_val"]
        if hasattr(raw, "_analytic_sdf_env_dimensions"):
            r_t, h_t = raw._analytic_sdf_env_dimensions()
            radius_mm = float(r_t[best_env].item()) * 1000.0
            height_mm = float(h_t[best_env].item()) * 1000.0

        npz_path = out_dir / "real2sim_replay.npz"
        np.savez_compressed(
            npz_path,
            q_sim=q_arr[:T, best_env],
            u_sim=u_arr[:T, best_env],
            sim_touch_bits=b_arr[:T, best_env],
            object_pos_h_mm=s_arr[:T, best_env, 63:66] * 1000.0,
            object_rot6d_h=s_arr[:T, best_env, 66:72],
            object_speed_z=spd_arr[:T, best_env],
            palm_contact=palm_arr[:T, best_env],
            boundary_center_mm=(rec_b_center[0][best_env] * 1000.0 if rec_b_center else np.array([84.0, 2.0, 123.0], dtype=np.float32)),
            world_z_in_hand=(rec_b_tilt[0][best_env] if rec_b_tilt else np.array([0.9063, 0.0, 0.4226], dtype=np.float32)),
        )

        video_rel = None
        picked = _pick_rendered_video(session_out)
        if picked is not None:
            dst = out_dir / "replay_video.mp4"
            shutil.copy2(picked, dst)
            video_rel = dst.name

        meta = {
            "schema": "revo3_studio_real2sim_v1",
            "mode": mode,
            "gui": bool(gui),
            "trial_stem": spec["trial_stem"],
            "environment": str(env_path),
            "low_torque_cfg": str(low_torque_cfg) if low_torque_cfg else None,
            "best_env_id": int(best_env),
            "candidate_envs": len(matched_ids),
            "object_shape": spec["object_name"],
            "object_radius_mm": round(radius_mm, 2),
            "object_height_mm": round(height_mm, 2),
            "video_file": video_rel,
        }
        (out_dir / "replay_meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[revo3_studio_bridge] saved {npz_path} (video={video_rel})", flush=True)

        # Keep Isaac Sim GUI viewport open for interactive camera inspection after replay finishes
        if gui and gui_hold_s > 0.0 and hasattr(raw, "sim"):
            print(f"[revo3_studio_bridge] GUI replay finished; holding viewport for up to {gui_hold_s:.0f}s (close window to exit)...", flush=True)
            t_hold = time.monotonic()
            try:
                import omni.kit.app  # type: ignore

                kit_app = omni.kit.app.get_app()
            except Exception:
                kit_app = None
            while (time.monotonic() - t_hold) < float(gui_hold_s):
                if kit_app is not None and not kit_app.is_running():
                    break
                try:
                    raw.sim.render()
                except Exception:
                    break
                time.sleep(0.03)

    session_runtime.run_session = hooked_run
    cli_args = [
        "--checkpoint", str(ckpt_path),
        "--environment", str(env_path),
        "--task", "rotate_mixed_tactile",
        "--num-envs", str(n_envs),
        "--steps", str(total_steps + 1),
        "--output", str(session_out),
        "--condition", "no_dr",
        "--no-contact-timeline",
    ]
    if gui:
        cli_args.append("--no-live-plot")
        if tactile_gui_vis:
            cli_args.append("--tactile-gui-vis")
        if record_video:
            cli_args.extend(["--record-video", "--record-hz", str(record_hz)])
        session_main(evaluation=False, argv=cli_args)
    else:
        if record_video:
            cli_args.extend(["--headless", "--record-video", "--record-hz", str(record_hz), "--no-live-plot"])
            session_main(evaluation=False, argv=cli_args)
        else:
            session_main(evaluation=True, argv=cli_args)

    plan["completed"] = True
    plan["npz_path"] = str(out_dir / "real2sim_replay.npz")
    return plan


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RevoLab PhysX Real2Sim action replay bridge for Revo3 Studio.")
    parser.add_argument("--trial", type=Path, required=True, help="Recorded real-robot JSONL file")
    parser.add_argument("--mode", choices=("target", "kinematic", "ensemble"), default="target")
    parser.add_argument("--environment", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--low-torque-cfg", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--num-envs", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on replayed frames")
    parser.add_argument("--gui", action="store_true", help="Launch interactive Isaac Sim 3D GUI viewport")
    parser.add_argument("--tactile-gui-vis", action="store_true", help="Enable 3D taxel debug markers in Isaac Sim GUI")
    parser.add_argument("--gui-hold-s", type=float, default=30.0, help="Seconds to keep Isaac Sim viewport open after replay")
    parser.add_argument("--record-video", action="store_true", help="Record Isaac Sim RGB MP4 video alongside NPZ")
    parser.add_argument("--dry-run", action="store_true", help="Validate trial and print plan without launching Isaac Sim")
    args = parser.parse_args(argv)

    res = run_revolab_replay(
        args.trial,
        mode=args.mode,
        environment=args.environment,
        checkpoint=args.checkpoint,
        low_torque_cfg=args.low_torque_cfg,
        gui=args.gui,
        record_video=args.record_video,
        tactile_gui_vis=args.tactile_gui_vis,
        gui_hold_s=args.gui_hold_s,
        max_frames=args.max_frames,
        num_envs=args.num_envs,
        output_dir=args.output,
        dry_run=args.dry_run,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
