"""Live Revo3 U21T telemetry stream source (Mock + bc-stark-sdk / bc-revo3-sdk Hardware + Live-Tail JSONL),
zero-drop JSONL recorder, semantic hotkey event tagger, baseline calibration, read-only health check,
and resource monitor.
"""
from __future__ import annotations

import asyncio
import inspect
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from .hardware_spec import (
    DEFAULT_POLICY_JOINT_ORDER,
    FINGER_TIP_COUNTS,
    FINGER_TIP_MODULE_ID,
    FINGERS,
    SDK_JOINT_ORDER,
    Revo3HandModel,
)
from .joint_calibration import DEFAULT_YJL_SDK_SCALE, CausalVelocityEstimator

DEG_TO_RAD = math.pi / 180.0
RPM_TO_RAD_S = 2.0 * math.pi / 60.0
FINGERTIP_MODULE_IDS: tuple[int, ...] = (1, 3, 5, 7, 9)
PALM_PAD_MODULES: tuple[tuple[str, str], ...] = (
    ("Palm", "0"),
    ("Tpad", "2"),
    ("Ipad", "4"),
    ("Mpad", "6"),
    ("Rpad", "8"),
    ("Lpad", "10"),
)
FINGER_SPLITS: tuple[tuple[int, int], ...] = ((0, 31), (31, 52), (52, 73), (73, 94), (94, 115))

# Hardware-verified SDK degree limits on real Revo3 U21T (SDK_JOINT_ORDER, 21 joints)
LIVE_SDK_LIMITS_LOWER_DEG: tuple[float, ...] = (
    -30.0, 0.0, 0.0, 0.0,    # little: MPR, MCP, PIP, DIP
    -25.0, 0.0, 0.0, 0.0,    # ring:   MPR, MCP, PIP, DIP
    -20.0, 0.0, 0.0, 0.0,    # middle: MPR, MCP, PIP, DIP
    -10.0, 0.0, 0.0, 0.0,    # index:  MPR, MCP, PIP, DIP
    0.0, 0.0, 0.0, 0.0, 0.0, # thumb:  MCP, PIP, DIP, CMP, CMR
)
LIVE_SDK_LIMITS_UPPER_DEG: tuple[float, ...] = (
    10.0, 85.0, 85.0, 85.0,
    20.0, 85.0, 85.0, 85.0,
    25.0, 85.0, 85.0, 85.0,
    30.0, 85.0, 85.0, 85.0,
    60.0, 85.0, 85.0, 110.0, 105.0,
)
VALID_CALIB_POSES: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little", "open", "relax")
POSE_TEMP_ACTUATED_LIMIT_C: float = 75.0
POSE_TEMP_GLOBAL_LIMIT_C: float = 78.0


def build_calibration_pose_sdk(pose: str) -> dict[str, Any]:
    """Build clamped 21-DoF SDK-order target pose (deg) and soft MIT gains for flank-unobstructed calibration."""
    if pose not in VALID_CALIB_POSES:
        raise ValueError(f"Unsupported pose '{pose}'; expected one of {VALID_CALIB_POSES}")

    if pose == "relax":
        return {
            "pose": "relax",
            "label_zh": "零力矩卸力散热 (0 mA)",
            "positions_sdk_deg": [0.0] * 21,
            "kp": [0.0] * 21,
            "kd": [0.0] * 21,
            "relax_only": True,
        }

    # Index offsets in SDK_JOINT_ORDER: little=0..3, ring=4..7, middle=8..11, index=12..15, thumb=16..20
    pos = np.zeros(21, dtype=np.float32)
    kp = np.full(21, 1.2, dtype=np.float32)
    kd = np.full(21, 0.12, dtype=np.float32)

    if pose == "open":
        kp[:] = 1.0
        kd[:] = 0.12
        label = "五指伸直复位 (0°)"
    elif pose == "thumb":
        # Curl all 4 fingers out of the way; expose thumb pad + index-side flank
        for base in (0, 4, 8, 12):
            pos[base : base + 4] = [0.0, 68.0, 68.0, 25.0]
        pos[16:21] = [5.0, 5.0, 5.0, 22.0, 15.0]
        kp[16:21] = 1.3
        kd[16:21] = 0.13
        label = "拇指隔离姿态（四指弯起避让）"
    else:
        four_base = {"little": 0, "ring": 4, "middle": 8, "index": 12}
        # Keep thumb unactuated (0 mA) to avoid heating thumb_CMR during 4-finger calibration
        kp[16:21] = 0.0
        kd[16:21] = 0.0
        for f_name, base in four_base.items():
            if f_name == pose:
                mpr = 6.0 if f_name == "index" else (-6.0 if f_name == "little" else 0.0)
                pos[base : base + 4] = [mpr, 0.0, 0.0, 0.0]
                kp[base : base + 4] = 1.6
                kd[base : base + 4] = 0.15
            else:
                # Gently splay curled neighbors slightly away from active finger
                mpr = 0.0
                if pose == "index":
                    mpr = -4.0
                elif pose == "middle":
                    mpr = 6.0 if f_name == "index" else -6.0
                elif pose == "ring":
                    mpr = 4.0 if f_name in ("index", "middle") else -6.0
                elif pose == "little":
                    mpr = 4.0
                pos[base : base + 4] = [mpr, 68.0, 68.0, 25.0]
                kp[base : base + 4] = 1.2
                kd[base : base + 4] = 0.12
        cn = {"index": "食指", "middle": "中指", "ring": "无名指", "little": "小指"}[pose]
        label = f"{cn}隔离姿态（相邻指弯起避让，拇指卸力）"

    lo = np.asarray(LIVE_SDK_LIMITS_LOWER_DEG, dtype=np.float32)
    hi = np.asarray(LIVE_SDK_LIMITS_UPPER_DEG, dtype=np.float32)
    pos = np.clip(pos, lo, hi)
    return {
        "pose": pose,
        "label_zh": label,
        "positions_sdk_deg": [round(float(x), 2) for x in pos],
        "kp": [round(float(x), 3) for x in kp],
        "kd": [round(float(x), 3) for x in kd],
        "relax_only": False,
    }


def _load_hardware_sdk(backend: str = "revo3") -> tuple[str, Any]:
    """Import bc-stark-sdk or bc-revo3-sdk matching deploy/revo3/revo3_deploy/sdk_hand_io.py."""
    if backend == "auto":
        for cand in ("revo3", "stark"):
            try:
                return _load_hardware_sdk(cand)
            except RuntimeError:
                continue
        raise RuntimeError("Neither bc-revo3-sdk nor bc-stark-sdk is installed in this Python environment.")

    if backend == "revo3":
        try:
            from bc_revo3_sdk import main_mod as sdk  # type: ignore
        except ImportError as exc:
            raise RuntimeError("Selected backend 'revo3' requires bc_revo3_sdk.") from exc
        return "revo3", sdk

    if backend != "stark":
        raise ValueError(f"Unsupported SDK backend '{backend}'; expected 'stark', 'revo3', or 'auto'.")

    try:
        from bc_stark_sdk import main_mod as sdk  # type: ignore
    except ImportError:
        try:
            from bc_stark_sdk import bc_stark_sdk as sdk  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "bc-stark-sdk is not installed. Install with `pip install -e '.[hardware]'` on the robot station."
            ) from exc
    return "stark", sdk


def _resolve_baudrate_enum(sdk: Any, baudrate: int) -> Any:
    """Convert integer RS485 baudrate into SDK Baudrate enum."""
    baudrate_type = getattr(sdk, "Baudrate", None)
    if baudrate_type is None:
        return int(baudrate)
    if hasattr(baudrate_type, "from_int"):
        return baudrate_type.from_int(int(baudrate))
    names = {
        115200: "Baud115200",
        57600: "Baud57600",
        19200: "Baud19200",
        460800: "Baud460800",
        1000000: "Baud1Mbps",
        2000000: "Baud2Mbps",
        3000000: "Baud3Mbps",
        5000000: "Baud5Mbps",
    }
    attr = names.get(int(baudrate))
    if attr and hasattr(baudrate_type, attr):
        return getattr(baudrate_type, attr)
    raise ValueError(f"Unsupported Modbus baudrate {baudrate} for SDK Baudrate enum")


def parse_profile_yaml(path: Path) -> dict[str, Any]:
    """Parse Revo3Profile YAML (sim2real_joint_scale / sim2real_joint_offset / sdk hints)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    sdk_order = list(data.get("sdk_joint_order") or SDK_JOINT_ORDER)
    pol_order = list(data.get("policy_joint_order") or DEFAULT_POLICY_JOINT_ORDER)

    def _to_sdk_vec(entry: Any, default_val: float) -> np.ndarray:
        if entry is None:
            return np.full(21, default_val, dtype=np.float32)
        if isinstance(entry, Mapping):
            order_name = str(entry.get("order", "sdk_joint_order"))
            vals = list(entry.get("values") or [])
            if len(vals) != 21:
                raise ValueError(f"Expected 21 values in profile {path.name}, got {len(vals)}")
            arr = np.asarray(vals, dtype=np.float32)
            if order_name == "policy_joint_order":
                p_map = {n: i for i, n in enumerate(pol_order)}
                arr = np.asarray([arr[p_map[n]] for n in sdk_order], dtype=np.float32)
            elif order_name != "sdk_joint_order":
                raise ValueError(f"Unsupported profile vector order: {order_name}")
            return arr
        if isinstance(entry, Sequence) and len(entry) == 21:
            return np.asarray(entry, dtype=np.float32)
        raise ValueError(f"Invalid profile joint vector in {path.name}")

    scale = _to_sdk_vec(data.get("sim2real_joint_scale"), 1.0)
    offset = _to_sdk_vec(data.get("sim2real_joint_offset"), 0.0)
    if np.any(np.abs(scale) < 1e-6):
        raise ValueError(f"sim2real_joint_scale contains zero in {path.name}")
    sdk_cfg = data.get("sdk") or {}
    return {
        "name": path.name,
        "path": str(path.resolve()),
        "sdk_scale": scale,
        "sdk_offset_rad": offset,
        "sdk_joint_order": sdk_order,
        "baudrate": int(sdk_cfg.get("baudrate", 5000000)),
        "slave_id": int(sdk_cfg.get("slave_id", 127)),
        "nonzero_offsets_deg": {
            sdk_order[i]: round(math.degrees(float(offset[i])), 2)
            for i in range(21)
            if abs(float(offset[i])) > 1e-5
        },
        "flipped_joints": [sdk_order[i] for i in range(21) if float(scale[i]) < 0.0],
    }


class LiveRevo3Manager:
    """Manage live Revo3 U21T state, recording, baseline subtraction, live-tail, events, and system telemetry."""

    def __init__(self, hand_model: Revo3HandModel, recordings_dir: Path) -> None:
        self.hand_model = hand_model
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self.mode: str = "mock"  # "mock" | "hardware" | "tail"
        self.sdk_backend: str = "revo3"  # "revo3" | "stark"
        self.connected: bool = True
        self.port: str | None = None
        self.baudrate: int = 5000000
        self.slave_id: int = 127
        self.rate_hz: float = 20.0

        # Thresholds (scalar defaults + optional 115-ch per-taxel vectors)
        self.threshold_on: float = 120.0
        self.threshold_off: float = 70.0
        self.threshold_on_115: np.ndarray | None = None
        self.threshold_off_115: np.ndarray | None = None

        # Active hardware joint profile (safe YJL default: 4 MPR scale=-1, ALL offsets=0.0)
        self.profile_name: str = "builtin_yjl_default (MPR=-1, offset=0)"
        self.profile_path: str | None = None
        self.sdk_scale = np.asarray(DEFAULT_YJL_SDK_SCALE, dtype=np.float32)
        self.sdk_offset_rad = np.zeros(21, dtype=np.float32)

        self._t0: float = time.monotonic()
        self._frame_seq: int = 0
        self._prev_bits = np.zeros(115, dtype=np.float32)
        self._vel_estimator = CausalVelocityEstimator(window_s=0.035)
        self._last_sample_mono: float | None = None
        self._actual_hz: float = 20.0

        # IMPORTANT: baseline_mean_115, baseline_std_115, and _recent_raw_115 ALWAYS store
        # UNPERMUTED raw SDK channel order! sensor_perm_by_finger is applied ONLY after baseline
        # subtraction on the output/display/binarization path so re-calibration never double-permutes.
        self.baseline_mean_115: np.ndarray | None = None
        self.baseline_std_115: np.ndarray | None = None
        self.baseline_id: str | None = None
        self.sensor_perm_by_finger: dict[str, list[int]] = {}
        self._recent_raw_115: deque[np.ndarray] = deque(maxlen=400)
        self._recent_ts_ns: deque[int] = deque(maxlen=400)
        self._last_frame: dict[str, Any] | None = None

        # Backend Short-Pulse Event Detector (tap -> peak -> release, zero steady-pressure requirement)
        self._pulse_enabled: bool = False
        self._pulse_finger: str = "index"
        self._pulse_trigger_th: float = 100.0
        self._pulse_release_ratio: float = 0.40
        self._pulse_allow_mock: bool = False
        self._pulse_state: str = "idle"  # "idle" | "active"
        self._pulse_pre_frames: deque[tuple[int, np.ndarray]] = deque(maxlen=5)
        self._pulse_active_frames: list[tuple[int, np.ndarray]] = []
        self._pulse_first_channel: int = 1
        self._pulse_seq: int = 0
        self._last_completed_pulse: dict[str, Any] | None = None

        # Precompute SDK -> policy joint permutation
        idx_map = {n: i for i, n in enumerate(SDK_JOINT_ORDER)}
        self._sdk_to_policy_perm = [idx_map[n] for n in DEFAULT_POLICY_JOINT_ORDER]
        pol_map = {n: i for i, n in enumerate(DEFAULT_POLICY_JOINT_ORDER)}
        self._policy_to_sdk_perm = [pol_map[n] for n in SDK_JOINT_ORDER]

        # Zero-drop recorder state
        self.recording: bool = False
        self.record_path: Path | None = None
        self._record_fh = None
        self._record_frames: int = 0
        self._record_t0_ns: int = 0
        self.events: list[dict[str, Any]] = []

        # Hardware SDK handle (lazy imported only when user connects real Revo3)
        self._hw_sdk = None
        self._hw_client = None
        self._last_temps_sdk = np.full(21, np.nan, dtype=np.float32)
        self._last_errors_sdk: list[int] = [0] * 21
        self._last_collision_active: bool = False
        self._last_temp_poll_t: float = 0.0
        self._last_bus_ms: float = 1.4
        self._bus_ms_history: list[float] = []
        self._sample_lock = asyncio.Lock()
        self._pose_lock = asyncio.Lock()
        self.active_calib_pose: str = "open"
        self._mock_pose_sdk_deg: np.ndarray | None = None

        # Live-Tail JSONL state (monitors running policy logs without RS485 contention)
        self.tail_path: Path | None = None
        self._tail_search_dirs: list[Path] = []
        self._tail_offset: int = 0
        self._tail_inode: int | None = None
        self._tail_s2p_perm: list[int] = list(self._sdk_to_policy_perm)
        self._tail_touch_offsets: dict[str, list[float]] = {}
        self._tail_touch_offset_115: np.ndarray | None = None
        self._tail_threshold_on: float = 120.0
        self._tail_threshold_off: float = 70.0
        self._tail_prev_target_pol: np.ndarray | None = None
        self._tail_sensor_perm: dict[str, list[int]] | None = None
        self._tail_last_frame_mono: float = 0.0
        self._tail_last_payload: dict[str, Any] | None = None
        self._tail_frame_count: int = 0

    def apply_profile_yaml(self, profile_path: Path | None) -> dict[str, Any]:
        """Apply a Revo3Profile YAML or reset to safe built-in YJL defaults (MPR=-1, offset=0)."""
        if profile_path is None:
            self.profile_name = "builtin_yjl_default (MPR=-1, offset=0)"
            self.profile_path = None
            self.sdk_scale = np.asarray(DEFAULT_YJL_SDK_SCALE, dtype=np.float32)
            self.sdk_offset_rad = np.zeros(21, dtype=np.float32)
            return {
                "name": self.profile_name,
                "path": None,
                "flipped_joints": [SDK_JOINT_ORDER[i] for i in range(21) if self.sdk_scale[i] < 0],
                "nonzero_offsets_deg": {},
            }
        parsed = parse_profile_yaml(Path(profile_path))
        self.profile_name = parsed["name"]
        self.profile_path = parsed["path"]
        self.sdk_scale = parsed["sdk_scale"]
        self.sdk_offset_rad = parsed["sdk_offset_rad"]
        return {
            "name": parsed["name"],
            "path": parsed["path"],
            "flipped_joints": parsed["flipped_joints"],
            "nonzero_offsets_deg": parsed["nonzero_offsets_deg"],
            "baudrate": parsed["baudrate"],
            "slave_id": parsed["slave_id"],
        }

    def _hw_api(self, stark_name: str, revo3_name: str) -> Any:
        name = revo3_name if self.sdk_backend == "revo3" else stark_name
        fn = getattr(self._hw_client, name, None)
        if fn is None:
            raise RuntimeError(f"Connected SDK client ({self.sdk_backend}) does not expose '{name}'")
        return fn

    async def _close_hardware_client(self) -> None:
        if self._hw_client is not None and self._hw_sdk is not None:
            client = self._hw_client
            sdk = self._hw_sdk
            self._hw_client = None
            try:
                close_fn = getattr(sdk, "modbus_close", None)
                if close_fn is not None:
                    res = close_fn(client)
                    if inspect.isawaitable(res):
                        await res
            except Exception:
                pass
        else:
            self._hw_client = None

    def _apply_perm_115(self, vec_sdk_115: np.ndarray) -> np.ndarray:
        """Map an unpermuted 115-ch SDK vector into official CAD order using calibrated per-finger perms."""
        if not self.sensor_perm_by_finger:
            return vec_sdk_115
        out = vec_sdk_115.copy()
        for f_idx, finger in enumerate(FINGERS):
            perm = self.sensor_perm_by_finger.get(finger)
            if perm is not None:
                s0, s1 = FINGER_SPLITS[f_idx]
                out[s0:s1] = vec_sdk_115[s0:s1][perm]
        return out

    def _effective_thresholds(self) -> tuple[np.ndarray | float, np.ndarray | float]:
        on = self.threshold_on_115 if self.threshold_on_115 is not None else self.threshold_on
        off = self.threshold_off_115 if self.threshold_off_115 is not None else self.threshold_off
        return on, off

    def set_thresholds(
        self,
        *,
        on: float | Sequence[float],
        off: float | Sequence[float],
    ) -> dict[str, Any]:
        if isinstance(on, Sequence) and not isinstance(on, (str, bytes)):
            on_arr = np.asarray(on, dtype=np.float32).reshape(-1)
            off_arr = np.asarray(off, dtype=np.float32).reshape(-1)
            if on_arr.shape != (115,) or off_arr.shape != (115,):
                raise ValueError("Per-taxel thresholds must have length 115")
            if np.any(off_arr >= on_arr):
                raise ValueError("Every threshold_off must be strictly less than threshold_on")
            self.threshold_on_115 = on_arr
            self.threshold_off_115 = off_arr
            self.threshold_on = round(float(np.median(on_arr)), 1)
            self.threshold_off = round(float(np.median(off_arr)), 1)
            return {
                "mode": "per_taxel",
                "threshold_on": self.threshold_on,
                "threshold_off": self.threshold_off,
            }
        on_f = float(on)
        off_f = float(off)
        if not (math.isfinite(on_f) and math.isfinite(off_f)) or off_f >= on_f:
            raise ValueError("threshold_off must be strictly less than threshold_on")
        self.threshold_on = on_f
        self.threshold_off = off_f
        self.threshold_on_115 = None
        self.threshold_off_115 = None
        return {"mode": "scalar", "threshold_on": on_f, "threshold_off": off_f}

    def _read_system_resources(self) -> dict[str, Any]:
        """Lightweight /proc resource snapshot (no external psutil dependency required)."""
        load1, load5, load15 = (0.0, 0.0, 0.0)
        try:
            load1, load5, load15 = os.getloadavg()
        except OSError:
            pass
        mem_used_pct = None
        mem_avail_gb = None
        try:
            info = {}
            for line in Path("/proc/meminfo").read_text().splitlines():
                parts = line.split()
                if len(parts) >= 2:
                    info[parts[0].rstrip(":")] = float(parts[1])
            tot = info.get("MemTotal", 0.0)
            avail = info.get("MemAvailable", 0.0)
            if tot > 0:
                mem_used_pct = round((1.0 - avail / tot) * 100.0, 1)
                mem_avail_gb = round(avail / (1024.0 * 1024.0), 2)
        except OSError:
            pass
        bus_arr = np.asarray(self._bus_ms_history[-100:], dtype=np.float64) if self._bus_ms_history else np.array([0.0])
        return {
            "cpu_count": os.cpu_count() or 1,
            "load_avg": [round(load1, 2), round(load5, 2), round(load15, 2)],
            "mem_used_pct": mem_used_pct,
            "mem_avail_gb": mem_avail_gb,
            "bus_io_p50_ms": round(float(np.percentile(bus_arr, 50)), 2),
            "bus_io_p95_ms": round(float(np.percentile(bus_arr, 95)), 2),
            "bus_io_max_ms": round(float(bus_arr.max()), 2),
            "actual_hz": round(float(self._actual_hz), 1),
            "mode": self.mode,
            "sdk_backend": self.sdk_backend if self.mode == "hardware" else None,
            "port": self.port if self.mode == "hardware" else None,
            "baudrate": self.baudrate if self.mode == "hardware" else None,
            "slave_id": self.slave_id if self.mode == "hardware" else None,
            "profile_name": self.profile_name,
            "tail_file": str(self.tail_path.name) if (self.mode == "tail" and self.tail_path) else None,
            "tail_path": str(self.tail_path) if (self.mode == "tail" and self.tail_path) else None,
            "tail_frames": self._tail_frame_count if self.mode == "tail" else 0,
            "connected": self.connected,
            "baseline_active": self.baseline_mean_115 is not None,
            "baseline_id": self.baseline_id,
            "per_taxel_thresholds": self.threshold_on_115 is not None,
            "sensor_map_fingers": sorted(self.sensor_perm_by_finger.keys()),
            "recording": self.recording,
            "recorded_frames": self._record_frames,
            "record_path": str(self.record_path) if self.record_path else None,
            "active_calib_pose": self.active_calib_pose,
            "pulse_enabled": self._pulse_enabled,
            "pulse_state": self._pulse_state,
            "pulse_finger": self._pulse_finger,
            "pulse_seq": self._pulse_seq,
        }

    def apply_sensor_map(self, finger: str, sdk_channel_ids_1based: list[int]) -> None:
        """Apply a verified 1-based official->SDK channel permutation (output-layer only; never mutates raw buffer)."""
        if finger not in FINGERS:
            raise ValueError(f"Unknown finger: {finger}")
        n = FINGER_TIP_COUNTS[finger]
        ch = [int(x) for x in sdk_channel_ids_1based]
        if sorted(ch) != list(range(1, n + 1)):
            raise ValueError(f"Expected permutation of 1..{n} for {finger}")
        self.sensor_perm_by_finger[finger] = [x - 1 for x in ch]

    async def capture_baseline(self, num_frames: int = 20) -> dict[str, Any]:
        """Capture unloaded per-taxel mean & std in UNPERMUTED raw SDK order over N frames."""
        n_req = max(5, min(int(num_frames), 100))
        samples: list[np.ndarray] = []
        for _ in range(n_req):
            await self.sample_frame()
            if self._recent_raw_115:
                samples.append(np.asarray(self._recent_raw_115[-1], dtype=np.float64))
            await asyncio.sleep(min(0.05, 1.0 / max(self.rate_hz, 5.0)))
        if not samples:
            raise RuntimeError("未能采集到有效触觉帧")
        arr = np.stack(samples, axis=0)
        self.baseline_mean_115 = arr.mean(axis=0).astype(np.float32)
        self.baseline_std_115 = np.maximum(arr.std(axis=0), 1.0).astype(np.float32)
        self.baseline_id = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.monotonic_ns() % 10000):04d}"
        self._prev_bits = np.zeros(115, dtype=np.float32)
        self._reset_pulse_state()
        return {
            "frames": len(samples),
            "baseline_id": self.baseline_id,
            "baseline_mean_min": round(float(self.baseline_mean_115.min()), 2),
            "baseline_mean_max": round(float(self.baseline_mean_115.max()), 2),
            "baseline_std_median": round(float(np.median(self.baseline_std_115)), 2),
            "baseline_std_max": round(float(self.baseline_std_115.max()), 2),
            "baseline_mean_115": np.round(self.baseline_mean_115, 2).tolist(),
            "baseline_std_115": np.round(self.baseline_std_115, 2).tolist(),
        }

    def clear_baseline(self) -> dict[str, Any]:
        self.baseline_mean_115 = None
        self.baseline_std_115 = None
        self.baseline_id = None
        self._prev_bits = np.zeros(115, dtype=np.float32)
        self._reset_pulse_state()
        return {"baseline_active": False, "baseline_id": None}

    def _reset_pulse_state(self) -> None:
        self._pulse_state = "idle"
        self._pulse_pre_frames.clear()
        self._pulse_active_frames.clear()
        self._pulse_first_channel = 1

    def configure_pulse(
        self,
        *,
        enabled: bool,
        finger: str | None = None,
        trigger_th: float | None = None,
        release_ratio: float | None = None,
    ) -> dict[str, Any]:
        """Configure backend tap-peak-release short-pulse detector (zero steady-pressure hold)."""
        if finger is not None:
            if finger not in FINGERS:
                raise ValueError(f"Unknown finger: {finger}")
            if finger != self._pulse_finger:
                self._reset_pulse_state()
            self._pulse_finger = finger
        if trigger_th is not None:
            self._pulse_trigger_th = max(20.0, float(trigger_th))
        if release_ratio is not None:
            self._pulse_release_ratio = min(max(float(release_ratio), 0.15), 0.8)
        self._pulse_enabled = bool(enabled)
        if not self._pulse_enabled:
            self._reset_pulse_state()
        return {
            "enabled": self._pulse_enabled,
            "finger": self._pulse_finger,
            "trigger_th": self._pulse_trigger_th,
            "release_ratio": self._pulse_release_ratio,
            "state": self._pulse_state,
            "pulse_seq": self._pulse_seq,
        }

    def _update_pulse_detector(self, ts_ns: int, delta_sdk_115: np.ndarray) -> dict[str, Any]:
        """Advance backend short-pulse FSM on monotonic timestamped ΔADC vector (UNPERMUTED SDK order)."""
        hw_ready = (self.mode == "hardware") or self._pulse_allow_mock
        base_ready = self.baseline_mean_115 is not None
        status: dict[str, Any] = {
            "enabled": self._pulse_enabled,
            "finger": self._pulse_finger,
            "state": self._pulse_state,
            "ready": bool(self._pulse_enabled and hw_ready and base_ready),
            "trigger_th": self._pulse_trigger_th,
            "release_th": round(max(20.0, self._pulse_trigger_th * self._pulse_release_ratio), 1),
            "pulse_seq": self._pulse_seq,
            "completed_pulse": None,
        }
        if not (self._pulse_enabled and hw_ready and base_ready):
            if self._pulse_state != "idle":
                self._reset_pulse_state()
            status["state"] = self._pulse_state
            return status

        f_idx = FINGERS.index(self._pulse_finger)
        s0, s1 = FINGER_SPLITS[f_idx]
        vec = np.asarray(delta_sdk_115[s0:s1], dtype=np.float32).copy()
        peak_val = float(np.max(vec)) if len(vec) else 0.0
        rel_th = max(20.0, self._pulse_trigger_th * self._pulse_release_ratio)

        if self._pulse_state == "idle":
            if peak_val >= self._pulse_trigger_th:
                self._pulse_state = "active"
                self._pulse_active_frames = [(ts_ns, vec)]
                self._pulse_first_channel = int(np.argmax(vec) + 1)
            else:
                self._pulse_pre_frames.append((ts_ns, vec))
            status["state"] = self._pulse_state
            return status

        # state == "active": accumulate complete rise -> peak -> fall until clean release (or 6s cap)
        self._pulse_active_frames.append((ts_ns, vec))
        elapsed_ms = (ts_ns - self._pulse_active_frames[0][0]) * 1e-6
        if peak_val <= rel_th or len(self._pulse_active_frames) >= 120 or elapsed_ms >= 6000.0:
            frames = list(self._pulse_active_frames)
            pre = list(self._pulse_pre_frames)
            t0_ns = frames[0][0]
            t_end_ns = frames[-1][0]
            mat = np.stack([v for _, v in frames], axis=0)
            pos_mat = np.maximum(mat, 0.0)
            # Pick frame with strongest single-channel peak (immune to broad late hand-shake bleed)
            best_i = int(np.argmax(pos_mat.max(axis=1)))
            peak_vec = pos_mat[best_i]
            order = np.argsort(-peak_vec)
            top1_ch = int(order[0] + 1)
            top1_val = float(peak_vec[order[0]])
            top2_ch = int(order[1] + 1) if len(order) > 1 else 0
            top2_val = float(peak_vec[order[1]]) if len(order) > 1 else 0.0
            rise_ms = max(0.0, (frames[best_i][0] - t0_ns) * 1e-6)
            dur_ms = max(0.0, (t_end_ns - t0_ns) * 1e-6)
            pre_base_max = float(max((float(np.max(v)) for _, v in pre), default=0.0))
            post_base_max = float(peak_val)
            b_std = (
                self.baseline_std_115[s0:s1]
                if self.baseline_std_115 is not None
                else np.ones(s1 - s0, dtype=np.float32)
            )
            # Compact waveform trace (at most 40 frames) for post-hoc audit without bloating JSON
            stride = max(1, len(frames) // 40)
            wf_trace = [
                {
                    "dt_ms": round((t_i - t0_ns) * 1e-6, 1),
                    "max_val": round(float(np.max(v_i)), 1),
                    "top_ch": int(np.argmax(v_i) + 1),
                }
                for t_i, v_i in frames[::stride]
            ]
            self._pulse_seq += 1
            completed = {
                "pulse_seq": self._pulse_seq,
                "finger": self._pulse_finger,
                "baseline_id": self.baseline_id,
                "t_start_ns": int(t0_ns),
                "t_peak_ns": int(frames[best_i][0]),
                "t_end_ns": int(t_end_ns),
                "rise_ms": round(rise_ms, 1),
                "duration_ms": round(dur_ms, 1),
                "n_frames": len(frames),
                "first_channel_1based": self._pulse_first_channel,
                "peak_channel_1based": top1_ch,
                "peak_max": round(top1_val, 2),
                "top2_channel_1based": top2_ch,
                "top2_val": round(top2_val, 2),
                "pre_base_max": round(pre_base_max, 1),
                "post_base_max": round(post_base_max, 1),
                "peak_vector": np.round(peak_vec, 2).tolist(),
                "baseline_std": np.round(b_std, 2).tolist(),
                "waveform_trace": wf_trace,
            }
            self._last_completed_pulse = completed
            self._reset_pulse_state()
            status["state"] = "idle"
            status["pulse_seq"] = self._pulse_seq
            status["completed_pulse"] = completed
            return status

        status["state"] = "active"
        status["active_frames"] = len(self._pulse_active_frames)
        status["active_peak"] = round(float(max(float(np.max(v)) for _, v in self._pulse_active_frames)), 1)
        return status

    def get_recent_finger_peak(self, finger: str, window_frames: int = 20) -> dict[str, Any]:
        """Return peak baseline-subtracted UNPERMUTED SDK vector for one finger over recent live frames."""
        if finger not in FINGERS:
            raise ValueError(f"Unknown finger: {finger}")
        if not self._recent_raw_115:
            raise RuntimeError("No live frames buffered yet; open Live Console or sample a frame first.")
        f_idx = FINGERS.index(finger)
        s0, s1 = FINGER_SPLITS[f_idx]
        buf = np.stack(list(self._recent_raw_115)[-max(1, int(window_frames)) :], axis=0)[:, s0:s1]
        if self.baseline_mean_115 is not None:
            delta = buf - self.baseline_mean_115[None, s0:s1]
            b_std = self.baseline_std_115[s0:s1] if self.baseline_std_115 is not None else np.ones(s1 - s0)
        else:
            delta = buf
            b_std = np.maximum(buf.std(axis=0), 1.0)
        best_i = int(np.argmax(np.maximum(delta, 0.0).sum(axis=1)))
        peak_vec = np.maximum(delta[best_i], 0.0)
        return {
            "finger": finger,
            "peak_vector": np.round(peak_vec, 2).tolist(),
            "peak_max": round(float(peak_vec.max()), 2),
            "peak_channel_1based": int(np.argmax(peak_vec) + 1),
            "baseline_std": np.round(b_std, 2).tolist(),
            "baseline_active": self.baseline_mean_115 is not None,
            "baseline_id": self.baseline_id,
        }

    def start_recording(self, *, task: str = "revo3_u21t_live", object_name: str = "unknown", note: str = "") -> dict[str, Any]:
        if self.recording:
            return {"recording": True, "path": str(self.record_path), "frames": self._record_frames}
        ts_str = time.strftime("%Y%m%d_%H%M%S")
        safe_task = "".join(c if c.isalnum() or c in "-_" else "_" for c in task)[:32] or "live"
        path = self.recordings_dir / f"revo3_{safe_task}_{ts_str}.jsonl"
        self._record_fh = path.open("w", encoding="utf-8")
        self.record_path = path
        self.recording = True
        self._record_frames = 0
        self._record_t0_ns = time.monotonic_ns()
        self.events = []

        header = {
            "record_type": "header",
            "schema_version": "revo3_studio_v1",
            "created_unix_ns": time.time_ns(),
            "task": task,
            "rate_hz": self.rate_hz,
            "dry_run": self.mode != "hardware",
            "runtime_config": {
                "mode": self.mode,
                "sdk_backend": self.sdk_backend if self.mode == "hardware" else None,
                "hardware_profile": {"name": self.profile_name, "path": self.profile_path},
                "object": object_name,
                "grasp": {"object": object_name, "scale": 1.0},
                "note": note,
                "port": self.port,
                "baudrate": self.baudrate,
                "slave_id": self.slave_id,
                "velocity_source": "causal_linreg_35ms" if self.mode == "hardware" else self.mode,
                "touch_threshold_on": self.threshold_on,
                "touch_threshold_off": self.threshold_off,
                "touch_baseline_subtracted": self.baseline_mean_115 is not None,
                "joint_order": list(DEFAULT_POLICY_JOINT_ORDER),
                "sensor_map": {
                    "fingers": {
                        f: {"sdk_channel_ids_by_official_sensor_id": [i + 1 for i in perm]}
                        for f, perm in self.sensor_perm_by_finger.items()
                    }
                }
                if self.sensor_perm_by_finger
                else None,
            },
            "trial": {
                "trial_id": time.time_ns(),
                "hardware_session": self.mode,
                "object": object_name,
            },
        }
        self._record_fh.write(json.dumps(header, separators=(",", ":")) + "\n")
        self._record_fh.flush()
        return {"recording": True, "path": str(path), "frames": 0}

    def stop_recording(self) -> dict[str, Any]:
        if not self.recording or self._record_fh is None:
            return {"recording": False, "path": None, "frames": 0}
        footer = {
            "record_type": "footer",
            "closed_unix_ns": time.time_ns(),
            "frames": self._record_frames,
            "events": len(self.events),
            "status": "completed",
        }
        self._record_fh.write(json.dumps(footer, separators=(",", ":")) + "\n")
        self._record_fh.flush()
        self._record_fh.close()
        out = {"recording": False, "path": str(self.record_path), "frames": self._record_frames}
        self._record_fh = None
        self.recording = False
        return out

    def tag_event(self, label: str, detail: str = "") -> dict[str, Any]:
        now_ns = time.monotonic_ns()
        elapsed = (now_ns - self._record_t0_ns) * 1e-9 if self.recording else (time.monotonic() - self._t0)
        ev = {
            "record_type": "event",
            "timestamp_monotonic_ns": now_ns,
            "timestamp_unix_ns": time.time_ns(),
            "elapsed_s": round(elapsed, 3),
            "frame": self._record_frames if self.recording else self._frame_seq,
            "label": label,
            "detail": detail,
        }
        self.events.append(ev)
        if self.recording and self._record_fh is not None:
            self._record_fh.write(json.dumps(ev, separators=(",", ":")) + "\n")
            self._record_fh.flush()
        return ev

    async def read_device_health_snapshot(self) -> dict[str, Any]:
        """Strictly read-only hardware diagnostics snapshot (firmware, limits, temps, fault codes, touch mode)."""
        async with self._sample_lock:
            base = {
                "mode": self.mode,
                "sdk_backend": self.sdk_backend if self.mode == "hardware" else None,
                "port": self.port,
                "baudrate": self.baudrate,
                "slave_id": self.slave_id,
                "profile_name": self.profile_name,
                "flipped_joints": [SDK_JOINT_ORDER[i] for i in range(21) if float(self.sdk_scale[i]) < 0],
                "nonzero_offsets_deg": {
                    SDK_JOINT_ORDER[i]: round(math.degrees(float(self.sdk_offset_rad[i])), 2)
                    for i in range(21)
                    if abs(float(self.sdk_offset_rad[i])) > 1e-5
                },
                "read_only": True,
            }
            if self.mode != "hardware" or self._hw_client is None:
                return {
                    **base,
                    "ok": True,
                    "note": "当前非真机串口模式（模拟或 Live-Tail），仅展示配置摘要。",
                    "max_temp_c": 39.0 if self.mode == "mock" else None,
                    "error_joints": [],
                    "collision_active": False,
                }

            client = self._hw_client
            warnings: list[str] = []
            details: dict[str, Any] = {}

            # Firmware / device info
            for fn_name in ("get_device_info", "revo3_get_device_info"):
                fn = getattr(client, fn_name, None)
                if fn is not None:
                    try:
                        details["device_info"] = str(await fn(self.slave_id))
                        break
                    except Exception as exc:
                        warnings.append(f"device_info 读取失败: {exc}")

            # Motor status (errors + collision)
            try:
                status = await self._hw_api("v3_get_motor_status_data", "revo3_get_motor_status_data")(self.slave_id)
                errs = list(getattr(status, "error_codes", None) or getattr(status, "motor_error_codes", None) or [0] * 21)
                details["error_joints"] = [
                    {"motor": f"M{i}", "joint": SDK_JOINT_ORDER[i], "code": int(c)}
                    for i, c in enumerate(errs[:21])
                    if int(c) != 0
                ]
                if details["error_joints"]:
                    warnings.append(f"检出 {len(details['error_joints'])} 个电机存在非零故障码")
                details["collision_active"] = bool(getattr(status, "collision_active", False))
                if details["collision_active"]:
                    warnings.append("碰撞保护锁存处于激活状态")
            except Exception as exc:
                warnings.append(f"电机状态读取失败: {exc}")

            # Temperatures
            temp_fn = getattr(
                client,
                "revo3_get_all_motor_temperatures" if self.sdk_backend == "revo3" else "v3_get_all_motor_temperatures",
                None,
            )
            if temp_fn is not None:
                try:
                    t_arr = [float(x) for x in await temp_fn(self.slave_id)]
                    details["max_temp_c"] = round(max(t_arr), 1) if t_arr else None
                    details["min_temp_c"] = round(min(t_arr), 1) if t_arr else None
                    if t_arr and max(t_arr) >= 55.0:
                        warnings.append(f"最高电机温度偏高 ({max(t_arr):.1f}°C >= 55°C)")
                except Exception as exc:
                    warnings.append(f"温度读取失败: {exc}")

            # Touch modules + revo3 Pressure/Force check
            enabled_fn = getattr(
                client,
                "revo3_get_all_touch_modules_enabled" if self.sdk_backend == "revo3" else "v3_get_all_touch_modules_enabled",
                None,
            )
            if enabled_fn is not None:
                try:
                    mask = int(await enabled_fn(self.slave_id))
                    details["touch_enabled_mask_hex"] = f"0x{mask:03x}"
                    missing = [m for m in FINGERTIP_MODULE_IDS if not (mask & (1 << m))]
                    if missing:
                        warnings.append(f"指尖触觉模组未启用: {missing}")
                except Exception as exc:
                    warnings.append(f"触觉使能掩码读取失败: {exc}")

            if self.sdk_backend == "revo3":
                vendor_fn = getattr(client, "revo3_get_touch_vendor", None)
                if vendor_fn is not None:
                    try:
                        vendor = await vendor_fn(self.slave_id)
                        details["touch_vendor"] = str(vendor)
                        expected = getattr(getattr(self._hw_sdk, "TouchVendor", None), "Pressure", None)
                        if expected is not None and vendor != expected:
                            warnings.append(f"触觉厂商类型为 {vendor}，策略要求 TouchVendor.Pressure")
                    except Exception as exc:
                        warnings.append(f"触觉厂商校验失败: {exc}")
                val_fn = getattr(client, "revo3_get_touch_module_value_type", None)
                if val_fn is not None:
                    try:
                        vt = await val_fn(self.slave_id)
                        details["touch_value_type"] = str(vt)
                        try:
                            vt_int = int(vt)
                        except Exception:
                            vt_int = -1
                        if vt_int != 2 and "Force" not in str(vt):
                            warnings.append(f"触觉数值类型为 {vt}，要求 Force (2)")
                    except Exception as exc:
                        warnings.append(f"触觉数值类型读取失败: {exc}")

            return {**base, **details, "warnings": warnings, "ok": len(warnings) == 0}

    async def apply_calibration_pose(self, pose: str, *, duration_s: float = 1.0) -> dict[str, Any]:
        """Smoothly move adjacent fingers out of the way (soft MIT PD) for unobstructed flank probing."""
        spec = build_calibration_pose_sdk(pose)
        dur = float(np.clip(duration_s, 0.4, 3.0))

        if self.mode == "tail":
            raise RuntimeError("Live-Tail 追踪模式为只读，无法控制灵巧手电机。")

        if self.mode != "hardware" or self._hw_client is None:
            self.active_calib_pose = pose
            self._mock_pose_sdk_deg = None if pose in ("open", "relax") else np.asarray(spec["positions_sdk_deg"], dtype=np.float32)
            return {
                "applied": True,
                "mode": self.mode,
                "pose": pose,
                "label_zh": spec["label_zh"],
                "duration_s": 0.0 if spec["relax_only"] else dur,
                "positions_sdk_deg": spec["positions_sdk_deg"],
                "max_temp_c": None,
                "note": "模拟模式下已记录目标隔离姿态（连接真机后生效）。",
            }

        async with self._pose_lock:
            client = self._hw_client
            if client is None:
                raise RuntimeError("灵巧手未连接，无法执行姿态控制。")
            mit_fn = getattr(
                client,
                "revo3_hand_mit_control" if self.sdk_backend == "revo3" else "revo3_multi_mit_set_all",
                None,
            )
            if mit_fn is None:
                raise RuntimeError(f"当前 SDK 后端 ({self.sdk_backend}) 未暴露 MIT 柔顺控制接口。")

            status_fn = self._hw_api("v3_get_motor_status_data", "revo3_get_motor_status_data")
            temp_name = "revo3_get_all_motor_temperatures" if self.sdk_backend == "revo3" else "v3_get_all_motor_temperatures"
            temp_fn = getattr(client, temp_name, None)

            async with self._sample_lock:
                st = await status_fn(self.slave_id)
                q_cur_deg = np.asarray(st.positions, dtype=np.float32).reshape(-1)
                if q_cur_deg.shape != (21,):
                    raise RuntimeError(f"电机位置维度异常: {q_cur_deg.shape}")
                temps = self._last_temps_sdk.copy()
                if temp_fn is not None:
                    try:
                        t_arr = np.asarray(await temp_fn(self.slave_id), dtype=np.float32).reshape(-1)
                        if t_arr.shape == (21,):
                            temps = t_arr
                            self._last_temps_sdk = t_arr
                    except Exception:
                        pass

            finite_temps = temps[np.isfinite(temps)]
            max_temp = round(float(finite_temps.max()), 1) if len(finite_temps) else None
            zeros_21 = [0.0] * 21

            if spec["relax_only"]:
                async with self._sample_lock:
                    await mit_fn(
                        self.slave_id,
                        zeros_21,
                        zeros_21,
                        q_cur_deg.tolist(),
                        zeros_21,
                        zeros_21,
                    )
                self.active_calib_pose = "relax"
                return {
                    "applied": True,
                    "mode": "hardware",
                    "pose": "relax",
                    "label_zh": spec["label_zh"],
                    "duration_s": 0.0,
                    "positions_sdk_deg": [round(float(x), 2) for x in q_cur_deg],
                    "max_temp_c": max_temp,
                    "note": "已下发全指零刚度卸力 (kp=0, kd=0, 0 mA)，可安全降温。",
                }

            kp_arr = np.asarray(spec["kp"], dtype=np.float32)
            kd_arr = np.asarray(spec["kd"], dtype=np.float32)

            # Thermal interlock before any active motion
            if len(finite_temps):
                if float(finite_temps.max()) >= POSE_TEMP_GLOBAL_LIMIT_C:
                    hot_i = int(np.nanargmax(temps))
                    raise RuntimeError(
                        f"全局过温保护：{SDK_JOINT_ORDER[hot_i]} 已达 {temps[hot_i]:.1f}°C (≥ {POSE_TEMP_GLOBAL_LIMIT_C:.0f}°C)，已拦截运动，请先点「卸力散热」降温。"
                    )
                for i in range(21):
                    if kp_arr[i] > 0.0 and np.isfinite(temps[i]) and float(temps[i]) >= POSE_TEMP_ACTUATED_LIMIT_C:
                        raise RuntimeError(
                            f"过温保护：驱动电机 {SDK_JOINT_ORDER[i]} 已达 {temps[i]:.1f}°C (≥ {POSE_TEMP_ACTUATED_LIMIT_C:.0f}°C)，已拦截运动，请先点「卸力散热」降温。"
                        )

            # Keep unactuated (kp==0) joints pinned at measured position so controller sees 0 error & 0 torque
            target_deg = np.asarray(spec["positions_sdk_deg"], dtype=np.float32)
            target_deg = np.where(kp_arr > 0.0, target_deg, q_cur_deg)

            steps = max(12, int(round(dur * 25.0)))
            dt = dur / steps
            kp_list = kp_arr.tolist()
            kd_list = kd_arr.tolist()

            for s in range(1, steps + 1):
                alpha = 0.5 * (1.0 - math.cos(math.pi * s / steps))
                q_step = q_cur_deg + alpha * (target_deg - q_cur_deg)
                async with self._sample_lock:
                    await mit_fn(
                        self.slave_id,
                        kp_list,
                        kd_list,
                        q_step.tolist(),
                        zeros_21,
                        zeros_21,
                    )
                if s < steps:
                    await asyncio.sleep(dt)

            self.active_calib_pose = pose
            return {
                "applied": True,
                "mode": "hardware",
                "pose": pose,
                "label_zh": spec["label_zh"],
                "duration_s": dur,
                "positions_sdk_deg": [round(float(x), 2) for x in target_deg],
                "max_temp_c": max_temp,
                "note": f"已平滑到位（{dur:.1f}s 软 MIT 柔顺保持，最高温 {max_temp}°C）；标定完建议点「五指伸直」或「卸力散热」。",
            }

    def _reset_stream_buffers(self, *, clear_baseline: bool = True) -> None:
        self._recent_raw_115.clear()
        self._prev_bits = np.zeros(115, dtype=np.float32)
        self._vel_estimator.reset()
        self._last_sample_mono = None
        if clear_baseline:
            self.baseline_mean_115 = None
            self.baseline_std_115 = None

    def _resolve_latest_tail_file(self) -> Path | None:
        cands: list[Path] = []
        for root in self._tail_search_dirs:
            if not root.exists():
                continue
            if root.is_file() and root.suffix == ".jsonl":
                cands.append(root)
                continue
            try:
                for p in root.rglob("*.jsonl"):
                    if any(part in (".git", "sim", "real2sim_replay", "__pycache__") for part in p.parts):
                        continue
                    if p.name in ("memory.jsonl", "stage2_supervised_memory.jsonl"):
                        continue
                    if p.stat().st_size >= 128:
                        cands.append(p)
            except OSError:
                continue
        if not cands:
            return None
        cands.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return cands[0]

    def _init_tail_file(self, path: Path) -> None:
        self.tail_path = path.resolve()
        st = self.tail_path.stat()
        self._tail_inode = st.st_ino
        self._tail_offset = 0
        self._tail_s2p_perm = list(self._sdk_to_policy_perm)
        self._tail_touch_offsets = {}
        self._tail_touch_offset_115 = None
        self._tail_threshold_on = 120.0
        self._tail_threshold_off = 70.0
        self._tail_prev_target_pol = None
        self._tail_sensor_perm = None
        self._tail_frame_count = 0
        self._tail_last_payload = None
        self._tail_last_frame_mono = time.monotonic()

        # Scan existing file once to read header/init metadata and jump to the latest recorded frame
        last_frame_row: dict[str, Any] | None = None
        with self.tail_path.open("rb") as fh:
            for raw_line in fh:
                if not raw_line.strip():
                    continue
                try:
                    row = json.loads(raw_line.decode("utf-8", errors="replace"))
                except Exception:
                    continue
                self._ingest_tail_meta(row)
                if row.get("record_type") == "frame":
                    last_frame_row = row
                    self._tail_frame_count += 1
            self._tail_offset = fh.tell()

        if last_frame_row is not None:
            self._tail_last_payload = self._build_tail_frame_payload(last_frame_row)

    def _ingest_tail_meta(self, row: dict[str, Any]) -> None:
        if row.get("record_type") == "initialization":
            stage = row.get("stage")
            det = row.get("details") or {}
            if stage == "device_joint_limits":
                s_ord = det.get("sdk_joint_order")
                p_ord = det.get("policy_joint_order") or DEFAULT_POLICY_JOINT_ORDER
                if isinstance(s_ord, list) and len(s_ord) == 21:
                    s_map = {n: i for i, n in enumerate(s_ord)}
                    if all(n in s_map for n in p_ord):
                        self._tail_s2p_perm = [s_map[n] for n in p_ord]
            elif stage == "touch_baseline":
                offs = det.get("all_touch_modules_offset_sdk")
                if isinstance(offs, dict):
                    self._tail_touch_offsets = {str(k): [float(x) for x in v] for k, v in offs.items() if isinstance(v, list)}
                off_115 = det.get("offset_sdk")
                if isinstance(off_115, list) and len(off_115) == 115:
                    self._tail_touch_offset_115 = np.asarray(off_115, dtype=np.float32)
                if det.get("threshold_on") is not None:
                    self._tail_threshold_on = float(det["threshold_on"])
                if det.get("threshold_off") is not None:
                    self._tail_threshold_off = float(det["threshold_off"])
                ch_by_mod = det.get("sdk_channel_ids_by_module")
                if isinstance(ch_by_mod, list) and len(ch_by_mod) == len(FINGERS):
                    perm_map: dict[str, list[int]] = {}
                    ok = True
                    for f, ch in zip(FINGERS, ch_by_mod):
                        n_exp = FINGER_TIP_COUNTS[f]
                        if isinstance(ch, list) and len(ch) == n_exp and sorted(int(x) for x in ch) == list(range(1, n_exp + 1)):
                            perm_map[f] = [int(x) - 1 for x in ch]
                        else:
                            ok = False
                            break
                    if ok:
                        self._tail_sensor_perm = perm_map

    def _build_tail_frame_payload(self, row: dict[str, Any]) -> dict[str, Any]:
        q_pol = np.asarray(row.get("measured_policy_pos_rad") or [0.0] * 21, dtype=np.float32)
        target_pol = np.asarray(row.get("policy_target_rad") or q_pol, dtype=np.float32)
        mi = row.get("model_inputs") or {}
        dq_pol = np.asarray(
            mi.get("measured_velocity_rad_s") or row.get("measured_policy_vel_rad_s") or [0.0] * 21,
            dtype=np.float32,
        )
        mt = row.get("motor_telemetry") or {}
        cur_sdk = mt.get("current_sdk_ma") or mt.get("currents_ma") or [0.0] * 21
        cur_pol = np.asarray([float(cur_sdk[i]) for i in self._tail_s2p_perm], dtype=np.float32)
        temps_sdk = mt.get("temperatures_c") or mt.get("motor_temperatures_c")
        if isinstance(temps_sdk, list) and len(temps_sdk) == 21:
            temps_pol = [round(float(temps_sdk[i]), 1) for i in self._tail_s2p_perm]
        else:
            temps_pol = [None] * 21

        # Extract 115-ch raw ADC & bits
        mods = row.get("touch_modules_sdk_order") or row.get("all_touch_modules_sdk_order") or {}
        raw_parts = []
        for f in FINGERS:
            mid = str(FINGER_TIP_MODULE_ID[f])
            vals = mods.get(mid) if isinstance(mods, dict) else None
            if vals is None and isinstance(mods, dict):
                vals = mods.get(int(mid))
            if isinstance(vals, list) and len(vals) == FINGER_TIP_COUNTS[f]:
                arr = np.asarray(vals, dtype=np.float32)
                if self._tail_sensor_perm and f in self._tail_sensor_perm:
                    arr = arr[self._tail_sensor_perm[f]]
                raw_parts.append(arr)
            else:
                raw_parts.append(np.zeros(FINGER_TIP_COUNTS[f], dtype=np.float32))
        touch_raw = np.concatenate(raw_parts, axis=0)
        # Compute real baseline-subtracted ΔADC using the trial's own touch_baseline offset
        if self._tail_touch_offset_115 is not None and len(self._tail_touch_offset_115) == 115:
            touch_delta = touch_raw - self._tail_touch_offset_115
        elif self._tail_touch_offsets:
            off_parts = []
            for f in FINGERS:
                mid = str(FINGER_TIP_MODULE_ID[f])
                off_v = self._tail_touch_offsets.get(mid)
                if off_v and len(off_v) == FINGER_TIP_COUNTS[f]:
                    oa = np.asarray(off_v, dtype=np.float32)
                    if self._tail_sensor_perm and f in self._tail_sensor_perm:
                        oa = oa[self._tail_sensor_perm[f]]
                    off_parts.append(oa)
                else:
                    off_parts.append(np.zeros(FINGER_TIP_COUNTS[f], dtype=np.float32))
            touch_delta = touch_raw - np.concatenate(off_parts, axis=0)
        else:
            touch_delta = touch_raw
        bits_src = mi.get("student_tactile_frame") or row.get("touch_bits_115") or [0] * 115
        bits = [int(float(b) > 0.5) for b in bits_src[:115]]

        # Palm & 5 finger-pad peak delta
        all_mods = row.get("all_touch_modules_sdk_order") or {}
        palm_pads: dict[str, float] = {}
        if isinstance(all_mods, dict):
            for name, mid in PALM_PAD_MODULES:
                vals = all_mods.get(mid) or all_mods.get(int(mid))
                if isinstance(vals, list) and vals:
                    off = self._tail_touch_offsets.get(mid)
                    if off and len(off) == len(vals):
                        peak = max(float(v) - float(o) for v, o in zip(vals, off))
                    else:
                        peak = max(float(v) for v in vals)
                    palm_pads[name] = round(peak, 1)

        diag = row.get("diagnostics") or {}
        aw_raw = diag.get("anti_windup_clamped_joints")
        if isinstance(aw_raw, list):
            aw_joints = [str(x) for x in aw_raw]
            aw_count = len(aw_joints)
        elif isinstance(aw_raw, (int, float)):
            aw_joints = []
            aw_count = max(0, int(aw_raw))
        else:
            aw_joints = []
            aw_count = 0
        err_codes = mt.get("motor_error_code") or []
        ec_ints = [int(x) for x in err_codes] if isinstance(err_codes, list) else []
        highload_0x900 = sum(1 for x in ec_ints if x == 0x900)
        real_fault_err = sum(1 for x in ec_ints if x not in (0, 0x800, 0x900))
        coll_raw = mt.get("collision_active", False)
        collision = any(bool(x) for x in coll_raw) if isinstance(coll_raw, (list, tuple)) else bool(coll_raw)

        track_err = (
            np.round(np.rad2deg(self._tail_prev_target_pol - q_pol), 2).tolist()
            if self._tail_prev_target_pol is not None
            else None
        )
        self._tail_prev_target_pol = target_pol.copy()

        fk = self.hand_model.fk_skeleton_and_taxels(q_pol, DEFAULT_POLICY_JOINT_ORDER)
        fk_target = self.hand_model.fk_skeleton_and_taxels(target_pol, DEFAULT_POLICY_JOINT_ORDER)
        lag_ms = float(row.get("loop_lag_s", 0.0)) * 1000.0
        self._bus_ms_history.append(lag_ms)
        if len(self._bus_ms_history) > 300:
            self._bus_ms_history = self._bus_ms_history[-300:]

        return {
            "seq": self._frame_seq,
            "elapsed_s": round(time.monotonic() - self._t0, 3),
            "mode": "tail",
            "tail_frame": int(row.get("frame", self._tail_frame_count)),
            "target_available": True,
            "q_deg": np.round(np.rad2deg(q_pol), 2).tolist(),
            "target_deg": np.round(np.rad2deg(target_pol), 2).tolist(),
            "err_deg": np.round(np.rad2deg(target_pol - q_pol), 2).tolist(),
            "track_err_deg": track_err,
            "dq_rad_s": np.round(dq_pol, 3).tolist(),
            "current_ma": np.round(cur_pol, 1).tolist(),
            "temp_c": temps_pol,
            "touch_raw_115": np.round(touch_raw, 1).tolist(),
            "touch_delta_115": np.round(touch_delta, 1).tolist(),
            "touch_bits_115": bits,
            "touch_threshold_on": self._tail_threshold_on,
            "touch_threshold_off": self._tail_threshold_off,
            "palm_pads_delta": palm_pads,
            "anti_windup_clamped": aw_joints,
            "anti_windup_count": aw_count,
            "motor_error_count": real_fault_err,
            "motor_highload_0x900_count": highload_0x900,
            "collision_active": collision,
            "fk": fk,
            "fk_target": fk_target,
            "resources": self._read_system_resources(),
        }

    def _poll_tail_frame(self) -> dict[str, Any]:
        # If no explicit file or file not yet created, search latest
        if self.tail_path is None or not self.tail_path.exists():
            cand = self._resolve_latest_tail_file()
            if cand is not None:
                self._init_tail_file(cand)
        else:
            st = self.tail_path.stat()
            if st.st_ino != self._tail_inode or st.st_size < self._tail_offset:
                self._init_tail_file(self.tail_path)
            elif st.st_size > self._tail_offset:
                last_row = None
                with self.tail_path.open("rb") as fh:
                    fh.seek(self._tail_offset)
                    for raw_line in fh:
                        if not raw_line.endswith(b"\n"):
                            break  # partial write in progress; wait for newline
                        self._tail_offset = fh.tell()
                        try:
                            row = json.loads(raw_line.decode("utf-8", errors="replace"))
                        except Exception:
                            continue
                        self._ingest_tail_meta(row)
                        if row.get("record_type") == "frame":
                            last_row = row
                            self._tail_frame_count += 1
                if last_row is not None:
                    self._tail_last_frame_mono = time.monotonic()
                    self._tail_last_payload = self._build_tail_frame_payload(last_row)

        if self._tail_last_payload is not None:
            payload = dict(self._tail_last_payload)
            payload["seq"] = self._frame_seq
            payload["tail_idle_s"] = round(max(0.0, time.monotonic() - self._tail_last_frame_mono), 2)
            payload["resources"] = self._read_system_resources()
            return payload

        # Waiting cleanly for first frame
        zeros = np.zeros(21, dtype=np.float32)
        fk = self.hand_model.fk_skeleton_and_taxels(zeros, DEFAULT_POLICY_JOINT_ORDER)
        return {
            "seq": self._frame_seq,
            "elapsed_s": round(time.monotonic() - self._t0, 3),
            "mode": "tail",
            "tail_waiting": True,
            "q_deg": [0.0] * 21,
            "target_deg": [0.0] * 21,
            "err_deg": [0.0] * 21,
            "dq_rad_s": [0.0] * 21,
            "current_ma": [0.0] * 21,
            "temp_c": [None] * 21,
            "touch_raw_115": [0.0] * 115,
            "touch_delta_115": [0.0] * 115,
            "touch_bits_115": [0] * 115,
            "palm_pads_delta": {},
            "anti_windup_clamped": [],
            "motor_error_count": 0,
            "collision_active": False,
            "fk": fk,
            "fk_target": fk,
            "resources": self._read_system_resources(),
        }

    async def switch_mode(
        self,
        mode: str,
        *,
        port: str | None = None,
        slave_id: int = 127,
        baudrate: int = 5000000,
        backend: str = "revo3",
        profile_path: str | None = None,
        tail_path: str | None = None,
        tail_search_dirs: Sequence[Path] | None = None,
    ) -> dict[str, Any]:
        """Switch between Mock Simulator, real Revo3 U21T hardware, and Live-Tail JSONL mode."""
        async with self._sample_lock:
            if profile_path is not None:
                try:
                    self.apply_profile_yaml(Path(profile_path) if profile_path else None)
                except Exception as exc:
                    return {"mode": self.mode, "connected": False, "error": f"Profile 加载失败: {exc}"}

            if mode == "mock":
                await self._close_hardware_client()
                self._hw_sdk = None
                self.mode = "mock"
                self.connected = True
                self.port = None
                self.tail_path = None
                self._reset_stream_buffers(clear_baseline=True)
                return {"mode": "mock", "connected": True, "message": "已切换至内置 Revo3 U21T 模拟演示源"}

            if mode == "tail":
                await self._close_hardware_client()
                self._hw_sdk = None
                self.mode = "tail"
                self.connected = True
                self.port = None
                self._reset_stream_buffers(clear_baseline=True)
                self._tail_search_dirs = [Path(d) for d in (tail_search_dirs or [self.recordings_dir])]
                self.tail_path = None
                self._tail_last_payload = None
                if tail_path:
                    tp = Path(tail_path).expanduser().resolve()
                    if not tp.exists():
                        return {"mode": "tail", "connected": False, "error": f"指定跟踪日志不存在: {tp}"}
                    self._init_tail_file(tp)
                else:
                    latest = self._resolve_latest_tail_file()
                    if latest is not None:
                        self._init_tail_file(latest)
                return {
                    "mode": "tail",
                    "connected": True,
                    "tail_path": str(self.tail_path) if self.tail_path else None,
                    "message": (
                        f"Live-Tail 已挂接：{self.tail_path.name}（只读跟踪，不占用 RS485 串口）"
                        if self.tail_path
                        else "Live-Tail 已就绪，等待新策略日志写入..."
                    ),
                }

            if mode == "hardware":
                await self._close_hardware_client()
                try:
                    resolved_backend, sdk = _load_hardware_sdk(backend)
                except Exception as exc:
                    return {"mode": self.mode, "connected": False, "error": str(exc)}

                client = None
                try:
                    if hasattr(sdk, "init_logging"):
                        sdk.init_logging()
                    target_port = port
                    target_baud = int(baudrate)
                    target_slave = int(slave_id)

                    if resolved_backend == "revo3" and not target_port:
                        raise ValueError("bc_revo3_sdk 后端需要显式填写串口路径（如 /dev/ttyUSB0 或 /dev/serial/by-id/...）。")

                    if not target_port:
                        detected = await sdk.auto_detect_modbus_revo3()
                        if not detected:
                            raise RuntimeError("未自动检测到 Revo3 RS485 设备")
                        if isinstance(detected, (tuple, list)) and len(detected) == 4:
                            _, target_port, det_baud, det_slave = detected
                            if det_baud:
                                target_baud = int(det_baud)
                            if det_slave is not None:
                                target_slave = int(det_slave)
                        elif isinstance(detected, (tuple, list)):
                            target_port = str(detected[0])
                        else:
                            target_port = str(detected)

                    baud_enum = _resolve_baudrate_enum(sdk, target_baud)
                    client = await sdk.modbus_open(str(target_port), baud_enum)

                    self._hw_sdk = sdk
                    self._hw_client = client
                    self.sdk_backend = resolved_backend
                    self.slave_id = int(target_slave)

                    warnings: list[str] = []
                    # Read-only touch vendor & Force mode verification for bc_revo3_sdk
                    if resolved_backend == "revo3":
                        vendor_fn = getattr(client, "revo3_get_touch_vendor", None)
                        if vendor_fn is not None:
                            vendor = await vendor_fn(self.slave_id)
                            expected_v = getattr(getattr(sdk, "TouchVendor", None), "Pressure", None)
                            if expected_v is not None and vendor != expected_v:
                                warnings.append(f"触觉模组厂商={vendor}（需 TouchVendor.Pressure）")
                        val_fn = getattr(client, "revo3_get_touch_module_value_type", None)
                        if val_fn is not None:
                            vt = await val_fn(self.slave_id)
                            try:
                                vt_int = int(vt)
                            except Exception:
                                vt_int = -1
                            if vt_int != 2 and "Force" not in str(vt):
                                warnings.append(f"触觉数值类型={vt}（需 Force/2，请在运行脚本或固件侧切换）")

                    enabled_fn_name = (
                        "revo3_get_all_touch_modules_enabled"
                        if resolved_backend == "revo3"
                        else "v3_get_all_touch_modules_enabled"
                    )
                    enabled_fn = getattr(client, enabled_fn_name, None)
                    if enabled_fn is not None:
                        enabled_mask = int(await enabled_fn(self.slave_id))
                        req_mask = sum(1 << mid for mid in FINGERTIP_MODULE_IDS)
                        missing = [m for m in FINGERTIP_MODULE_IDS if (req_mask & ~enabled_mask) & (1 << m)]
                        if missing:
                            warnings.append(f"指尖触觉模组 {missing} 未启用 (mask=0x{enabled_mask:x})")

                    self.mode = "hardware"
                    self.connected = True
                    self.port = str(target_port)
                    self.baudrate = int(target_baud)
                    self.tail_path = None
                    self._last_temps_sdk = np.full(21, np.nan, dtype=np.float32)
                    self._last_temp_poll_t = 0.0
                    self._reset_stream_buffers(clear_baseline=True)
                    out: dict[str, Any] = {
                        "mode": "hardware",
                        "sdk_backend": resolved_backend,
                        "connected": True,
                        "port": self.port,
                        "baudrate": self.baudrate,
                        "slave_id": self.slave_id,
                        "profile_name": self.profile_name,
                    }
                    if warnings:
                        out["warning"] = "；".join(warnings)
                    return out
                except Exception as exc:
                    self._hw_client = client
                    self._hw_sdk = sdk
                    await self._close_hardware_client()
                    self._hw_sdk = None
                    return {"mode": self.mode, "connected": False, "error": f"真机连接失败: {exc}"}

            raise ValueError(f"Unknown mode: {mode}")

    async def _sample_hardware_frame(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, list[float]], np.ndarray]:
        """Read one 21-DoF motor + UNPERMUTED 115-taxel fingertip snapshot from real SDK."""
        status = await self._hw_api("v3_get_motor_status_data", "revo3_get_motor_status_data")(self.slave_id)
        t_read_ns = time.monotonic_ns()
        q_sdk_raw = np.asarray(status.positions, dtype=np.float32).reshape(-1) * DEG_TO_RAD
        cur_sdk = np.asarray(status.currents, dtype=np.float32).reshape(-1)
        if q_sdk_raw.shape != (21,) or cur_sdk.shape != (21,):
            raise RuntimeError(
                f"Unexpected SDK motor telemetry shape: pos={q_sdk_raw.shape}, cur={cur_sdk.shape}"
            )
        err_codes = getattr(status, "error_codes", None) or getattr(status, "motor_error_codes", None)
        if err_codes is not None and len(err_codes) == 21:
            self._last_errors_sdk = [int(x) for x in err_codes]
        self._last_collision_active = bool(getattr(status, "collision_active", False))

        # Apply Revo3Profile sim2real_joint_offset and sim2real_joint_scale BEFORE permuting to policy order
        q_sdk_aligned = (q_sdk_raw - self.sdk_offset_rad) / self.sdk_scale
        perm = self._sdk_to_policy_perm
        q_pol = q_sdk_aligned[perm]
        # Causal sliding-window OLS velocity replaces corrupt SDK velocity register
        dq_pol = self._vel_estimator.push(t_read_ns, q_pol)

        # Throttled temperature poll (~1 Hz) so we don't add RS485 overhead every 20 Hz tick
        now_t = time.monotonic()
        if now_t - self._last_temp_poll_t >= 1.0:
            self._last_temp_poll_t = now_t
            temp_name = "revo3_get_all_motor_temperatures" if self.sdk_backend == "revo3" else "v3_get_all_motor_temperatures"
            temp_fn = getattr(self._hw_client, temp_name, None)
            if temp_fn is not None:
                try:
                    t_vals = await temp_fn(self.slave_id)
                    arr = np.asarray(t_vals, dtype=np.float32).reshape(-1)
                    if arr.shape == (21,):
                        self._last_temps_sdk = arr
                except Exception:
                    pass

        # Bulk touch read (1 bus transaction) with per-module fallback
        touch_modules: dict[str, list[float]] = {}
        bulk_name = "revo3_get_all_touch_data" if self.sdk_backend == "revo3" else "v3_get_all_touch_data"
        bulk_fn = getattr(self._hw_client, bulk_name, None)
        if bulk_fn is not None:
            data = await bulk_fn(self.slave_id)
            mods = data.modules
            for mid in FINGERTIP_MODULE_IDS:
                vals = np.asarray(mods[mid], dtype=np.float32).reshape(-1)
                touch_modules[str(mid)] = [float(v) for v in vals]
        else:
            mod_fn = self._hw_api("v3_get_touch_module_data", "revo3_get_touch_module_data")
            for mid in FINGERTIP_MODULE_IDS:
                vals = np.asarray(await mod_fn(self.slave_id, mid), dtype=np.float32).reshape(-1)
                touch_modules[str(mid)] = [float(v) for v in vals]

        # Keep touch_raw_sdk_115 STRICTLY UNPERMUTED so baseline subtraction and calibration stay channel-pure
        raw_parts: list[np.ndarray] = []
        for finger in FINGERS:
            mid = str(FINGER_TIP_MODULE_ID[finger])
            arr = np.asarray(touch_modules[mid], dtype=np.float32)
            expected = FINGER_TIP_COUNTS[finger]
            if arr.shape != (expected,):
                raise RuntimeError(f"Touch module {mid} ({finger}) returned {arr.shape[0]} values, expected {expected}")
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Touch module {mid} ({finger}) contains non-finite values")
            raw_parts.append(arr)
        touch_raw_sdk_115 = np.concatenate(raw_parts, axis=0)

        return q_pol, dq_pol, cur_sdk[perm], self._last_temps_sdk[perm], touch_modules, touch_raw_sdk_115

    async def sample_frame(self) -> dict[str, Any]:
        """Acquire one live frame (21 DoF + 115 tip tactile + FK + system health)."""
        async with self._sample_lock:
            now_mono = time.monotonic()
            if self._last_sample_mono is not None:
                dt_obs = now_mono - self._last_sample_mono
                if 0.002 <= dt_obs <= 5.0:
                    inst_hz = 1.0 / dt_obs
                    self._actual_hz = 0.8 * self._actual_hz + 0.2 * inst_hz
            self._last_sample_mono = now_mono

            self._frame_seq += 1
            if self.mode == "tail":
                payload = self._poll_tail_frame()
                self._last_frame = payload
                return payload

            t_start = time.monotonic_ns()
            elapsed = now_mono - self._t0

            if self.mode == "hardware" and self._hw_client is not None:
                q_pol, dq_pol, cur_pol, temps_pol, touch_modules, touch_raw_sdk = await self._sample_hardware_frame()
                target_pol = q_pol.copy()
            else:
                phase = elapsed * 1.4
                base_q = np.array(
                    [
                        -0.15, 0.16, 0.02, 0.15, 1.48,
                        1.12, 1.18, 0.96, 1.02, 1.32,
                        0.22, 0.30, 0.18, 0.20, 0.42,
                        0.06, 0.08, 0.12, 0.08, 0.12, 0.05,
                    ],
                    dtype=np.float32,
                )
                wave = np.zeros(21, dtype=np.float32)
                for idx, off in ((5, 0.0), (7, 1.1), (8, 2.2), (6, 3.3), (14, 0.6)):
                    wave[idx] = 0.16 * math.sin(phase + off)
                for idx, off in ((10, 0.3), (12, 1.4), (13, 2.5), (11, 3.6), (19, 0.9)):
                    wave[idx] = 0.12 * math.sin(phase + off)
                target_pol = base_q + wave
                lag_wave = np.zeros(21, dtype=np.float32)
                lag_wave[14] = 0.08 + 0.06 * max(0.0, math.sin(phase * 0.5))
                q_pol = target_pol - lag_wave + np.random.normal(0.0, 0.002, size=21).astype(np.float32)
                dq_pol = (0.20 * np.cos(phase + np.linspace(0, 3, 21))).astype(np.float32)
                cur_pol = (140.0 + 240.0 * np.abs(wave) / 0.16 + np.random.normal(0, 8, size=21)).astype(np.float32)
                cur_pol[14] = min(595.0, float(cur_pol[14] + 220.0 * max(0.0, math.sin(phase * 0.5))))
                temps_pol = (35.0 + 4.0 * np.sin(elapsed * 0.05 + np.arange(21) * 0.2)).astype(np.float32)

                touch_modules = {}
                raw_parts = []
                for f_idx, finger in enumerate(FINGERS):
                    geom = self.hand_model.fingers[finger]
                    uv = geom.uv_mm
                    c_u = 4.0 * math.sin(phase + f_idx * 1.1)
                    c_v = 4.0 * math.cos(phase * 0.8 + f_idx * 0.9)
                    d2 = (uv[:, 0] - c_u) ** 2 + (uv[:, 1] - c_v) ** 2
                    amp = 420.0 * max(0.0, math.sin(phase + f_idx * 1.1) + 0.45)
                    vals = amp * np.exp(-0.5 * d2 / (2.4 ** 2)) + np.random.uniform(2.0, 14.0, size=len(uv))
                    touch_modules[str(FINGER_TIP_MODULE_ID[finger])] = np.round(vals, 1).tolist()
                    raw_parts.append(vals.astype(np.float32))
                touch_raw_sdk = np.concatenate(raw_parts, axis=0)

            t_end = time.monotonic_ns()
            bus_ms = (t_end - t_start) * 1e-6 + (1.2 if self.mode == "mock" else 0.0)
            self._last_bus_ms = bus_ms
            self._bus_ms_history.append(bus_ms)
            if len(self._bus_ms_history) > 300:
                self._bus_ms_history = self._bus_ms_history[-300:]

            # Store UNPERMUTED raw SDK vector + monotonic timestamp for calibration, baseline & pulse detector
            self._recent_raw_115.append(touch_raw_sdk.copy())
            self._recent_ts_ns.append(int(t_end))

            # Baseline subtraction happens in raw SDK order; sensor_perm is applied ONLY to display & binarized outputs
            delta_sdk = touch_raw_sdk - self.baseline_mean_115 if self.baseline_mean_115 is not None else touch_raw_sdk
            pulse_status = self._update_pulse_detector(int(t_end), delta_sdk)
            touch_raw_display = self._apply_perm_115(touch_raw_sdk)
            touch_signal = self._apply_perm_115(delta_sdk)

            th_on, th_off = self._effective_thresholds()
            bits = np.where(
                touch_signal > th_on,
                1.0,
                np.where(touch_signal < th_off, 0.0, self._prev_bits),
            ).astype(np.float32)
            self._prev_bits = bits

            fk = self.hand_model.fk_skeleton_and_taxels(q_pol, DEFAULT_POLICY_JOINT_ORDER)
            fk_target = self.hand_model.fk_skeleton_and_taxels(target_pol, DEFAULT_POLICY_JOINT_ORDER)

            # Zero-drop append if recording
            if self.recording and self._record_fh is not None:
                cur_sdk_order = [round(float(cur_pol[i]), 2) for i in self._policy_to_sdk_perm]
                temps_sdk_order = [
                    None if (not math.isfinite(float(temps_pol[i]))) else round(float(temps_pol[i]), 1)
                    for i in self._policy_to_sdk_perm
                ]
                rec = {
                    "record_type": "frame",
                    "frame": self._record_frames,
                    "timestamp_monotonic_ns": t_end,
                    "timestamp_unix_ns": time.time_ns(),
                    "measured_policy_pos_rad": [round(float(x), 6) for x in q_pol],
                    "policy_target_rad": [round(float(x), 6) for x in target_pol],
                    "measured_policy_vel_rad_s": [round(float(x), 5) for x in dq_pol],
                    "touch_modules_sdk_order": touch_modules,
                    "touch_bits_115": [int(b) for b in bits],
                    "motor_telemetry": {
                        "current_sdk_ma": cur_sdk_order,
                        "currents_ma": cur_sdk_order,
                        "temperatures_c": temps_sdk_order,
                        "motor_error_code": list(self._last_errors_sdk),
                        "collision_active": bool(self._last_collision_active),
                    },
                    "loop_lag_s": round(bus_ms * 1e-3, 5),
                }
                self._record_fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self._record_fh.flush()
                self._record_frames += 1

            temps_json = [None if (not math.isfinite(float(x))) else round(float(x), 1) for x in temps_pol]
            target_avail = self.mode != "hardware"
            err_ints = [int(x) for x in self._last_errors_sdk]
            frame_payload = {
                "seq": self._frame_seq,
                "elapsed_s": round(elapsed, 3),
                "mode": self.mode,
                "target_available": target_avail,
                "q_deg": np.round(np.rad2deg(q_pol), 2).tolist(),
                "target_deg": np.round(np.rad2deg(target_pol), 2).tolist() if target_avail else None,
                "err_deg": np.round(np.rad2deg(target_pol - q_pol), 2).tolist() if target_avail else None,
                "dq_rad_s": np.round(dq_pol, 3).tolist(),
                "current_ma": np.round(cur_pol, 1).tolist(),
                "temp_c": temps_json,
                "touch_raw_115": np.round(touch_raw_display, 1).tolist(),
                "touch_raw_sdk_115": np.round(touch_raw_sdk, 1).tolist(),
                "touch_delta_115": np.round(touch_signal, 1).tolist(),
                "touch_delta_sdk_115": np.round(delta_sdk, 1).tolist(),
                "touch_bits_115": [int(b) for b in bits],
                "motor_error_count": sum(1 for x in err_ints if x not in (0, 0x800, 0x900)),
                "motor_highload_0x900_count": sum(1 for x in err_ints if x == 0x900),
                "collision_active": bool(self._last_collision_active),
                "fk": fk,
                "fk_target": fk_target if target_avail else None,
                "pulse_status": pulse_status,
                "resources": self._read_system_resources(),
            }
            self._last_frame = frame_payload
            return frame_payload
