"""Live Revo3 U21T telemetry stream source (Mock Simulator + bc-stark-sdk / bc-revo3-sdk Hardware),
zero-drop JSONL recorder, semantic hotkey event tagger, baseline calibration, and resource monitor.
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
from typing import Any, Mapping

import numpy as np

from .hardware_spec import (
    DEFAULT_POLICY_JOINT_ORDER,
    FINGER_TIP_COUNTS,
    FINGER_TIP_MODULE_ID,
    FINGERS,
    SDK_JOINT_ORDER,
    Revo3HandModel,
)

DEG_TO_RAD = math.pi / 180.0
RPM_TO_RAD_S = 2.0 * math.pi / 60.0
FINGERTIP_MODULE_IDS: tuple[int, ...] = (1, 3, 5, 7, 9)


def _load_hardware_sdk(backend: str = "stark") -> tuple[str, Any]:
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


class LiveRevo3Manager:
    """Manage live Revo3 U21T state, recording, baseline subtraction, events, and system telemetry."""

    def __init__(self, hand_model: Revo3HandModel, recordings_dir: Path) -> None:
        self.hand_model = hand_model
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self.mode: str = "mock"  # "mock" | "hardware"
        self.sdk_backend: str = "stark"  # "stark" | "revo3"
        self.connected: bool = True
        self.port: str | None = None
        self.baudrate: int = 5000000
        self.slave_id: int = 126
        self.rate_hz: float = 20.0
        self.threshold_on: float = 120.0
        self.threshold_off: float = 70.0
        self._t0: float = time.monotonic()
        self._frame_seq: int = 0
        self._prev_bits = np.zeros(115, dtype=np.float32)

        # Unloaded tactile baseline & optional calibrated official->SDK channel map
        self.baseline_mean_115: np.ndarray | None = None
        self.baseline_std_115: np.ndarray | None = None
        self.sensor_perm_by_finger: dict[str, list[int]] = {}
        self._recent_raw_115: deque[np.ndarray] = deque(maxlen=80)
        self._last_frame: dict[str, Any] | None = None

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
        self._last_temp_poll_t: float = 0.0
        self._last_bus_ms: float = 1.4
        self._bus_ms_history: list[float] = []
        self._sample_lock = asyncio.Lock()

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
            "mode": self.mode,
            "sdk_backend": self.sdk_backend if self.mode == "hardware" else None,
            "connected": self.connected,
            "baseline_active": self.baseline_mean_115 is not None,
            "sensor_map_fingers": sorted(self.sensor_perm_by_finger.keys()),
            "recording": self.recording,
            "recorded_frames": self._record_frames,
            "record_path": str(self.record_path) if self.record_path else None,
        }

    def apply_sensor_map(self, finger: str, sdk_channel_ids_1based: list[int]) -> None:
        """Apply a verified 1-based official->SDK channel permutation for live readout."""
        if finger not in FINGERS:
            raise ValueError(f"Unknown finger: {finger}")
        n = FINGER_TIP_COUNTS[finger]
        ch = [int(x) for x in sdk_channel_ids_1based]
        if sorted(ch) != list(range(1, n + 1)):
            raise ValueError(f"Expected permutation of 1..{n} for {finger}")
        self.sensor_perm_by_finger[finger] = [x - 1 for x in ch]

    async def capture_baseline(self, num_frames: int = 20) -> dict[str, Any]:
        """Capture unloaded per-taxel mean & std over N frames for baseline-subtracted hysteresis."""
        n_req = max(5, min(int(num_frames), 100))
        samples: list[np.ndarray] = []
        for _ in range(n_req):
            frame = await self.sample_frame()
            samples.append(np.asarray(frame["touch_raw_115"], dtype=np.float64))
            await asyncio.sleep(min(0.05, 1.0 / max(self.rate_hz, 5.0)))
        arr = np.stack(samples, axis=0)
        self.baseline_mean_115 = arr.mean(axis=0).astype(np.float32)
        self.baseline_std_115 = np.maximum(arr.std(axis=0), 1.0).astype(np.float32)
        self._prev_bits = np.zeros(115, dtype=np.float32)
        return {
            "frames": n_req,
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
        self._prev_bits = np.zeros(115, dtype=np.float32)
        return {"baseline_active": False}

    def get_recent_finger_peak(self, finger: str, window_frames: int = 20) -> dict[str, Any]:
        """Return peak baseline-subtracted SDK vector for one finger over recent live frames."""
        if finger not in FINGERS:
            raise ValueError(f"Unknown finger: {finger}")
        if not self._recent_raw_115:
            raise RuntimeError("No live frames buffered yet; open Live Console or sample a frame first.")
        splits = [0, 31, 52, 73, 94, 115]
        f_idx = FINGERS.index(finger)
        s0, s1 = splits[f_idx], splits[f_idx + 1]
        buf = np.stack(list(self._recent_raw_115)[-max(1, int(window_frames)) :], axis=0)[:, s0:s1]
        if self.baseline_mean_115 is not None:
            delta = buf - self.baseline_mean_115[None, s0:s1]
            b_std = self.baseline_std_115[s0:s1] if self.baseline_std_115 is not None else np.ones(s1 - s0)
        else:
            delta = buf
            b_std = np.maximum(buf.std(axis=0), 1.0)
        # Pick the frame with highest total positive activation in window
        best_i = int(np.argmax(np.maximum(delta, 0.0).sum(axis=1)))
        peak_vec = np.maximum(delta[best_i], 0.0)
        return {
            "finger": finger,
            "peak_vector": np.round(peak_vec, 2).tolist(),
            "peak_max": round(float(peak_vec.max()), 2),
            "peak_channel_1based": int(np.argmax(peak_vec) + 1),
            "baseline_std": np.round(b_std, 2).tolist(),
            "baseline_active": self.baseline_mean_115 is not None,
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
                "object": object_name,
                "grasp": {"object": object_name, "scale": 1.0},
                "note": note,
                "port": self.port,
                "baudrate": self.baudrate,
                "slave_id": self.slave_id,
                "touch_threshold_on": self.threshold_on,
                "touch_threshold_off": self.threshold_off,
                "touch_baseline_subtracted": self.baseline_mean_115 is not None,
                "joint_order": list(DEFAULT_POLICY_JOINT_ORDER),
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

    async def switch_mode(
        self,
        mode: str,
        *,
        port: str | None = None,
        slave_id: int = 126,
        baudrate: int = 5000000,
        backend: str = "stark",
    ) -> dict[str, Any]:
        """Switch between Mock Simulator and real Revo3 U21T hardware via bc-stark-sdk / bc-revo3-sdk."""
        async with self._sample_lock:
            if mode == "mock":
                await self._close_hardware_client()
                self._hw_sdk = None
                self.mode = "mock"
                self.connected = True
                self.port = None
                self._prev_bits = np.zeros(115, dtype=np.float32)
                return {"mode": "mock", "connected": True, "message": "已切换至内置 Revo3 U21T 模拟演示源"}

            if mode == "hardware":
                await self._close_hardware_client()
                try:
                    resolved_backend, sdk = _load_hardware_sdk(backend)
                except Exception as exc:
                    return {
                        "mode": self.mode,
                        "connected": False,
                        "error": str(exc),
                    }

                client = None
                try:
                    if hasattr(sdk, "init_logging"):
                        sdk.init_logging()
                    target_port = port
                    target_baud = int(baudrate)
                    target_slave = int(slave_id)

                    if resolved_backend == "revo3" and not target_port:
                        raise ValueError("bc_revo3_sdk 后端需要显式填写串口路径（如 /dev/ttyUSB0）。")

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

                    # Validate touch modules enabled (read-only check; never silently reset pressure baseline)
                    self._hw_sdk = sdk
                    self._hw_client = client
                    self.sdk_backend = resolved_backend
                    self.slave_id = int(target_slave)

                    enabled_fn_name = (
                        "revo3_get_all_touch_modules_enabled"
                        if resolved_backend == "revo3"
                        else "v3_get_all_touch_modules_enabled"
                    )
                    enabled_fn = getattr(client, enabled_fn_name, None)
                    touch_warning = None
                    if enabled_fn is not None:
                        enabled_mask = int(await enabled_fn(self.slave_id))
                        req_mask = sum(1 << mid for mid in FINGERTIP_MODULE_IDS)
                        missing = [m for m in FINGERTIP_MODULE_IDS if (req_mask & ~enabled_mask) & (1 << m)]
                        if missing:
                            touch_warning = f"指尖触觉模组 {missing} 当前未启用（enabled_mask=0x{enabled_mask:x}）"

                    self.mode = "hardware"
                    self.connected = True
                    self.port = str(target_port)
                    self.baudrate = int(target_baud)
                    self._last_temps_sdk = np.full(21, np.nan, dtype=np.float32)
                    self._last_temp_poll_t = 0.0
                    self._prev_bits = np.zeros(115, dtype=np.float32)
                    out: dict[str, Any] = {
                        "mode": "hardware",
                        "sdk_backend": resolved_backend,
                        "connected": True,
                        "port": self.port,
                        "baudrate": self.baudrate,
                        "slave_id": self.slave_id,
                    }
                    if touch_warning:
                        out["warning"] = touch_warning
                    return out
                except Exception as exc:
                    self._hw_client = client
                    self._hw_sdk = sdk
                    await self._close_hardware_client()
                    self._hw_sdk = None
                    return {"mode": self.mode, "connected": False, "error": f"真机连接失败: {exc}"}

            raise ValueError(f"Unknown mode: {mode}")

    async def _sample_hardware_frame(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, list[float]], np.ndarray]:
        """Read one 21-DoF motor + 115-taxel fingertip snapshot from real SDK."""
        status = await self._hw_api("v3_get_motor_status_data", "revo3_get_motor_status_data")(self.slave_id)
        q_sdk = np.asarray(status.positions, dtype=np.float32).reshape(-1) * DEG_TO_RAD
        dq_sdk = np.asarray(status.velocities, dtype=np.float32).reshape(-1) * RPM_TO_RAD_S
        cur_sdk = np.asarray(status.currents, dtype=np.float32).reshape(-1)
        if q_sdk.shape != (21,) or dq_sdk.shape != (21,) or cur_sdk.shape != (21,):
            raise RuntimeError(
                f"Unexpected SDK motor telemetry shape: pos={q_sdk.shape}, vel={dq_sdk.shape}, cur={cur_sdk.shape}"
            )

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

        raw_parts: list[np.ndarray] = []
        for finger in FINGERS:
            mid = str(FINGER_TIP_MODULE_ID[finger])
            arr = np.asarray(touch_modules[mid], dtype=np.float32)
            expected = FINGER_TIP_COUNTS[finger]
            if arr.shape != (expected,):
                raise RuntimeError(f"Touch module {mid} ({finger}) returned {arr.shape[0]} values, expected {expected}")
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Touch module {mid} ({finger}) contains non-finite values")
            perm = self.sensor_perm_by_finger.get(finger)
            if perm is not None:
                arr = arr[perm]
            raw_parts.append(arr)
        touch_raw = np.concatenate(raw_parts, axis=0)

        perm = self._sdk_to_policy_perm
        return q_sdk[perm], dq_sdk[perm], cur_sdk[perm], self._last_temps_sdk[perm], touch_modules, touch_raw

    async def sample_frame(self) -> dict[str, Any]:
        """Acquire one live frame (21 DoF + 115 tip tactile + FK + system health)."""
        async with self._sample_lock:
            t_start = time.monotonic_ns()
            elapsed = time.monotonic() - self._t0
            self._frame_seq += 1

            if self.mode == "hardware" and self._hw_client is not None:
                q_pol, dq_pol, cur_pol, temps_pol, touch_modules, touch_raw = await self._sample_hardware_frame()
                target_pol = q_pol.copy()
            else:
                # Built-in realistic Revo3 U21T mock stream simulating dynamic in-hand gait + silicone PSF contact
                phase = elapsed * 1.4
                base_q = np.array(
                    [
                        -0.15, 0.16, 0.02, 0.15, 1.48,  # MPRs + thumb_CMP
                        1.12, 1.18, 0.96, 1.02, 1.32,   # MCPs + thumb_CMR
                        0.22, 0.30, 0.18, 0.20, 0.42,   # PIPs + thumb_MCP
                        0.06, 0.08, 0.12, 0.08, 0.12, 0.05,  # DIPs + thumb_PIP/DIP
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
                touch_raw = np.concatenate(raw_parts, axis=0)

            t_end = time.monotonic_ns()
            bus_ms = (t_end - t_start) * 1e-6 + (1.2 if self.mode == "mock" else 0.0)
            self._last_bus_ms = bus_ms
            self._bus_ms_history.append(bus_ms)
            if len(self._bus_ms_history) > 300:
                self._bus_ms_history = self._bus_ms_history[-300:]

            self._recent_raw_115.append(touch_raw.copy())

            # Baseline-subtracted hysteresis binarization when baseline is calibrated
            touch_signal = touch_raw - self.baseline_mean_115 if self.baseline_mean_115 is not None else touch_raw
            bits = np.where(
                touch_signal > self.threshold_on,
                1.0,
                np.where(touch_signal < self.threshold_off, 0.0, self._prev_bits),
            ).astype(np.float32)
            self._prev_bits = bits

            fk = self.hand_model.fk_skeleton_and_taxels(q_pol, DEFAULT_POLICY_JOINT_ORDER)
            fk_target = self.hand_model.fk_skeleton_and_taxels(target_pol, DEFAULT_POLICY_JOINT_ORDER)

            # Zero-drop append if recording
            if self.recording and self._record_fh is not None:
                cur_sdk_order = [round(float(cur_pol[i]), 2) for i in self._policy_to_sdk_perm]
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
                    },
                    "loop_lag_s": round(bus_ms * 1e-3, 5),
                }
                self._record_fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
                self._record_fh.flush()
                self._record_frames += 1

            temps_json = [None if (not math.isfinite(float(x))) else round(float(x), 1) for x in temps_pol]
            frame_payload = {
                "seq": self._frame_seq,
                "elapsed_s": round(elapsed, 3),
                "mode": self.mode,
                "q_deg": np.round(np.rad2deg(q_pol), 2).tolist(),
                "target_deg": np.round(np.rad2deg(target_pol), 2).tolist(),
                "err_deg": np.round(np.rad2deg(target_pol - q_pol), 2).tolist(),
                "dq_rad_s": np.round(dq_pol, 3).tolist(),
                "current_ma": np.round(cur_pol, 1).tolist(),
                "temp_c": temps_json,
                "touch_raw_115": np.round(touch_raw, 1).tolist(),
                "touch_delta_115": np.round(touch_signal, 1).tolist(),
                "touch_bits_115": [int(b) for b in bits],
                "fk": fk,
                "fk_target": fk_target,
                "resources": self._read_system_resources(),
                "recent_events": self.events[-8:],
            }
            self._last_frame = frame_payload
            return frame_payload
