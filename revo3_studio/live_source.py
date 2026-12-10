"""Live Revo3 U21T telemetry stream source (Mock Simulator + optional bc-stark-sdk Hardware),
zero-drop JSONL recorder, semantic hotkey event tagger, and system/bus resource monitor.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

from .hardware_spec import (
    DEFAULT_POLICY_JOINT_ORDER,
    FINGER_TIP_COUNTS,
    FINGER_TIP_MODULE_ID,
    FINGERS,
    REVO3_TOUCH_MODULES,
    SDK_JOINT_ORDER,
    Revo3HandModel,
)


class LiveRevo3Manager:
    """Manage live Revo3 U21T state, recording, semantic events, and system telemetry."""

    def __init__(self, hand_model: Revo3HandModel, recordings_dir: Path) -> None:
        self.hand_model = hand_model
        self.recordings_dir = Path(recordings_dir)
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

        self.mode: str = "mock"  # "mock" | "hardware"
        self.connected: bool = True
        self.port: str | None = None
        self.slave_id: int = 127
        self.rate_hz: float = 20.0
        self.threshold_on: float = 120.0
        self.threshold_off: float = 70.0
        self._t0: float = time.monotonic()
        self._frame_seq: int = 0
        self._prev_bits = np.zeros(115, dtype=np.float32)

        # Zero-drop recorder state
        self.recording: bool = False
        self.record_path: Path | None = None
        self._record_fh = None
        self._record_frames: int = 0
        self._record_t0_ns: int = 0
        self.events: list[dict[str, Any]] = []

        # Hardware SDK handle (lazy imported only when user connects real Revo3)
        self._hw_client = None
        self._last_bus_ms: float = 1.4
        self._bus_ms_history: list[float] = []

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
            "connected": self.connected,
            "recording": self.recording,
            "recorded_frames": self._record_frames,
            "record_path": str(self.record_path) if self.record_path else None,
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
                "object": object_name,
                "note": note,
                "port": self.port,
                "slave_id": self.slave_id,
                "touch_threshold_on": self.threshold_on,
                "touch_threshold_off": self.threshold_off,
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

    async def switch_mode(self, mode: str, *, port: str | None = None, slave_id: int = 127) -> dict[str, Any]:
        """Switch between Mock Simulator and real Revo3 U21T hardware via bc-stark-sdk."""
        if mode == "mock":
            self._hw_client = None
            self.mode = "mock"
            self.connected = True
            self.port = None
            return {"mode": "mock", "connected": True, "message": "Switched to built-in Revo3 U21T Mock Simulator"}

        if mode == "hardware":
            try:
                from bc_stark_sdk import main_mod  # type: ignore
            except Exception as exc:
                return {
                    "mode": self.mode,
                    "connected": False,
                    "error": f"bc-stark-sdk not available in this Python environment ({exc}). Install revo3_studio[hardware] on the robot station.",
                }
            try:
                if port:
                    client = await main_mod.modbus_open(port, 5000000)
                else:
                    ports = await main_mod.auto_detect_modbus_revo3()
                    if not ports:
                        raise RuntimeError("No Revo3 RS485 device auto-detected")
                    port = ports[0]
                    client = await main_mod.modbus_open(port, 5000000)
                self._hw_client = client
                self.mode = "hardware"
                self.connected = True
                self.port = port
                self.slave_id = int(slave_id)
                return {"mode": "hardware", "connected": True, "port": port, "slave_id": self.slave_id}
            except Exception as exc:
                self._hw_client = None
                return {"mode": self.mode, "connected": False, "error": f"Hardware connect failed: {exc}"}

        raise ValueError(f"Unknown mode: {mode}")

    async def sample_frame(self) -> dict[str, Any]:
        """Acquire one live frame (21 DoF + 115 tip / 11-module tactile + FK + system health)."""
        t_start = time.monotonic_ns()
        elapsed = time.monotonic() - self._t0
        self._frame_seq += 1

        if self.mode == "hardware" and self._hw_client is not None:
            # Hardware path via bc-stark-sdk
            status = await self._hw_client.revo3_get_motor_status(self.slave_id)
            q_sdk = np.deg2rad(np.asarray(status.positions, dtype=np.float32))
            dq_sdk = np.deg2rad(np.asarray(status.speeds, dtype=np.float32))
            cur_sdk = np.asarray(status.currents, dtype=np.float32)
            temps_sdk = np.asarray(getattr(status, "temperatures", [34.0] * 21), dtype=np.float32)
            # Reorder SDK -> policy order
            idx_map = {n: i for i, n in enumerate(SDK_JOINT_ORDER)}
            perm = [idx_map[n] for n in DEFAULT_POLICY_JOINT_ORDER]
            q_pol = q_sdk[perm]
            dq_pol = dq_sdk[perm]
            cur_pol = cur_sdk[perm]
            temps_pol = temps_sdk[perm]
            target_pol = q_pol.copy()
            touch_modules = {}
            for mid in (1, 3, 5, 7, 9):
                vals = await self._hw_client.revo3_get_touch_module_data(self.slave_id, mid)
                touch_modules[str(mid)] = [float(v) for v in vals]
            touch_raw = np.concatenate([np.asarray(touch_modules[str(FINGER_TIP_MODULE_ID[f])], dtype=np.float32) for f in FINGERS])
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
            # Simulated actuator lag & occasional M16 load
            lag_wave = np.zeros(21, dtype=np.float32)
            lag_wave[14] = 0.08 + 0.06 * max(0.0, math.sin(phase * 0.5))
            q_pol = target_pol - lag_wave + np.random.normal(0.0, 0.002, size=21).astype(np.float32)
            dq_pol = (0.20 * np.cos(phase + np.linspace(0, 3, 21))).astype(np.float32)
            cur_pol = (140.0 + 240.0 * np.abs(wave) / 0.16 + np.random.normal(0, 8, size=21)).astype(np.float32)
            cur_pol[14] = min(595.0, float(cur_pol[14] + 220.0 * max(0.0, math.sin(phase * 0.5))))
            temps_pol = (35.0 + 4.0 * np.sin(elapsed * 0.05 + np.arange(21) * 0.2)).astype(np.float32)

            # Gaussian-PSF tactile response across all 5 fingertips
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

        # Hysteresis binarization
        bits = np.where(
            touch_raw > self.threshold_on,
            1.0,
            np.where(touch_raw < self.threshold_off, 0.0, self._prev_bits),
        ).astype(np.float32)
        self._prev_bits = bits

        fk = self.hand_model.fk_skeleton_and_taxels(q_pol, DEFAULT_POLICY_JOINT_ORDER)
        fk_target = self.hand_model.fk_skeleton_and_taxels(target_pol, DEFAULT_POLICY_JOINT_ORDER)

        # Zero-drop append if recording
        if self.recording and self._record_fh is not None:
            sdk_idx_map = {n: i for i, n in enumerate(DEFAULT_POLICY_JOINT_ORDER)}
            cur_sdk_order = [float(cur_pol[sdk_idx_map[n]]) for n in SDK_JOINT_ORDER]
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
                "motor_telemetry": {"currents_ma": [round(x, 2) for x in cur_sdk_order]},
                "loop_lag_s": round(bus_ms * 1e-3, 5),
            }
            self._record_fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
            self._record_fh.flush()
            self._record_frames += 1

        return {
            "seq": self._frame_seq,
            "elapsed_s": round(elapsed, 3),
            "mode": self.mode,
            "q_deg": np.round(np.rad2deg(q_pol), 2).tolist(),
            "target_deg": np.round(np.rad2deg(target_pol), 2).tolist(),
            "err_deg": np.round(np.rad2deg(target_pol - q_pol), 2).tolist(),
            "dq_rad_s": np.round(dq_pol, 3).tolist(),
            "current_ma": np.round(cur_pol, 1).tolist(),
            "temp_c": np.round(temps_pol, 1).tolist(),
            "touch_raw_115": np.round(touch_raw, 1).tolist(),
            "touch_bits_115": [int(b) for b in bits],
            "fk": fk,
            "fk_target": fk_target,
            "resources": self._read_system_resources(),
            "recent_events": self.events[-8:],
        }
