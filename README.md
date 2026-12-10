# Revo3 Studio — Universal Monitoring, Replay & Tactile Calibration Workbench for Revo3 U21T

Standalone, zero-build, project-agnostic monitoring and diagnostic platform for **BrainCo Revo3 U21T** (21-DoF right hand, 11 tactile modules / 446 channels, 115 registered fingertip taxels).

Zero dependency on Isaac Lab, PyTorch, ROS, or Node.js — clone this repository on any Linux workstation or robot host and launch in one command (optional GPU PhysX / Isaac Sim replay is enabled automatically when `RevoLab` is present at `~/RevoLab` or `REVOLAB_ROOT`).

- **中文使用与触觉标定实战指南**：[`docs/USER_GUIDE_ZH.md`](docs/USER_GUIDE_ZH.md)

## 1. Quick Start (1-Minute Deployment)

```bash
# On workstation or robot host (Python >= 3.10)
pip install -e .

# Optional: real hardware SDK (on robot station)
pip install -e ".[hardware]"

# Launch (auto-discovers local recordings & RevoLab real-robot logs if present)
revo3-studio --host 0.0.0.0 --port 8765
# Or without installing:
PYTHONPATH=. python -m revo3_studio --host 127.0.0.1 --port 8765
```

Add any external project's log directory with `--data-dir /path/to/logs` (repeatable), point to a custom RevoLab checkout via `REVOLAB_ROOT=/path/to/RevoLab`, and optionally set `REVOLAB_PYTHON=/path/to/revolab/bin/python` when running Revo3 Studio from a lightweight Python environment.

## 2. Three Integrated Workspaces

1. **Live Console & Live-Tail**:
   - Switch between the built-in Revo3 U21T Mock Simulator, read-only real hardware (`bc-revo3-sdk` / `bc-stark-sdk` with `Revo3Profile` scale/offset alignment, causal sliding-window velocity estimation, and read-only device health check), and **Live-Tail** (incrementally monitors running closed-loop JSONL logs without RS485 port contention).
   - Interactive 3D FK skeleton + ghost target + 115-taxel fingertip heatmap + palm/finger-pad chips + 21-DoF tabular monitor (current saturation & temperature alerts) + `/resources` bus/CPU/RAM/FPS telemetry.
   - Zero-drop JSONL recorder (`revo3_studio_v1`) with hotkey semantic event tagging (`1–5`) and one-click jump to replay on stop.
2. **Replay & Fault Slice**:
   - Auto-loads RevoLab policy logs, 100 Hz SysID logs, `revo3_studio_v1` recordings, and drag-and-drop `.jsonl` files.
   - Parses MIT `kp/kd`, hardware profile, palm & 5-pad activation, motor error codes, `anti_windup_clamped_joints`, and `events` timeline markers; displays 4-track synchronized scopes (selectable 21-DoF joint, independent current, tactile, speed/lag) and grouped expandable anomalies.
   - **Export AI Fault Slice**: exports a compact `< 2 MB` bundle (`slice_manifest.json`, `slice_summary.md`, `slice_data.npz`, `anomaly_report.json`, `keyframes_mosaic.png`) including paired PhysX simulation arrays and window-local CoP tactile parity for direct human-to-Agent root-cause analysis.
3. **Tactile Calibration Lab (4-Step Wizard + Offline Joint Audit)**:
   - Persistent 5-finger calibration progress (`recordings/calibration_state.json`), single-operator **Spacebar + Auto-Latch** capture with beep & auto-advance, unpermuted raw SDK baseline isolation, and `<5`-finger export guard.
   - Hungarian Linear Sum Assignment bijection solver with 3 mathematical verification gates (`Bijection`, `SNR & Separation`, `Spatial Distance-Crosstalk Spearman Monotonicity`) and empirical silicone PSF $\sigma$ fitting.
   - Per-finger current-referenced hysteresis threshold calibration anchored to `initialization.touch_baseline` unloaded frames with `tactile_thresholds.yaml` export and 1-click Live Monitor apply.
   - Real paired 4-metric binary tactile parity audit (Taxel IoU/F1, Area Ratio, Active Frame Rate Gap, CoP Error in mm) + offline SysID joint zero-offset & velocity-source RMSE audit.
   - Ready-to-slice watertight STL downloads for the Ø1.8 mm point-mapping probe and Ø6.0 mm PSF spread probe (`probes/`).

## 3. 3D-Printable Tactile Calibration Probes

Generated directly in `probes/` from the registered Revo3 U21T CAD taxel pitch (thumb minimum pitch = `2.57 mm`, four-finger minimum pitch = `3.30 mm`):

- `probes/revo3_probe_point_1p8mm.stl` — Ø1.8 mm hemispherical tip (`0.70 × 2.57 mm`), prevents bridging two adjacent thumb taxels while protecting silicone.
- `probes/revo3_probe_spread_6p0mm.stl` — Ø6.0 mm hemispherical tip for empirical silicone PSF spread verification.
- Print settings: insulating **PLA or PETG** (never carbon-fiber/conductive), vertical tip-up, `0.12 mm` layer height, 3 walls, 100% infill in top 25 mm tip, no supports needed; lightly smooth tip dome with 800–1000 grit sandpaper before use.
