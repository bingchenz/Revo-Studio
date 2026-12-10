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

Add any external project's log directory with `--data-dir /path/to/logs` (repeatable), or point to a custom RevoLab checkout via `REVOLAB_ROOT=/path/to/RevoLab`.

## 2. Three Integrated Workspaces

1. **Live Console**:
   - Switch between the built-in Revo3 U21T Mock Simulator and real hardware (`bc-stark-sdk`).
   - Interactive 3D FK skeleton + ghost target + 115-taxel fingertip heatmap + 21-DoF tabular monitor (85%/95% current saturation alerts) + `/resources` bus/CPU/RAM telemetry.
   - Zero-drop JSONL recorder (`revo3_studio_v1`) with hotkey semantic event tagging (`1–5`).
2. **Replay & Fault Slice**:
   - Auto-loads RevoLab policy logs, 100 Hz SysID logs, and `revo3_studio_v1` recordings.
   - Automatically detects and highlights anomalies (`init_grasp_error`, `joint_tracking_lag`, `current_saturation`, `tactile_blank`, `finger_zero_touch`, `bus_timing_jitter`) directly on the timeline scrubber.
   - **Export AI Fault Slice**: exports a compact `< 2 MB` bundle (`slice_manifest.json`, `slice_summary.md`, `slice_data.npz`, `anomaly_report.json`, `keyframes_mosaic.png`) for direct human-to-Agent root-cause analysis.
3. **Tactile Calibration Lab**:
   - Hungarian Linear Sum Assignment bijection solver with 3 mathematical verification gates (`Bijection`, `SNR & Separation`, `Spatial Distance-Crosstalk Spearman Monotonicity`) and empirical silicone PSF $\sigma$ fitting.
   - 4-metric binary tactile parity audit (Taxel IoU/F1, Area Ratio, Active Frame Rate Gap, CoP Error in mm).
   - Ready-to-slice watertight STL downloads for the Ø1.8 mm point-mapping probe and Ø6.0 mm PSF spread probe (`probes/`).

## 3. 3D-Printable Tactile Calibration Probes

Generated directly in `probes/` from the registered Revo3 U21T CAD taxel pitch (thumb minimum pitch = `2.57 mm`, four-finger minimum pitch = `3.30 mm`):

- `probes/revo3_probe_point_1p8mm.stl` — Ø1.8 mm hemispherical tip (`0.70 × 2.57 mm`), prevents bridging two adjacent thumb taxels while protecting silicone.
- `probes/revo3_probe_spread_6p0mm.stl` — Ø6.0 mm hemispherical tip for empirical silicone PSF spread verification.
- Print settings: insulating **PLA or PETG** (never carbon-fiber/conductive), vertical tip-up, `0.12 mm` layer height, 3 walls, 100% infill in top 25 mm tip, no supports needed; lightly smooth tip dome with 800–1000 grit sandpaper before use.
