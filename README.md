# Revo3 Studio — Universal Monitoring, Replay & Tactile Calibration Workbench for Revo3 U21T

Standalone, zero-build, project-agnostic monitoring and diagnostic platform for **BrainCo Revo3 U21T** (21-DoF right hand, 11 tactile modules / 446 channels, 115 registered fingertip taxels).

Zero dependency on Isaac Lab, PyTorch, ROS, or Node.js — clone this repository on any Linux workstation or robot host and launch in one command (optional GPU PhysX / Isaac Sim replay is enabled automatically when `RevoLab` is present at `~/RevoLab` or `REVOLAB_ROOT`).

- **中文使用与触觉标定实战指南**：[`docs/USER_GUIDE_ZH.md`](docs/USER_GUIDE_ZH.md)
- **2026-12-11 真机触觉标定报告与硬件结论**：[`docs/CALIBRATION_REPORT_20261211.md`](docs/CALIBRATION_REPORT_20261211.md)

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
2. **Replay & Fault Slice (`v0.4.0` Credibility Upgrades)**:
   - Auto-loads RevoLab policy logs, 100 Hz SysID logs, `revo3_studio_v1` recordings, and drag-and-drop `.jsonl` files.
   - Parses MIT `kp/kd`, hardware profile, palm & 5-pad activation, **split real collision vs `0x900` high-load status**, **both integer & list `anti_windup_clamped_joints`**, **dual tracking residual (`u[t-1]-q[t]`) vs command demand (`u[t]-q[t]`)**, trial-own baseline `ΔADC` + systematic negative-drift alerts (`<-120 ΔADC`), time-aligned Real2Sim parity (`sim[k]` vs `real[k+1]`) with `low_torque_cfg` / mass mismatch warnings, and full **115-sensor numbered bar chart (`labelStep=1` with horizontal scroll + `ΔADC / raw / bits / XOR` modes)**.
   - **Export AI Fault Slice**: exports a compact `< 2 MB` bundle (`slice_manifest.json`, `slice_summary.md`, `slice_data.npz`, `anomaly_report.json`, `keyframes_mosaic.png`) including paired PhysX simulation arrays and window-local CoP tactile parity for direct human-to-Agent root-cause analysis.
3. **Tactile Calibration Lab (`v0.4.0` — Short-Pulse Capture + Capture/Analysis Split)**:
   - Split **`现场采集`** (focused large CAD view) vs **`数据分析`** (response matrix `R_ij`, off-diagonal PSF `R²_offdiag`, reciprocal pair count, and export) views with 3 independent progress counters (`captured`, `valid hits`, `solve status`) and automatic stale-solve invalidation + `matrix_sha256` verification on export.
   - **Zero-Steady-Pressure Backend Short-Pulse Capture** (`POST /api/calibration/live/pulse_config`, `/commit_pulse`, `/undo`): detects complete `light tap → peak → release` pulses on backend monotonic timestamps, saves compact raw waveforms (`waveform_trace`) per hole, and works with zero 350 ms hand-steadiness requirement (plus Spacebar capture, **Free Diagnostic Full-Sweep Mode**, and **single-ID delete**).
   - Safe **Soft-MIT Finger Isolation Poses** (`POST /api/calibration/hand_pose`: `curl_adjacent` / `open` / `relax`, 1.0 s cosine interpolation, thumb unactuated during 4-finger calibration, thermal interlock at `75°C / 78°C`).
   - Hungarian Linear Sum Assignment bijection solver with 3 verification gates (`Bijection`, `SNR & Separation`, `Spatial Monotonicity / Distant-Only Anomaly Guard`): reports both `psf_fit_r2_offdiag` and full `psf_fit_r2`, `reciprocal_pair_count`, `direct_hit_count`, and preserves local silicone overlap (`d <= 9.5 mm`) as `local_coupling_pairs` & `gain_summary`.
   - Diagnostic current-referenced threshold candidate tool (`role: diagnostic_candidate`, explicitly noting `M2/M6` non-tip load confounders), paired 4-metric binary tactile parity audit, and offline SysID joint audit.
   - Zero-preload slip-on 3D-printable calibration drill-jigs (`revo3_jig_thumb_31pt.stl`, empirically corrected v2 `revo3_jig_four_finger_21pt.stl`), slim Ø1.6 mm / standard Ø1.8 mm point probes, and Ø6.0 mm spread probe (`probes/`).

## 3. 3D-Printable Tactile Calibration Jigs & Probes

Generated directly in `probes/` from the registered Revo3 U21T CAD meshes and empirically validated on real hardware (`2026-12-11`, thumb min pitch = `2.57 mm`, four-finger min pitch = `3.30 mm`):

- `probes/revo3_jig_four_finger_21pt.stl` — Universal 21-hole zero-preload drill-jig v2 for index/middle/ring/little (empirically corrected `z_skirt = 7.2 mm`, `#15/#17 +3.0 mm`, `#16 -1.7 mm`, `#4/#6 -0.8 mm`, `#14/#20 +0.6 mm`; `0.35 mm` datum lands + `0.90 mm` floating sensor vault).
- `probes/revo3_jig_thumb_31pt.stl` — Dedicated 31-hole zero-preload thumb drill-jig (upstream `Ry(-90°)` CAD alignment fixed).
- `probes/revo3_probe_point_1p6mm.stl` — Recommended Ø1.6 mm slim hemispherical tip (`+0.50/+0.60 mm` clearance in un-oversized bores, zero reaming after FDM print); `revo3_probe_point_1p8mm.stl` and `revo3_probe_spread_6p0mm.stl` also included.
- Print settings: insulating **PLA or PETG** (never carbon-fiber/conductive), `0.12 mm` layer height, `3–4` walls, **`Arachne`** wall generator; jigs mouth-down (`Z=0`), probes vertical tip-up (100% infill in top 25 mm tip); lightly smooth tip dome with 800–1000 grit sandpaper before use.
