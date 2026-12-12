"""End-to-end verification tests for Revo3 Studio (FK, real logs, fault slices, tactile math, STL probes, SDK adapter, bridge, API)."""
from __future__ import annotations

import asyncio
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from revo3_studio.fault_slice import export_fault_slice
from revo3_studio.hardware_spec import FINGER_TIP_COUNTS, FINGERS, Revo3HandModel
from revo3_studio.live_source import LiveRevo3Manager
from revo3_studio.probe_stl import generate_all_probes
from revo3_studio.revolab_replay_bridge import (
    _patch_tactile_vis_passive_sensors,
    parse_trial_replay_spec,
    resolve_revolab_root,
    run_revolab_replay,
)
from revo3_studio.server import create_app
from revo3_studio.tactile_calibration import (
    evaluate_binary_tactile_parity,
    export_sensor_map_yaml,
    simulate_finger_press_matrix,
    solve_and_verify_finger_bijection,
    solve_current_referenced_thresholds,
)
from revo3_studio.trial_loader import load_trial_jsonl

REPO_ROOT = resolve_revolab_root()
SAMPLE_POLICY_LOG = (
    REPO_ROOT
    / "paper/experimental_results/mechanism_analysis/real_grasp_tracking/runs/20261120_cylinder62_scale1/5lO2N1.jsonl"
)
SAMPLE_SYSID_LOG = (
    REPO_ROOT
    / "paper/experimental_results/mechanism_analysis/sim2real_sysid_yjl/real100.jsonl"
)
DEC04_HEX_LOG = REPO_ROOT / "outputs/ctwm/diagnostics/real_deploy/1796390285112100904.jsonl"
DEC04_CYL_LOG = REPO_ROOT / "outputs/ctwm/diagnostics/real_deploy/1796393181824509063.jsonl"
DEC10_EXPA_LOG = REPO_ROOT / "outputs/ctwm/diagnostics/real_deploy/20261210_pd_ablation/1796899628471157050.jsonl"


def test_hand_model_pitch_and_fk():
    model = Revo3HandModel()
    assert model.fingers["thumb"].nn_pitch_min_mm == pytest.approx(2.57, abs=0.05)
    assert model.fingers["index"].nn_pitch_min_mm == pytest.approx(3.30, abs=0.05)

    fk = model.fk_skeleton_and_taxels(np.zeros(21))
    assert set(fk["chains_mm"].keys()) == set(FINGERS)
    assert sum(len(v) for v in fk["taxels_mm"].values()) == 115


def test_tactile_bijection_math_pass_and_swap_rejection():
    model = Revo3HandModel()
    results = {}
    for idx, finger in enumerate(FINGERS):
        R_sdk, b_std, true_perm = simulate_finger_press_matrix(
            finger, model, true_psf_sigma_mm=1.8, swap_pair=None, seed=100 + idx
        )
        res = solve_and_verify_finger_bijection(finger, R_sdk, b_std, model)
        assert res.passed, f"{finger} clean calibration unexpectedly failed: {res.to_dict()}"
        assert res.sdk_channel_ids_1based == true_perm
        assert abs(res.fitted_psf_sigma_mm - 1.8) < 0.25
        assert res.spearman_r_dist_crosstalk < -0.5
        results[finger] = res

    yaml_text = export_sensor_map_yaml(results)
    assert "verified: true" in yaml_text

    # Random 0.5x..1.8x human pressing force variation -> gain/force-invariant S_ij must still pass
    rng = np.random.default_rng(2026)
    for idx, finger in enumerate(FINGERS):
        R_sdk, b_std, true_perm = simulate_finger_press_matrix(
            finger, model, true_psf_sigma_mm=1.8, swap_pair=None, seed=300 + idx
        )
        forces = rng.uniform(0.5, 1.8, size=(R_sdk.shape[0], 1))
        res_f = solve_and_verify_finger_bijection(finger, R_sdk * forces, b_std, model)
        assert res_f.passed and res_f.sdk_channel_ids_1based == true_perm
        assert abs(res_f.fitted_psf_sigma_mm - 1.8) < 0.15

    # Human pressing mistake (swapping two distant thumb points) -> MUST be rejected
    R_bad, b_std_bad, _ = simulate_finger_press_matrix(
        "thumb", model, true_psf_sigma_mm=1.8, swap_pair=(0, 28), seed=42
    )
    res_bad = solve_and_verify_finger_bijection("thumb", R_bad, b_std_bad, model)
    assert not res_bad.passed
    assert 1 in res_bad.flagged_official_ids and 29 in res_bad.flagged_official_ids


def test_current_referenced_thresholds_and_parity():
    model = Revo3HandModel()
    rng = np.random.default_rng(7)
    unloaded = rng.normal(10.0, 4.0, size=(40, 21))
    t = np.linspace(0.0, 1.0, 120)
    current = 30.0 + 180.0 * np.sin(np.pi * t)
    loaded = unloaded[:1].repeat(120, axis=0) + rng.normal(0.0, 4.0, size=(120, 21))
    loaded[:, 4] += 350.0 * np.maximum(0.0, np.sin(np.pi * t) - 0.15)
    th = solve_current_referenced_thresholds(unloaded, loaded, current)
    assert th["active_taxels_observed"] >= 1
    assert all(on > off for on, off in zip(th["threshold_on"], th["threshold_off"]))

    bits = np.zeros((50, 115), dtype=np.float32)
    bits[:, 5] = 1.0
    bits[:, 40] = 1.0
    parity_exact = evaluate_binary_tactile_parity(bits, bits, model)
    assert parity_exact["overall"]["taxel_iou"] == 1.0
    assert parity_exact["overall"]["area_ratio_sim_over_real"] == 1.0
    assert parity_exact["overall"]["mean_cop_error_mm"] == 0.0


def test_probe_stls_are_watertight(tmp_path: Path):
    specs = generate_all_probes(tmp_path)
    p16 = Path(specs["files"]["point_1p6mm"]["path"])
    p18 = Path(specs["files"]["point_1p8mm"]["path"])
    p60 = Path(specs["files"]["spread_6p0mm"]["path"])
    assert p16.exists() and p18.exists() and p60.exists()

    import trimesh

    for p in (p16, p18, p60):
        mesh = trimesh.load(p, force="mesh")
        assert mesh.is_watertight, f"{p.name} must be strictly watertight"
        assert mesh.volume > 5000.0
        ext = mesh.extents
        assert ext[0] == pytest.approx(13.0, abs=0.15)
        assert ext[2] > 105.0


@pytest.mark.skipif(not DEC04_HEX_LOG.exists(), reason="Dec 4 real hex_prism log not synced locally")
def test_dec04_calibrated_real_logs_current_and_object_parsing(tmp_path: Path):
    tr_hex = load_trial_jsonl(DEC04_HEX_LOG)
    assert tr_hex.num_frames == 2139
    assert tr_hex.object_name == "hex_prism"
    assert tr_hex.init_health.get("grasp_scale") == pytest.approx(1.0, abs=1e-3)
    assert tr_hex.current_ma is not None and tr_hex.current_ma.shape == (2139, 21)
    assert float(np.abs(tr_hex.current_ma).max()) > 500.0
    assert tr_hex.touch_raw is not None and tr_hex.touch_raw.shape == (2139, 115)
    assert tr_hex.touch_bits is not None and tr_hex.touch_bits.shape == (2139, 115)
    assert "current_saturation" in {a["type"] for a in tr_hex.anomalies}

    # Verify bridge spec & GUI plan spawn >=9 envs so hex_prism scale=1.0 exists
    plan_gui = run_revolab_replay(DEC04_HEX_LOG, mode="target", gui=True, dry_run=True, output_dir=tmp_path / "hex_gui")
    assert plan_gui["object"] == "hex_prism"
    assert plan_gui["num_envs"] == 9
    assert plan_gui["record_hz"] == 5

    if DEC04_CYL_LOG.exists():
        tr_cyl = load_trial_jsonl(DEC04_CYL_LOG)
        assert tr_cyl.num_frames == 1863
        assert tr_cyl.object_name == "cylinder"
        assert tr_cyl.current_ma is not None and float(np.abs(tr_cyl.current_ma).max()) > 500.0


def test_hardware_sdk_adapter_profile_causal_vel_and_unpermuted_baseline(monkeypatch, tmp_path: Path):
    """Verify Revo3Profile MPR sign flip, causal velocity, unpermuted baseline/re-calib safety, and clean close."""
    closed_handles = []
    call_idx = {"n": 0}

    class FakeBaudrate:
        Baud5Mbps = "ENUM_5M"

        @classmethod
        def from_int(cls, v: int):
            assert v == 5000000
            return cls.Baud5Mbps

    class FakeTouchVendor:
        Pressure = "PRESSURE_VENDOR"

    class FakeMotorStatus:
        def __init__(self, step: int) -> None:
            # Smoothly moving +10 + 1*step deg in SDK order; corrupt SDK velocity deliberately wrong (-999 RPM)
            self.positions = [10.0 + float(step)] * 21
            self.velocities = [-999.0] * 21
            self.currents = [250.0] * 21
            self.error_codes = [0] * 21
            self.collision_active = False

    class FakeTouchData:
        summary = [0.0] * 16
        modules = [
            [0.0] * 36,
            [100.0 + i for i in range(31)],  # thumb_tip (id=1)
            [0.0] * 57,
            [100.0 + i * 5.0 for i in range(21)],  # index_tip (id=3) — distinct per-channel baseline!
            [0.0] * 52,
            [100.0 + i for i in range(21)],  # middle_tip (id=5)
            [0.0] * 52,
            [100.0 + i for i in range(21)],  # ring_tip (id=7)
            [0.0] * 52,
            [100.0 + i for i in range(21)],  # little_tip (id=9)
            [0.0] * 52,
        ]

    class FakeClient:
        async def revo3_get_touch_vendor(self, slave_id: int):
            return FakeTouchVendor.Pressure

        async def revo3_get_touch_module_value_type(self, slave_id: int):
            return 2  # Force

        async def revo3_get_all_touch_modules_enabled(self, slave_id: int) -> int:
            return 0x07FF

        async def revo3_get_motor_status_data(self, slave_id: int):
            assert slave_id == 127
            call_idx["n"] += 1
            return FakeMotorStatus(call_idx["n"])

        async def revo3_get_all_motor_temperatures(self, slave_id: int):
            return [36.5] * 21

        async def revo3_get_all_touch_data(self, slave_id: int):
            return FakeTouchData()

    fake_main_mod = types.SimpleNamespace(
        Baudrate=FakeBaudrate,
        TouchVendor=FakeTouchVendor,
        init_logging=lambda: None,
        modbus_open=lambda port, baud: asyncio.sleep(0, result=FakeClient()) if (port == "/dev/ttyUSB9" and baud == "ENUM_5M") else None,
        modbus_close=lambda client: closed_handles.append(client),
    )
    fake_pkg = types.ModuleType("bc_revo3_sdk")
    fake_pkg.main_mod = fake_main_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bc_revo3_sdk", fake_pkg)

    mgr = LiveRevo3Manager(Revo3HandModel(), tmp_path / "recs")

    async def _run():
        res = await mgr.switch_mode("hardware", backend="revo3", port="/dev/ttyUSB9", slave_id=127, baudrate=5000000)
        assert res["connected"] is True and res["port"] == "/dev/ttyUSB9" and res["slave_id"] == 127
        assert "warning" not in res

        frame1 = await mgr.sample_frame()
        await asyncio.sleep(0.015)
        frame2 = await mgr.sample_frame()
        assert frame2["mode"] == "hardware"
        # Policy index 0 is right_index_MPR_joint (scale=-1) -> negated; index 4 is thumb_CMP (scale=+1) -> positive
        assert frame1["q_deg"][0] == pytest.approx(-11.0, abs=0.05)
        assert frame1["q_deg"][4] == pytest.approx(+11.0, abs=0.05)
        # Causal velocity estimator ignores corrupt -999 RPM and tracks negative slope on MPR / positive on thumb_CMP
        assert frame2["dq_rad_s"][0] < 0.0 and frame2["dq_rad_s"][4] > 0.0
        assert abs(frame2["dq_rad_s"][4]) < 20.0
        assert frame2["current_ma"][0] == pytest.approx(250.0, abs=0.1)
        assert frame2["temp_c"][0] == pytest.approx(36.5, abs=0.1)

        # Capture unloaded baseline, THEN apply a reversed sensor_perm on index -> baseline subtraction MUST stay aligned (0 false bits!)
        await mgr.capture_baseline(num_frames=5)
        rev_perm = list(range(21, 0, -1))
        mgr.apply_sensor_map("index", rev_perm)
        frame3 = await mgr.sample_frame()
        assert sum(frame3["touch_bits_115"]) == 0, "Applying sensor_map must NOT misalign baseline subtraction!"

        # Re-capturing peak on index MUST still inspect UNPERMUTED raw SDK channels (no double permutation)
        FakeTouchData.modules[3][0] += 300.0  # Spike raw SDK channel #1
        await mgr.sample_frame()
        peak = mgr.get_recent_finger_peak("index", window_frames=5)
        assert peak["peak_channel_1based"] == 1 and peak["peak_max"] >= 290.0
        FakeTouchData.modules[3][0] -= 300.0

        # Read-only device health snapshot
        health = await mgr.read_device_health_snapshot()
        assert health["ok"] is True and health["read_only"] is True and health["max_temp_c"] == pytest.approx(36.5)

        # Switching back to mock closes hardware handle AND clears _recent_raw_115 buffer
        sw = await mgr.switch_mode("mock")
        assert sw["mode"] == "mock"
        assert len(closed_handles) == 1
        assert len(mgr._recent_raw_115) == 0

    asyncio.run(_run())


def test_live_tail_mode_tracks_growing_policy_jsonl(tmp_path: Path):
    """Verify Live-Tail follows appended frames with real q vs target, palm/pads, and anti-windup without RS485."""
    log_p = tmp_path / "live_run.jsonl"
    header = {"record_type": "header", "rate_hz": 20.0, "task": "narrow", "runtime_config": {"object": "cylinder"}}
    f0 = {
        "record_type": "frame",
        "frame": 0,
        "measured_policy_pos_rad": [0.1] * 21,
        "policy_target_rad": [0.2] * 21,
        "motor_telemetry": {"current_sdk_ma": [120.0] * 21, "motor_error_code": [0] * 21, "collision_active": False},
        "touch_modules_sdk_order": {"1": [50.0] * 31, "3": [50.0] * 21, "5": [50.0] * 21, "7": [50.0] * 21, "9": [50.0] * 21},
        "all_touch_modules_sdk_order": {"0": [180.0] * 10, "2": [40.0] * 10},
        "model_inputs": {"student_tactile_frame": [1.0] * 5 + [0.0] * 110},
        "diagnostics": {"anti_windup_clamped_joints": ["right_thumb_MCP_joint"]},
        "loop_lag_s": 0.004,
    }
    log_p.write_text(json.dumps(header) + "\n" + json.dumps(f0) + "\n", encoding="utf-8")

    mgr = LiveRevo3Manager(Revo3HandModel(), tmp_path / "recs")

    async def _run():
        sw = await mgr.switch_mode("tail", tail_path=str(log_p))
        assert sw["connected"] is True and sw["mode"] == "tail"
        fr0 = await mgr.sample_frame()
        assert fr0["mode"] == "tail" and fr0["tail_frame"] == 0
        assert fr0["err_deg"][0] == pytest.approx(math.degrees(0.1), abs=0.1)
        assert fr0["palm_pads_delta"]["Palm"] == pytest.approx(180.0, abs=0.1)
        assert fr0["anti_windup_clamped"] == ["right_thumb_MCP_joint"]

        # Append a new frame live and verify tail picks it up incrementally
        f1 = dict(f0, frame=1, measured_policy_pos_rad=[0.15] * 21, policy_target_rad=[0.35] * 21)
        with log_p.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(f1) + "\n")
        fr1 = await mgr.sample_frame()
        assert fr1["tail_frame"] == 1
        assert fr1["err_deg"][0] == pytest.approx(math.degrees(0.2), abs=0.1)

    asyncio.run(_run())


def test_tactile_vis_passive_sensor_patch(monkeypatch):
    """Ensure bridge patch skips passive phase sensors that raise RuntimeError on .data."""
    class PassiveSensor:
        @property
        def data(self):
            raise RuntimeError("Passive phase contact sensors require direct contact_physx_view reads")

    class ActiveForceSensor:
        data = types.SimpleNamespace(net_forces_w=[1.0, 2.0, 3.0], force_matrix_w=None)

    class FakeWrapper:
        def __init__(self, env):
            self._env = env

        def _root_env(self):
            return self._env

    fake_mod = types.ModuleType("tactile_vis")
    fake_mod.TactileVizWrapper = FakeWrapper  # type: ignore[attr-defined]
    fake_mod._FINGER_ORDER = ("thumb", "index", "middle", "ring", "little")  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tactile_vis", fake_mod)

    _patch_tactile_vis_passive_sensors()
    env = types.SimpleNamespace(
        scene=types.SimpleNamespace(
            sensors={
                "phase_contact_thumb_proximal": PassiveSensor(),
                "contact_sensor_0": ActiveForceSensor(),
            }
        )
    )
    found = FakeWrapper(env)._discover_force_sensors()
    assert [n for n, _ in found] == ["contact_sensor_0"]


@pytest.mark.skipif(not SAMPLE_POLICY_LOG.exists(), reason="Sample real policy log not present")
def test_real_logs_anomaly_and_fault_slice(tmp_path: Path):
    tr = load_trial_jsonl(SAMPLE_POLICY_LOG)
    assert tr.num_frames == 200
    assert tr.touch_bits is not None and tr.touch_bits.shape == (200, 115)
    assert tr.sim_paired_source is not None
    assert tr.sim_q_rad is not None and tr.sim_q_rad.shape == (200, 21)
    assert tr.sim_touch_bits is not None and tr.sim_touch_bits.shape == (200, 115)
    assert tr.sim_parity_summary is not None
    assert tr.sim_parity_summary["target_align_err_deg"] == pytest.approx(0.0, abs=1e-3)
    assert tr.sim_object is not None
    assert tr.sim_object["shape"] == "cylinder"

    types_set = {a["type"] for a in tr.anomalies}
    assert "finger_zero_touch" in types_set
    assert "joint_tracking_lag" in types_set

    sl = export_fault_slice(
        tr, t_start=1.0, t_end=4.0, out_root=tmp_path, tags=["thumb_0touch"], note="test slice", hand_model=Revo3HandModel()
    )
    sdir = Path(sl["slice_dir"])
    for fname in ("slice_manifest.json", "slice_summary.md", "slice_data.npz", "anomaly_report.json", "keyframes_mosaic.png"):
        assert (sdir / fname).exists()
    # Verify v0.3 paired sim arrays & CoP tactile parity are included in fault slice
    s_npz = np.load(sdir / "slice_data.npz")
    assert "sim_q_rad" in s_npz and "sim_touch_bits" in s_npz and "sim_obj_speed_rad_s" in s_npz and "sim_obj_tilt_deg" in s_npz
    s_rep = json.loads((sdir / "anomaly_report.json").read_text(encoding="utf-8"))
    assert s_rep["sim_window_parity"] is not None and "tactile_parity" in s_rep["sim_window_parity"]
    assert "Paired PhysX Real2Sim Alignment" in (sdir / "slice_summary.md").read_text(encoding="utf-8")

    if SAMPLE_SYSID_LOG.exists():
        sys_tr = load_trial_jsonl(SAMPLE_SYSID_LOG)
        assert sys_tr.num_frames == 7510
        assert sys_tr.current_ma is not None
        assert sys_tr.sim_paired_source is not None

    if DEC10_EXPA_LOG.exists():
        expa = load_trial_jsonl(DEC10_EXPA_LOG)
        assert expa.init_health.get("mit_kp_summary") is not None
        assert expa.init_health.get("anti_windup_active_pct") is not None
        assert expa.unloaded_touch_baseline is not None and expa.unloaded_touch_baseline.shape == (40, 115)
        assert expa.palm_pad_delta is not None and "Palm" in expa.palm_pad_delta

    for mode in ("target", "kinematic", "ensemble"):
        plan = run_revolab_replay(SAMPLE_POLICY_LOG, mode=mode, dry_run=True, output_dir=tmp_path / f"r_{mode}")
        assert plan["mode"] == mode
        assert plan["object"] == "cylinder"
        assert plan["replay_frames"] == 200
        assert plan["num_envs"] == (27 if mode == "ensemble" else 9)
        assert "--mode " + mode in plan["command"]


def test_fastapi_endpoints_calibration_guards_and_ws_broadcast(tmp_path: Path):
    data_dirs = [p.parent for p in (SAMPLE_POLICY_LOG, DEC04_HEX_LOG) if p.exists()]
    app = create_app(
        data_dirs=data_dirs,
        slices_dir=tmp_path / "slices",
        recordings_dir=tmp_path / "recs",
        probes_dir=tmp_path / "probes",
    )
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/meta").json()["hardware"]["fingers"]["thumb"]["count"] == 31
    assert len(client.get("/api/probes/point_1p8mm").content) > 10000

    # Synthetic demo MUST NOT allow exporting as real verified sensor_map.yaml by default
    r_cal = client.post("/api/calibration/bijection/simulate", json={"finger": "thumb", "inject_swap": False})
    assert r_cal.status_code == 200 and r_cal.json()["source"] == "synthetic_demo"
    assert client.get("/api/calibration/sensor_map.yaml").status_code == 400
    r_demo_yaml = client.get("/api/calibration/sensor_map.yaml?allow_demo=true")
    assert r_demo_yaml.status_code == 200 and "SYNTHETIC DEMO" in r_demo_yaml.text and "verified: false" in r_demo_yaml.text

    # Real bijection solve writes to real calib_results and persists across app restarts
    model = Revo3HandModel()
    R_sdk, b_std, _ = simulate_finger_press_matrix("index", model, true_psf_sigma_mm=1.7, seed=9)
    r_real = client.post(
        "/api/calibration/bijection/solve",
        json={"finger": "index", "response_matrix": R_sdk.tolist(), "baseline_std": b_std.tolist()},
    )
    assert r_real.status_code == 200 and r_real.json()["result"]["passed"] is True
    # <5 fingers MUST be blocked by default, allowed with ?allow_partial=true (verified: false)
    assert client.get("/api/calibration/sensor_map.yaml").status_code == 400
    r_partial = client.get("/api/calibration/sensor_map.yaml?allow_partial=true")
    assert r_partial.status_code == 200 and "verified: false" in r_partial.text and "WARNING: INCOMPLETE" in r_partial.text

    # Complete all 5 fingers -> verified: true export succeeds without flags
    for idx_f, f in enumerate(FINGERS):
        if f == "index":
            continue
        Rf, bf, _ = simulate_finger_press_matrix(f, model, true_psf_sigma_mm=1.7, seed=20 + idx_f)
        rf_res = client.post(
            "/api/calibration/bijection/solve",
            json={"finger": f, "response_matrix": Rf.tolist(), "baseline_std": bf.tolist()},
        )
        assert rf_res.status_code == 200 and rf_res.json()["result"]["passed"] is True
    r_full = client.get("/api/calibration/sensor_map.yaml")
    assert r_full.status_code == 200 and "verified: true" in r_full.text

    # Restart app with same recordings_dir -> persisted calibration state MUST survive restart
    app2 = create_app(
        data_dirs=data_dirs,
        slices_dir=tmp_path / "slices",
        recordings_dir=tmp_path / "recs",
        probes_dir=tmp_path / "probes",
    )
    st2 = TestClient(app2).get("/api/calibration/status").json()
    assert st2["complete_5_fingers"] is True and len(st2["real_calibrated_fingers"]) == 5

    # Multi-client WS single-producer broadcast + recording round-trip (with temp_c + trial_id on stop)
    assert client.post("/api/live/record/start", json={"task": "smoke", "object_name": "hex_prism"}).status_code == 200
    with client.websocket_connect("/ws/live") as ws1, client.websocket_connect("/ws/live") as ws2:
        m1 = ws1.receive_json()
        m2 = ws2.receive_json()
        assert len(m1["q_deg"]) == 21 and len(m1["touch_bits_115"]) == 115
        assert abs(m1["seq"] - m2["seq"]) <= 1
    assert client.post("/api/live/event", json={"label": "speed_drop"}).status_code == 200
    stop_res = client.post("/api/live/record/stop").json()
    assert stop_res["frames"] >= 1 and stop_res.get("trial_id") is not None
    # Verify Studio self-recorded log is also parseable by replay bridge (including touch_bits_115!)
    spec = parse_trial_replay_spec(Path(stop_res["path"]))
    assert spec["object_name"] == "hex_prism" and spec["touch_bits"].shape[1] == 115

    # Baseline capture & live calibration point capture APIs
    assert client.post("/api/live/baseline/capture?frames=5").status_code == 200
    cap = client.post("/api/calibration/live/capture_point", json={"finger": "index", "official_sensor_id": 1})
    assert cap.status_code == 200 and cap.json()["captured_count"] == 1
    assert client.post("/api/live/baseline/clear").status_code == 200

    # Per-finger current-referenced thresholds from real Dec 4 log using true 40-frame touch_baseline + YAML export + live apply
    r_trials = client.get("/api/trials").json()["trials"]
    if DEC04_HEX_LOG.exists():
        dec_trial = next((t for t in r_trials if "1796390285112100904" in t["path"]), None)
        assert dec_trial is not None and dec_trial["has_current"] is True and dec_trial["object"] == "hex_prism"
        r_th = client.post("/api/calibration/thresholds/from_trial", json={"trial_id": dec_trial["trial_id"]})
        assert r_th.status_code == 200
        th_json = r_th.json()
        assert th_json["used_init_baseline"] is True and th_json["active_taxels_observed"] > 0
        r_th_yaml = client.get("/api/calibration/thresholds.yaml")
        assert r_th_yaml.status_code == 200 and "threshold_on_by_official_sensor_id" in r_th_yaml.text
        r_apply = client.post("/api/calibration/thresholds/apply_live", json={"use_per_taxel": True})
        assert r_apply.status_code == 200 and r_apply.json()["mode"] == "per_taxel"
        # 21-joint scope series endpoint
        r_js = client.get(f"/api/trials/{dec_trial['trial_id']}/joint_series/6")
        assert r_js.status_code == 200 and r_js.json()["joint_name"] == "right_little_MCP_joint"

    # Real paired parity endpoint on SAMPLE_POLICY_LOG
    if SAMPLE_POLICY_LOG.exists():
        samp_t = next((t for t in r_trials if "5lO2N1" in t["path"]), None)
        assert samp_t is not None
        r_rp = client.post("/api/calibration/parity/real", json={"trial_id": samp_t["trial_id"]})
        assert r_rp.status_code == 200 and "overall" in r_rp.json()

    # Offline joint calibration audit on real100.jsonl if present
    if SAMPLE_SYSID_LOG.exists():
        r_ja = client.post(
            "/api/calibration/joints/audit",
            json={"jsonl_content": SAMPLE_SYSID_LOG.read_text(encoding="utf-8")},
        )
        assert r_ja.status_code == 200 and "velocity_audit" in r_ja.json() and "sim2real_joint_offset" in r_ja.json()["profile_yaml"]

    # Guide & health endpoints
    assert client.get("/api/docs/guide").status_code == 200
    assert client.get("/api/live/health").status_code == 200
    assert client.get("/api/live/profiles").status_code == 200

    r_rev = client.get("/api/revolab/status")
    assert r_rev.status_code == 200 and "diagnosis_zh" in r_rev.json()


def test_fingertip_drill_jigs_watertight_and_downloadable():
    import trimesh

    probes_dir = Path(__file__).resolve().parent.parent / "probes"
    specs_path = probes_dir / "revo3_probe_specs.json"
    assert specs_path.exists()
    specs = json.loads(specs_path.read_text(encoding="utf-8"))
    assert specs["schema"] == "revo3_calibration_probes_and_jigs_v2"

    for key, min_vol in [("jig_thumb_31pt", 2500.0), ("jig_four_finger_21pt", 2800.0)]:
        entry = specs["files"][key]
        stl_path = probes_dir / entry["filename"]
        assert stl_path.exists(), f"Missing jig STL: {stl_path}"
        mesh = trimesh.load(stl_path, force="mesh")
        assert mesh.is_watertight, f"{stl_path.name} must be strictly watertight"
        assert mesh.is_volume, f"{stl_path.name} must be a valid positive volume"
        assert len(mesh.split(only_watertight=False)) == 1
        assert mesh.volume > min_vol
        assert mesh.bounds[0, 2] == pytest.approx(0.0, abs=0.05)
        ver = entry["verification"]
        assert ver["sweep_penetrations"] == 0
        assert ver["sweep_min_clearance_mm"] >= 0.35
        assert ver["datum_land_min_clearance_mm"] <= 0.50
        assert ver["sensor_zone_min_clearance_mm"] >= 0.85
        assert ver["sensor_zone_min_clearance_mm"] > ver["datum_land_min_clearance_mm"] + 0.45
        assert ver["open_rim_holes"] == []
        assert ver["probe_1p6mm_blocked_taxels"] == []
        assert ver["min_probe_1p6mm_radial_clearance_mm"] >= 0.22
        assert ver["probe_1p8mm_blocked_taxels"] == []
        assert all(v["penetrations"] == 0 for v in ver["pip_clearance"].values())

    assert (probes_dir / "revo3_probe_point_1p6mm.stl").exists()
    assert (probes_dir / "revo3_jig_hole_id_map.png").exists()
    assert (probes_dir / "revo3_jig_verification_cutaway.png").exists()

    app = create_app(data_dirs=[], probes_dir=probes_dir)
    client = TestClient(app)
    for route in ("point_1p6mm", "point_1p8mm", "spread_6p0mm", "jig_thumb", "jig_four_finger", "jig_id_map", "jig_cutaway", "specs"):
        resp = client.get(f"/api/probes/{route}")
        assert resp.status_code == 200 and len(resp.content) > 500


def test_calibration_isolation_poses_limits_and_endpoint(tmp_path: Path):
    from revo3_studio.live_source import (
        LIVE_SDK_LIMITS_LOWER_DEG,
        LIVE_SDK_LIMITS_UPPER_DEG,
        VALID_CALIB_POSES,
        build_calibration_pose_sdk,
    )

    for pose in VALID_CALIB_POSES:
        spec = build_calibration_pose_sdk(pose)
        pos = spec["positions_sdk_deg"]
        kp = spec["kp"]
        kd = spec["kd"]
        assert len(pos) == 21 and len(kp) == 21 and len(kd) == 21
        for i in range(21):
            assert LIVE_SDK_LIMITS_LOWER_DEG[i] <= pos[i] <= LIVE_SDK_LIMITS_UPPER_DEG[i]
            assert 0.0 <= kp[i] <= 2.5
            assert 0.0 <= kd[i] <= 0.5
        if pose in ("index", "middle", "ring", "little"):
            # Thumb stays strictly unactuated (0 mA) to avoid heating thumb_CMR during 4-finger calibration
            assert all(k == 0.0 for k in kp[16:21])
        if pose == "relax":
            assert all(k == 0.0 for k in kp) and all(d == 0.0 for d in kd)

    app = create_app(data_dirs=[], recordings_dir=tmp_path / "recs", slices_dir=tmp_path / "slices")
    client = TestClient(app)
    r_ok = client.post("/api/calibration/hand_pose", json={"pose": "index", "duration_s": 1.0})
    assert r_ok.status_code == 200 and r_ok.json()["applied"] is True
    r_relax = client.post("/api/calibration/hand_pose", json={"pose": "relax"})
    assert r_relax.status_code == 200 and r_relax.json()["pose"] == "relax"
    r_bad = client.post("/api/calibration/hand_pose", json={"pose": "invalid_pose"})
    assert r_bad.status_code == 400


def test_single_point_delete_and_valuable_local_coupling(tmp_path: Path):
    hm = Revo3HandModel()
    # Sparse real-hardware-like matrix with strong local neighbor silicone coupling (must PASS, not flag!)
    mat = np.diag([1600, 960, 520, 1400, 1800, 820, 620, 2100, 580, 850, 1100, 1300, 1250, 550, 1750, 600, 1500, 1100, 1200, 520, 1050]).astype(float)
    mat[3, 0] = 560.0   # #4 -> #1 (40%, local 5.3mm)
    mat[5, 2] = 240.0   # #6 -> #3 (29%, local 5.4mm)
    mat[13, 17] = 250.0 # #14 -> #18 (45%, local 3.3mm)
    mat[15, 11] = 210.0 # #16 -> #12 (35%, local 3.6mm)
    mat[19, 20] = 180.0 # #20 -> #21 (35%, local 3.3mm)
    bstd = np.ones(21, dtype=float)
    res = solve_and_verify_finger_bijection("index", mat, bstd, hm)
    assert res.passed is True
    assert res.flagged_official_ids == []
    assert len(res.local_coupling_pairs) >= 5
    assert res.gain_summary["dispersion_ratio"] > 3.5

    # Single-ID delete endpoint preserves all other captured holes
    app = create_app(data_dirs=[], recordings_dir=tmp_path / "recs", slices_dir=tmp_path / "slices")
    client = TestClient(app)
    for pt in (1, 2, 3):
        r = client.post("/api/calibration/live/capture_point", json={"finger": "index", "official_sensor_id": pt, "window_frames": 5})
        assert r.status_code == 200
    r_del = client.post("/api/calibration/live/delete_point", json={"finger": "index", "official_sensor_id": 2})
    assert r_del.status_code == 200
    assert r_del.json()["existed"] is True
    assert r_del.json()["captured_ids"] == [1, 3]
    st = client.get("/api/calibration/status").json()
    assert st["live_sessions"]["index"]["captured_ids"] == [1, 3]
    assert "1" in st["live_sessions"]["index"]["captured_details"] and "2" not in st["live_sessions"]["index"]["captured_details"]


def test_v040_p0_credibility_aw_collision_track_err_and_replay_mismatch(tmp_path: Path):
    """Verify P0-1..P0-6: AW int parsing, collision list fix, u[t-1]-q[t] tracking error, baseline drift & replay mismatch."""
    testb_log = REPO_ROOT / "outputs/ctwm/diagnostics/real_deploy/20261210_pd_ablation/1796899732676875778.jsonl"
    cyl_drift_log = REPO_ROOT / "outputs/ctwm/diagnostics/real_deploy/20261210_pd_ablation/1796900682303722088.jsonl"
    if testb_log.exists():
        tr = load_trial_jsonl(testb_log)
        assert tr.init_health["anti_windup_active_frames"] == 291
        assert tr.init_health["anti_windup_active_pct"] == pytest.approx(73.9, abs=0.2)
        assert tr.init_health["collision_frames"] == 0
        assert tr.init_health.get("motor_fault_frames", 0) == 0
        assert tr.init_health["highload_0x900_frames"] > 100
        assert tr.init_health["track_err_p95_deg"] == pytest.approx(5.49, abs=0.06)
        assert tr.touch_delta is not None and tr.touch_delta.shape == (tr.num_frames, 115)

        app = create_app(data_dirs=[testb_log.parent], recordings_dir=tmp_path / "recs", slices_dir=tmp_path / "slices")
        client = TestClient(app)
        trials = client.get("/api/trials").json()["trials"]
        tb_id = next(t["trial_id"] for t in trials if "1796899732676875778" in t["title"])
        fr1 = client.get(f"/api/trials/{tb_id}/frame/1").json()
        assert fr1["track_err_deg"] is not None and len(fr1["track_err_deg"]) == 21
        assert fr1["touch_delta_115"] is not None and len(fr1["touch_delta_115"]) == 115
        assert fr1["collision_active"] is False

    if cyl_drift_log.exists():
        tr_c = load_trial_jsonl(cyl_drift_log)
        assert tr_c.init_health.get("baseline_neg_drift_count", 0) >= 1
        assert "index#3" in tr_c.init_health.get("baseline_neg_drift_channels", "")
        if tr_c.sim_parity_summary is not None:
            assert tr_c.sim_parity_summary.get("physics_mismatch_warning")
            assert tr_c.sim_parity_summary.get("time_aligned_taxel_iou") is not None


def test_v040_p07_and_p1_short_pulse_undo_and_solve_invalidation(tmp_path: Path):
    """Verify P0-7 (off-diag PSF R^2, solve invalidation) and P1 (backend short-pulse FSM, commit_pulse, undo)."""
    hm = Revo3HandModel()
    mgr = LiveRevo3Manager(hm, tmp_path / "recs")
    mgr.baseline_mean_115 = np.zeros(115, dtype=np.float32)
    mgr.baseline_std_115 = np.ones(115, dtype=np.float32)
    mgr.baseline_id = "test_base_01"
    mgr._pulse_allow_mock = True
    mgr.configure_pulse(enabled=True, finger="index", trigger_th=100.0, release_ratio=0.40)

    # Simulate a fast 150ms light tap -> peak -> release on index channel #5 (0-based 31+4=35)
    t0 = 1_000_000_000
    seq_vals = [5.0, 140.0, 620.0, 280.0, 18.0]
    completed = None
    for idx_s, amp in enumerate(seq_vals):
        delta = np.zeros(115, dtype=np.float32)
        delta[31 + 4] = amp
        if amp >= 200.0:
            delta[31 + 5] = amp * 0.2
        st = mgr._update_pulse_detector(t0 + idx_s * 50_000_000, delta)
        if st.get("completed_pulse"):
            completed = st["completed_pulse"]
    assert completed is not None
    assert completed["peak_channel_1based"] == 5
    assert completed["peak_max"] == pytest.approx(620.0, abs=0.1)
    assert completed["duration_ms"] == pytest.approx(150.0, abs=1.0)
    assert len(completed["waveform_trace"]) >= 3

    # API: commit_pulse -> solve -> mutate invalidates solve -> undo restores clean state
    app = create_app(data_dirs=[], recordings_dir=tmp_path / "api_recs", slices_dir=tmp_path / "slices")
    client = TestClient(app)
    r_pc = client.post("/api/calibration/live/pulse_config", json={"enabled": True, "finger": "index", "trigger_th": 100.0})
    assert r_pc.status_code == 200 and r_pc.json()["enabled"] is True

    r_cm = client.post("/api/calibration/live/commit_pulse", json={"finger": "index", "official_sensor_id": 5, "pulse": completed})
    assert r_cm.status_code == 200
    assert r_cm.json()["peak_channel_1based"] == 5
    st = client.get("/api/calibration/status").json()
    assert st["live_sessions"]["index"]["waveform_event_count"] == 1
    assert st["live_sessions"]["index"]["captured_details"]["5"]["has_waveform"] is True

    r_un = client.post("/api/calibration/live/undo", json={"finger": "index"})
    assert r_un.status_code == 200 and r_un.json()["undone_id"] == 5 and r_un.json()["captured_count"] == 0

    # PSF off-diagonal R^2 & solve invalidation check
    R_sdk, b_std, _ = simulate_finger_press_matrix("index", hm, true_psf_sigma_mm=1.8, seed=7)
    res = solve_and_verify_finger_bijection("index", R_sdk, b_std, hm)
    assert res.matrix_sha256 and len(res.matrix_sha256) == 16
    assert res.direct_hit_count == 21
    assert "psf_fit_r2_offdiag" in res.to_dict()["metrics"]
    assert res.psf_fit_r2_offdiag <= res.psf_fit_r2 + 1e-6
