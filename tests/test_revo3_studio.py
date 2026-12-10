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
    p18 = Path(specs["files"]["point_1p8mm"]["path"])
    p60 = Path(specs["files"]["spread_6p0mm"]["path"])
    assert p18.exists() and p60.exists()

    import trimesh

    for p in (p18, p60):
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


def test_hardware_sdk_adapter_protocol_and_baseline(monkeypatch, tmp_path: Path):
    """Verify bc-stark-sdk protocol alignment (Baudrate enum, 4-tuple detect, v3_* methods, RPM->rad/s, close)."""
    closed_handles = []

    class FakeBaudrate:
        Baud5Mbps = "ENUM_5M"

        @classmethod
        def from_int(cls, v: int):
            assert v == 5000000
            return cls.Baud5Mbps

    class FakeMotorStatus:
        positions = [10.0] * 21
        velocities = [60.0] * 21  # 60 RPM == 2*pi rad/s
        currents = [250.0] * 21

    class FakeTouchData:
        summary = [0.0] * 16
        modules = [
            [0.0] * 36,
            [100.0 + i for i in range(31)],  # thumb_tip (id=1)
            [0.0] * 57,
            [100.0 + i for i in range(21)],  # index_tip (id=3)
            [0.0] * 52,
            [100.0 + i for i in range(21)],  # middle_tip (id=5)
            [0.0] * 52,
            [100.0 + i for i in range(21)],  # ring_tip (id=7)
            [0.0] * 52,
            [100.0 + i for i in range(21)],  # little_tip (id=9)
            [0.0] * 52,
        ]

    class FakeClient:
        async def v3_get_all_touch_modules_enabled(self, slave_id: int) -> int:
            return 0x07FF

        async def v3_get_motor_status_data(self, slave_id: int):
            assert slave_id == 126
            return FakeMotorStatus()

        async def v3_get_all_motor_temperatures(self, slave_id: int):
            return [36.5] * 21

        async def v3_get_all_touch_data(self, slave_id: int):
            return FakeTouchData()

    fake_main_mod = types.SimpleNamespace(
        Baudrate=FakeBaudrate,
        init_logging=lambda: None,
        auto_detect_modbus_revo3=lambda: asyncio.sleep(0, result=("RS485", "/dev/ttyUSB9", 5000000, 126)),
        modbus_open=lambda port, baud: asyncio.sleep(0, result=FakeClient()) if (port == "/dev/ttyUSB9" and baud == "ENUM_5M") else None,
        modbus_close=lambda client: closed_handles.append(client),
    )
    fake_pkg = types.ModuleType("bc_stark_sdk")
    fake_pkg.main_mod = fake_main_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "bc_stark_sdk", fake_pkg)

    mgr = LiveRevo3Manager(Revo3HandModel(), tmp_path / "recs")

    async def _run():
        res = await mgr.switch_mode("hardware", backend="stark")
        assert res["connected"] is True and res["port"] == "/dev/ttyUSB9" and res["slave_id"] == 126

        frame = await mgr.sample_frame()
        assert frame["mode"] == "hardware"
        assert frame["q_deg"][0] == pytest.approx(10.0, abs=0.05)
        assert frame["dq_rad_s"][0] == pytest.approx(2.0 * math.pi, abs=0.01)
        assert frame["current_ma"][0] == pytest.approx(250.0, abs=0.1)
        assert frame["temp_c"][0] == pytest.approx(36.5, abs=0.1)

        # Baseline subtraction: unloaded ADC ~100..130 triggers without baseline, clears after baseline capture
        assert sum(frame["touch_bits_115"]) > 0
        await mgr.capture_baseline(num_frames=5)
        frame2 = await mgr.sample_frame()
        assert sum(frame2["touch_bits_115"]) == 0

        # Switching back to mock closes hardware client handle cleanly
        sw = await mgr.switch_mode("mock")
        assert sw["mode"] == "mock"
        assert len(closed_handles) == 1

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

    sl = export_fault_slice(tr, t_start=1.0, t_end=4.0, out_root=tmp_path, tags=["thumb_0touch"], note="test slice")
    sdir = Path(sl["slice_dir"])
    for fname in ("slice_manifest.json", "slice_summary.md", "slice_data.npz", "anomaly_report.json", "keyframes_mosaic.png"):
        assert (sdir / fname).exists()

    if SAMPLE_SYSID_LOG.exists():
        sys_tr = load_trial_jsonl(SAMPLE_SYSID_LOG)
        assert sys_tr.num_frames == 7510
        assert sys_tr.current_ma is not None
        assert sys_tr.sim_paired_source is not None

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

    # Real bijection solve writes to real calib_results and exports cleanly
    model = Revo3HandModel()
    R_sdk, b_std, _ = simulate_finger_press_matrix("index", model, true_psf_sigma_mm=1.7, seed=9)
    r_real = client.post(
        "/api/calibration/bijection/solve",
        json={"finger": "index", "response_matrix": R_sdk.tolist(), "baseline_std": b_std.tolist()},
    )
    assert r_real.status_code == 200 and r_real.json()["result"]["passed"] is True
    assert client.get("/api/calibration/sensor_map.yaml").status_code == 200

    # Multi-client WS single-producer broadcast + recording round-trip
    assert client.post("/api/live/record/start", json={"task": "smoke", "object_name": "hex_prism"}).status_code == 200
    with client.websocket_connect("/ws/live") as ws1, client.websocket_connect("/ws/live") as ws2:
        m1 = ws1.receive_json()
        m2 = ws2.receive_json()
        assert len(m1["q_deg"]) == 21 and len(m1["touch_bits_115"]) == 115
        assert abs(m1["seq"] - m2["seq"]) <= 1
    assert client.post("/api/live/event", json={"label": "speed_drop"}).status_code == 200
    stop_res = client.post("/api/live/record/stop").json()
    assert stop_res["frames"] >= 1
    # Verify Studio self-recorded log is also parseable by replay bridge (including touch_bits_115!)
    spec = parse_trial_replay_spec(Path(stop_res["path"]))
    assert spec["object_name"] == "hex_prism" and spec["touch_bits"].shape[1] == 115

    # Baseline capture & live calibration point capture APIs
    assert client.post("/api/live/baseline/capture?frames=5").status_code == 200
    cap = client.post("/api/calibration/live/capture_point", json={"finger": "index", "official_sensor_id": 1})
    assert cap.status_code == 200 and cap.json()["captured_count"] == 1
    assert client.post("/api/live/baseline/clear").status_code == 200

    # Current-referenced thresholds from real Dec 4 log when present
    r_trials = client.get("/api/trials").json()["trials"]
    if DEC04_HEX_LOG.exists():
        dec_trial = next((t for t in r_trials if "1796390285112100904" in t["path"]), None)
        assert dec_trial is not None and dec_trial["has_current"] is True and dec_trial["object"] == "hex_prism"
        r_th = client.post("/api/calibration/thresholds/from_trial", json={"trial_id": dec_trial["trial_id"]})
        assert r_th.status_code == 200 and r_th.json()["active_taxels_observed"] > 0

    r_rev = client.get("/api/revolab/status")
    assert r_rev.status_code == 200 and "diagnosis_zh" in r_rev.json()
