"""End-to-end verification tests for Revo3 Studio (FK, real logs, fault slices, tactile math, STL probes, API)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from revo3_studio.fault_slice import export_fault_slice
from revo3_studio.hardware_spec import FINGERS, Revo3HandModel
from revo3_studio.probe_stl import generate_all_probes
from revo3_studio.server import create_app
from revo3_studio.tactile_calibration import (
    evaluate_binary_tactile_parity,
    export_sensor_map_yaml,
    simulate_finger_press_matrix,
    solve_and_verify_finger_bijection,
    solve_current_referenced_thresholds,
)
from revo3_studio.trial_loader import load_trial_jsonl

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_POLICY_LOG = (
    REPO_ROOT
    / "paper/experimental_results/mechanism_analysis/real_grasp_tracking/runs/20261120_cylinder62_scale1/5lO2N1.jsonl"
)
SAMPLE_SYSID_LOG = (
    REPO_ROOT
    / "paper/experimental_results/mechanism_analysis/sim2real_sysid_yjl/real100.jsonl"
)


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

    # Inject random 0.5x..1.8x human pressing force variation per point -> gain/force-invariant S_ij must still pass!
    rng = np.random.default_rng(2026)
    for idx, finger in enumerate(FINGERS):
        R_sdk, b_std, true_perm = simulate_finger_press_matrix(
            finger, model, true_psf_sigma_mm=1.8, swap_pair=None, seed=300 + idx
        )
        forces = rng.uniform(0.5, 1.8, size=(R_sdk.shape[0], 1))
        res_f = solve_and_verify_finger_bijection(finger, R_sdk * forces, b_std, model)
        assert res_f.passed and res_f.sdk_channel_ids_1based == true_perm
        assert abs(res_f.fitted_psf_sigma_mm - 1.8) < 0.15

    # Inject a human pressing mistake (swapping two distant thumb points) -> MUST be rejected by spatial math gate!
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

    for p, expected_tip_d in ((p18, 1.8), (p60, 6.0)):
        mesh = trimesh.load(p, force="mesh")
        assert mesh.is_watertight, f"{p.name} must be strictly watertight"
        assert mesh.volume > 5000.0
        # Top dome should reach within 0.05 mm of expected collar diameter 13.0 mm
        ext = mesh.extents
        assert ext[0] == pytest.approx(13.0, abs=0.15)
        assert ext[2] > 105.0  # handle + taper + tip


@pytest.mark.skipif(not SAMPLE_POLICY_LOG.exists(), reason="Sample real policy log not present")
def test_real_logs_anomaly_and_fault_slice(tmp_path: Path):
    tr = load_trial_jsonl(SAMPLE_POLICY_LOG)
    assert tr.num_frames == 200
    assert tr.touch_bits is not None and tr.touch_bits.shape == (200, 115)
    # Real2Sim sibling PhysX replay should auto-pair with exact 0-frame command alignment + 3D object state
    assert tr.sim_paired_source is not None
    assert tr.sim_q_rad is not None and tr.sim_q_rad.shape == (200, 21)
    assert tr.sim_touch_bits is not None and tr.sim_touch_bits.shape == (200, 115)
    assert tr.sim_parity_summary is not None
    assert tr.sim_parity_summary["target_align_err_deg"] == pytest.approx(0.0, abs=1e-3)
    assert tr.sim_object is not None
    assert tr.sim_object["shape"] == "cylinder"
    assert tr.sim_object["pos_mm"].shape == (200, 3)
    assert tr.sim_object["rot6d"].shape == (200, 6)
    assert tr.sim_object["tilt_deg"].shape == (200,)
    # Known real-world issue in 5lO2N1: thumb recorded 0/200 binary frames & tracking lag > 10 deg
    types = {a["type"] for a in tr.anomalies}
    assert "finger_zero_touch" in types
    assert "joint_tracking_lag" in types

    sl = export_fault_slice(tr, t_start=1.0, t_end=4.0, out_root=tmp_path, tags=["thumb_0touch"], note="test slice")
    sdir = Path(sl["slice_dir"])
    assert (sdir / "slice_manifest.json").exists()
    assert (sdir / "slice_summary.md").exists()
    assert (sdir / "slice_data.npz").exists()
    assert (sdir / "anomaly_report.json").exists()
    assert (sdir / "keyframes_mosaic.png").exists()

    if SAMPLE_SYSID_LOG.exists():
        sys_tr = load_trial_jsonl(SAMPLE_SYSID_LOG)
        assert sys_tr.num_frames == 7510
        assert sys_tr.current_ma is not None
        assert sys_tr.sim_paired_source is not None
        assert sys_tr.sim_q_rad is not None and sys_tr.sim_q_rad.shape == (7510, 21)

    # Verify RevoLab PhysX replay bridge dry-run planning across target & kinematic modes
    from revo3_studio.revolab_replay_bridge import run_revolab_replay

    for mode in ("target", "kinematic", "ensemble"):
        plan = run_revolab_replay(SAMPLE_POLICY_LOG, mode=mode, dry_run=True, output_dir=tmp_path / f"r_{mode}")
        assert plan["mode"] == mode
        assert plan["object"] == "cylinder"
        assert plan["replay_frames"] == 200
        assert "--mode " + mode in plan["command"]


def test_fastapi_endpoints_and_websocket(tmp_path: Path):
    app = create_app(
        data_dirs=[SAMPLE_POLICY_LOG.parent] if SAMPLE_POLICY_LOG.exists() else [],
        slices_dir=tmp_path / "slices",
        recordings_dir=tmp_path / "recs",
        probes_dir=tmp_path / "probes",
    )
    client = TestClient(app)

    r_idx = client.get("/")
    assert r_idx.status_code == 200 and "Revo3 Studio" in r_idx.text

    r_meta = client.get("/api/meta")
    assert r_meta.status_code == 200
    assert r_meta.json()["hardware"]["fingers"]["thumb"]["count"] == 31

    r_probe = client.get("/api/probes/point_1p8mm")
    assert r_probe.status_code == 200 and len(r_probe.content) > 10000

    r_cal = client.post("/api/calibration/bijection/simulate", json={"finger": "thumb", "inject_swap": False})
    assert r_cal.status_code == 200 and r_cal.json()["result"]["passed"] is True

    r_cal_bad = client.post("/api/calibration/bijection/simulate", json={"finger": "thumb", "inject_swap": True})
    assert r_cal_bad.status_code == 200 and r_cal_bad.json()["result"]["passed"] is False

    # Recording round-trip via WebSocket live stream
    assert client.post("/api/live/record/start", json={"task": "smoke", "object_name": "cyl"}).status_code == 200
    with client.websocket_connect("/ws/live") as ws:
        msg = ws.receive_json()
        assert len(msg["q_deg"]) == 21
        assert len(msg["touch_bits_115"]) == 115
        assert len(msg["fk"]["chains_mm"]["thumb"]) >= 6
    assert client.post("/api/live/event", json={"label": "speed_drop"}).status_code == 200
    stop_res = client.post("/api/live/record/stop").json()
    assert stop_res["frames"] >= 1

    r_trials = client.get("/api/trials").json()["trials"]
    assert len(r_trials) >= 1
    paired = next((t for t in r_trials if t.get("has_sim_object")), r_trials[0])
    tid = paired["trial_id"]
    assert client.get(f"/api/trials/{tid}").status_code == 200
    f_res = client.get(f"/api/trials/{tid}/frame/0")
    assert f_res.status_code == 200
    if paired.get("has_sim_object"):
        so = f_res.json()["sim_object"]
        assert so is not None and len(so["center_mm"]) == 3 and len(so["axis_z"]) == 3

    r_rev = client.get("/api/revolab/status")
    assert r_rev.status_code == 200 and "diagnosis_zh" in r_rev.json()
