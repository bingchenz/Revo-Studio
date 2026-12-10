"""Universal Revo3 U21T hardware contract, CAD tactile geometry, and exact USD forward kinematics.

Zero dependency on Isaac Lab, PyTorch, or project-specific policies.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = PACKAGE_ROOT / "assets"
LAYOUT_PATH = ASSETS_DIR / "revo3_u21t_layout.json"
KINEMATICS_PATH = ASSETS_DIR / "revo3_u21t_kinematics.json"

# Universal Revo3 U21T SDK motor order (M0..M20)
SDK_JOINT_ORDER: tuple[str, ...] = (
    "right_little_MPR_joint",
    "right_little_MCP_joint",
    "right_little_PIP_joint",
    "right_little_DIP_joint",
    "right_ring_MPR_joint",
    "right_ring_MCP_joint",
    "right_ring_PIP_joint",
    "right_ring_DIP_joint",
    "right_middle_MPR_joint",
    "right_middle_MCP_joint",
    "right_middle_PIP_joint",
    "right_middle_DIP_joint",
    "right_index_MPR_joint",
    "right_index_MCP_joint",
    "right_index_PIP_joint",
    "right_index_DIP_joint",
    "right_thumb_MCP_joint",
    "right_thumb_PIP_joint",
    "right_thumb_DIP_joint",
    "right_thumb_CMP_joint",
    "right_thumb_CMR_joint",
)

# Common RL / Isaac Lab policy order (supported out of the box; arbitrary custom order also accepted)
DEFAULT_POLICY_JOINT_ORDER: tuple[str, ...] = (
    "right_index_MPR_joint",
    "right_little_MPR_joint",
    "right_middle_MPR_joint",
    "right_ring_MPR_joint",
    "right_thumb_CMP_joint",
    "right_index_MCP_joint",
    "right_little_MCP_joint",
    "right_middle_MCP_joint",
    "right_ring_MCP_joint",
    "right_thumb_CMR_joint",
    "right_index_PIP_joint",
    "right_little_PIP_joint",
    "right_middle_PIP_joint",
    "right_ring_PIP_joint",
    "right_thumb_MCP_joint",
    "right_index_DIP_joint",
    "right_little_DIP_joint",
    "right_middle_DIP_joint",
    "right_ring_DIP_joint",
    "right_thumb_PIP_joint",
    "right_thumb_DIP_joint",
)

# Full Revo3 U21T 11-module tactile contract (446 channels total; fingertip subset = 115 channels)
REVO3_TOUCH_MODULES: dict[int, tuple[str, int]] = {
    0: ("palm", 36),
    1: ("thumb_tip", 31),
    2: ("thumb_pad", 57),
    3: ("index_tip", 21),
    4: ("index_pad", 52),
    5: ("middle_tip", 21),
    6: ("middle_pad", 52),
    7: ("ring_tip", 21),
    8: ("ring_pad", 52),
    9: ("little_tip", 21),
    10: ("little_pad", 52),
}

FINGERS: tuple[str, ...] = ("thumb", "index", "middle", "ring", "little")
FINGER_TIP_MODULE_ID: dict[str, int] = {
    "thumb": 1,
    "index": 3,
    "middle": 5,
    "ring": 7,
    "little": 9,
}
FINGER_TIP_COUNTS: dict[str, int] = {
    "thumb": 31,
    "index": 21,
    "middle": 21,
    "ring": 21,
    "little": 21,
}
FINGER_JOINTS: dict[str, tuple[str, ...]] = {
    "thumb": (
        "right_thumb_CMP_joint",
        "right_thumb_CMR_joint",
        "right_thumb_MCP_joint",
        "right_thumb_PIP_joint",
        "right_thumb_DIP_joint",
    ),
    "index": (
        "right_index_MPR_joint",
        "right_index_MCP_joint",
        "right_index_PIP_joint",
        "right_index_DIP_joint",
    ),
    "middle": (
        "right_middle_MPR_joint",
        "right_middle_MCP_joint",
        "right_middle_PIP_joint",
        "right_middle_DIP_joint",
    ),
    "ring": (
        "right_ring_MPR_joint",
        "right_ring_MCP_joint",
        "right_ring_PIP_joint",
        "right_ring_DIP_joint",
    ),
    "little": (
        "right_little_MPR_joint",
        "right_little_MCP_joint",
        "right_little_PIP_joint",
        "right_little_DIP_joint",
    ),
}

MOTOR_GROUP_EFFORT_NOMINAL_MA = 600.0


def classify_joint_group(joint_name: str) -> str:
    """Map a Revo3 joint name to its 5-group actuator family."""
    if joint_name in ("right_thumb_CMP_joint", "right_thumb_CMR_joint"):
        return "thumb_CM"
    for suffix, grp in (
        ("_MCP_joint", "MCP"),
        ("_MPR_joint", "MPR"),
        ("_PIP_joint", "PIP"),
        ("_DIP_joint", "DIP"),
    ):
        if joint_name.endswith(suffix):
            return grp
    return "other"


def classify_joint_finger(joint_name: str) -> str:
    """Return anatomical finger name for a Revo3 joint."""
    for f in FINGERS:
        if f"_{f}_" in joint_name:
            return f
    return "other"


def _quat_wxyz_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_axis(axis: str, angle_rad: float) -> np.ndarray:
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    if axis == "X":
        return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)
    if axis == "Y":
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class FingerTaxelGeometry:
    """Registered CAD fingertip taxel coordinates & pitch statistics for one finger."""

    finger: str
    module_id: int
    target_link: str
    official_ids: tuple[int, ...]
    positions_dip_m: np.ndarray  # (N, 3) in DIP link frame
    normals_dip: np.ndarray  # (N, 3) outward unit normals in DIP frame
    uv_mm: np.ndarray  # (N, 2) intrinsic fingerpad 2D coordinates in mm
    dist_matrix_mm: np.ndarray  # (N, N) pairwise 3D Euclidean distance in mm
    nn_pitch_min_mm: float
    nn_pitch_median_mm: float
    nn_pitch_max_mm: float


class Revo3HandModel:
    """Pure-NumPy Revo3 U21T kinematic & tactile layout model."""

    def __init__(
        self,
        kinematics_path: Path = KINEMATICS_PATH,
        layout_path: Path = LAYOUT_PATH,
    ) -> None:
        self.kin_data = json.loads(Path(kinematics_path).read_text(encoding="utf-8"))
        self.layout_data = json.loads(Path(layout_path).read_text(encoding="utf-8"))
        self.root_link: str = str(self.kin_data["root_link"])
        self.joints: list[dict[str, Any]] = list(self.kin_data["joints"])
        self._ordered_joints = self._topological_sort(self.joints)
        self.joint_limits_deg: dict[str, tuple[float, float]] = {
            j["name"]: (float(j["lower_deg"]), float(j["upper_deg"]))
            for j in self.joints
            if j["type"] == "revolute"
        }
        self.fingers: dict[str, FingerTaxelGeometry] = self._load_taxel_geometry()
        # Precompute chain segments for 3D skeleton rendering
        self.skeleton_chains: dict[str, list[str]] = {
            "thumb": [
                "right_hand_base_link",
                "right_thumb_CMP_Link",
                "right_thumb_CMR_Link",
                "right_thumb_MCP_Link",
                "right_thumb_PIP_Link",
                "right_thumb_DIP_Link",
                "right_thumb_tip_Link",
            ],
            "index": [
                "right_hand_base_link",
                "right_index_MPR_Link",
                "right_index_MCP_Link",
                "right_index_PIP_Link",
                "right_index_DIP_Link",
                "right_index_tip_Link",
            ],
            "middle": [
                "right_hand_base_link",
                "right_middle_MPR_Link",
                "right_middle_MCP_Link",
                "right_middle_PIP_Link",
                "right_middle_DIP_Link",
                "right_middle_tip_Link",
            ],
            "ring": [
                "right_hand_base_link",
                "right_ring_MPR_Link",
                "right_ring_MCP_Link",
                "right_ring_PIP_Link",
                "right_ring_DIP_Link",
                "right_ring_tip_Link",
            ],
            "little": [
                "right_hand_base_link",
                "right_little_MPR_Link",
                "right_little_MCP_Link",
                "right_little_PIP_Link",
                "right_little_DIP_Link",
                "right_little_tip_Link",
            ],
        }

    def _topological_sort(self, joints: list[dict[str, Any]]) -> list[dict[str, Any]]:
        known = {self.root_link}
        ordered: list[dict[str, Any]] = []
        pending = list(joints)
        while pending:
            nxt = []
            progressed = False
            for j in pending:
                if j["parent"] in known:
                    ordered.append(
                        {
                            **j,
                            "_R0": _quat_wxyz_to_mat(j["local_rot0_wxyz"]),
                            "_R1T": _quat_wxyz_to_mat(j["local_rot1_wxyz"]).T,
                            "_p0": np.asarray(j["local_pos0"], dtype=np.float64),
                            "_p1": np.asarray(j["local_pos1"], dtype=np.float64),
                        }
                    )
                    known.add(j["child"])
                    progressed = True
                else:
                    nxt.append(j)
            if not progressed:
                break
            pending = nxt
        return ordered

    def _load_taxel_geometry(self) -> dict[str, FingerTaxelGeometry]:
        result: dict[str, FingerTaxelGeometry] = {}
        for finger in FINGERS:
            fd = self.layout_data["fingers"][finger]
            sensors = sorted(fd["sensors"], key=lambda s: int(s["official_sensor_id"]))
            pos = np.asarray([s["skin_position_dip_m"] for s in sensors], dtype=np.float64)
            nrm = np.asarray([s["normal_dip"] for s in sensors], dtype=np.float64)
            uv = np.asarray([s["position_sensor_plane_uv_m"] for s in sensors], dtype=np.float64) * 1000.0
            dmat = np.linalg.norm((pos[:, None, :] - pos[None, :, :]) * 1000.0, axis=-1)
            d_nn = dmat + np.eye(len(pos)) * 1e9
            nn = d_nn.min(axis=1)
            result[finger] = FingerTaxelGeometry(
                finger=finger,
                module_id=FINGER_TIP_MODULE_ID[finger],
                target_link=str(fd["target_link"]),
                official_ids=tuple(int(s["official_sensor_id"]) for s in sensors),
                positions_dip_m=pos,
                normals_dip=nrm,
                uv_mm=uv,
                dist_matrix_mm=dmat,
                nn_pitch_min_mm=float(nn.min()),
                nn_pitch_median_mm=float(np.median(nn)),
                nn_pitch_max_mm=float(nn.max()),
            )
        return result

    def forward_kinematics(self, q_by_name: Mapping[str, float]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Compute exact link transforms ``link -> (R_3x3, p_3_m)`` in ``right_hand_base_link`` frame."""
        transforms: dict[str, tuple[np.ndarray, np.ndarray]] = {
            self.root_link: (np.eye(3, dtype=np.float64), np.zeros(3, dtype=np.float64))
        }
        for j in self._ordered_joints:
            Rp, pp = transforms[j["parent"]]
            if j["type"] == "revolute":
                ang = float(q_by_name.get(j["name"], 0.0))
                Rj = _rot_axis(j["axis"], ang)
            else:
                Rj = np.eye(3, dtype=np.float64)
            Rc = Rp @ j["_R0"] @ Rj @ j["_R1T"]
            pc = pp + Rp @ j["_p0"] - Rc @ j["_p1"]
            transforms[j["child"]] = (Rc, pc)
        return transforms

    def fk_skeleton_and_taxels(
        self,
        q_rad: Sequence[float],
        joint_order: Sequence[str] = DEFAULT_POLICY_JOINT_ORDER,
    ) -> dict[str, Any]:
        """Return compact JSON-serializable 3D skeleton chains and 115 taxel 3D points (mm)."""
        q_map = {name: float(val) for name, val in zip(joint_order, q_rad)}
        tf = self.forward_kinematics(q_map)
        chains: dict[str, list[list[float]]] = {}
        for finger, links in self.skeleton_chains.items():
            chains[finger] = [
                [round(float(x) * 1000.0, 2) for x in tf[link][1]]
                for link in links
                if link in tf
            ]
        taxels_3d: dict[str, list[list[float]]] = {}
        for finger, geom in self.fingers.items():
            Rc, pc = tf[geom.target_link]
            pts_mm = ((geom.positions_dip_m @ Rc.T) + pc) * 1000.0
            taxels_3d[finger] = np.round(pts_mm, 2).tolist()
        palm_pos = [round(float(x) * 1000.0, 2) for x in tf["right_palm"][1]] if "right_palm" in tf else [18.0, 0.0, 65.0]
        return {
            "chains_mm": chains,
            "taxels_mm": taxels_3d,
            "palm_mm": palm_pos,
        }

    def export_metadata(self) -> dict[str, Any]:
        """Serialize universal Revo3 U21T contract and CAD fingertip layouts for frontend."""
        return {
            "hand": "right",
            "model": "Revo3 U21T (21-DoF)",
            "layout_version": self.layout_data.get("layout_version", "revo3_right_official_mt_registered_v1"),
            "sdk_joint_order": list(SDK_JOINT_ORDER),
            "default_policy_joint_order": list(DEFAULT_POLICY_JOINT_ORDER),
            "finger_joints": {k: list(v) for k, v in FINGER_JOINTS.items()},
            "joint_limits_deg": self.joint_limits_deg,
            "joint_groups": {j: classify_joint_group(j) for j in SDK_JOINT_ORDER},
            "touch_modules": {
                str(mid): {"name": name, "channels": cnt}
                for mid, (name, cnt) in REVO3_TOUCH_MODULES.items()
            },
            "fingers": {
                finger: {
                    "module_id": g.module_id,
                    "count": len(g.official_ids),
                    "official_ids": list(g.official_ids),
                    "uv_mm": np.round(g.uv_mm, 3).tolist(),
                    "positions_dip_mm": np.round(g.positions_dip_m * 1000.0, 3).tolist(),
                    "nn_pitch_min_mm": round(g.nn_pitch_min_mm, 2),
                    "nn_pitch_median_mm": round(g.nn_pitch_median_mm, 2),
                    "nn_pitch_max_mm": round(g.nn_pitch_max_mm, 2),
                }
                for finger, g in self.fingers.items()
            },
        }
