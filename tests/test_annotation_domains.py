from __future__ import annotations

import numpy as np

from pyramid.annotation.domains import annotate
from pyramid.model import Episode


def episode(kind, signals=None, meta=None, videos=None):
    return Episode(
        kind=kind,
        dataset="fixture",
        key="ep0",
        fps=10.0,
        timestamps=np.arange(3, dtype=float) / 10,
        signals=signals or {},
        meta=meta or {},
        videos=videos or {},
    )


def test_simulator_uses_direct_read_and_reports_optional_events():
    result = annotate(
        episode(
            "sim",
            {
                "observation.state.joint_position": np.zeros((3, 2)),
                "action.joint_position": np.zeros((3, 2)),
                "observation.state.gripper": np.zeros((3, 2)),
                "sim.contact": np.zeros((3, 1)),
            },
        )
    )
    assert result["mode"] == "simulator_direct_read"
    assert result["direct_read"] is True
    assert result["fields"]["simulator_events"]["status"] == "available"
    assert result["fields"]["joint_state"]["status"] == "available"


def test_robot_and_umi_keep_source_measurements():
    robot = annotate(
        episode(
            "robot",
            {
                "observation.state.joint_position": np.zeros((3, 2)),
                "action.joint_position": np.zeros((3, 2)),
            },
        )
    )
    umi = annotate(
        episode(
            "umi",
            {"observation.state.eef_pose": np.zeros((3, 7))},
            {"frame": {"scope": "world", "position_unit": "m"}},
        )
    )
    assert robot["mode"] == "robot_state_annotation"
    assert robot["direct_read"] is True
    assert umi["mode"] == "umi_trajectory_annotation"
    assert umi["fields"]["eef_pose"]["status"] == "available"
    assert umi["fields"]["coordinate_frame"]["status"] == "available"


def test_ego_missing_modalities_are_explicit_and_tracks_are_candidates():
    ego = annotate(
        episode("ego", videos={"cam_head_0": "clip.mp4"}),
        {"tracking": {"cam_head_0": {"tracks": [{"label": "cup"}]}}, "motions": []},
    )
    assert ego["mode"] == "ego_visual_evidence"
    assert ego["direct_read"] is False
    assert ego["fields"]["objects"]["status"] == "candidate"
    assert "hand_keypoints_21" in ego["missing_fields"]
    assert "body_skeleton" in ego["missing_fields"]
    assert "depth" in ego["missing_fields"]
