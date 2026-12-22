"""Local-only Ego2Robot subprocess. No camera reconstruction or robot control."""

import json
import os
from pathlib import Path
import sys

os.environ["MUJOCO_GL"] = "disable"
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from ego2robot.processors.robot_inpaint.mujoco_bimanual import (
    MujocoCameraParams,
    MujocoTwinBimanualRobot,
)

from .e2r_motion import retarget, smooth


class PlaybackTwin(MujocoTwinBimanualRobot):
    """The upstream IK path, with browser-side rendering instead of CUDA/EGL."""

    IK_MAX_ITERS = 14
    IK_POS_THRESHOLD = 0.0003
    IK_ORI_THRESHOLD = 0.003

    def _init_rendering(self, camera_params):
        # The camera is required by the XML builder only. No pixel projection.
        pass

    def __init__(self):
        cam = MujocoCameraParams(
            "preview",
            np.array([0.0, 0.0, 1.0]),
            np.array([1.0, 0.0, 0.0, 0.0]),
            45,
            (480, 640),
            np.ones(2),
            np.zeros(2),
            np.ones(2) * 500,
        )
        super().__init__("Panda", cam, 480, 640, enable_cross_collision=True)
        self.home = np.tile([0.0, -0.35, 0.0, -2.10, 0.0, 1.75, 0.78, 0.02, 0.02], 2)

    def start(self):
        self.data.qpos[:] = self.home
        mujoco.mj_forward(self.model, self.data)
        self.configuration.update(self.home)
        self.posture_task.set_target_from_configuration(self.configuration)

    def step(self, pose, widths):
        # Upstream robot0 = right. All public arrays of this bridge are left first.
        state = dict(pos=pose[::-1, :3], ori_xyzw=pose[::-1, 3:], gripper_pos=widths[::-1])
        o = self.move_to_target_state(state, render=False)
        return np.array(
            [[o[s + "_pos_err"] * 1000, np.degrees(o[s + "_ori_err"])] for s in ("left", "right")]
        )

    def mesh(self, path):
        """Pack the original MJCF visuals in link coordinates once for both arms."""
        m = self.model
        sections, arrays = [], []
        for i in np.where(m.geom_group == 2)[0]:
            b = int(m.geom_bodyid[i])
            if not m.body(b).name.startswith("robot0_"):
                continue
            mesh = m.geom_dataid[i]
            start, count = m.mesh_faceadr[mesh], int(m.mesh_facenum[mesh])
            at = slice(start, start + count)
            v = m.mesh_vert[m.mesh_vertadr[mesh] + m.mesh_face[at].reshape(-1)]
            n = m.mesh_normal[m.mesh_normaladr[mesh] + m.mesh_facenormal[at].reshape(-1)]
            r = Rotation.from_quat(np.roll(m.geom_quat[i], -1))
            sections.append([b - 2, m.mat(m.geom_matid[i]).name.split("_", 1)[-1], len(v)])
            arrays.extend([r.apply(v) + m.geom_pos[i], r.apply(n)])
        header = json.dumps(sections).encode()
        header += b" " * (-len(header) % 4)
        with path.open("wb") as out:
            out.write(len(header).to_bytes(4, "little"))
            out.write(header)
            for a in arrays:
                out.write(a.astype("<f4").tobytes())


def placement(raw, human):
    """One SE(3) for the whole episode. Never independently recenter the hands."""
    p = raw.reshape(-1, 2, 7)
    ori = Rotation.from_quat(p[:, :, 3:].reshape(-1, 4)).as_matrix().reshape(-1, 2, 3, 3)
    if human:
        # Humanola world: -Y is up. Resolve yaw from the shoulder-side vector.
        up = np.array([0.0, -1.0, 0.0])
        side = np.median(p[:, 0, :3] - p[:, 1, :3], axis=0)
        fwd = np.cross(side, up)
        if np.linalg.norm(fwd) < 1e-5:
            raise ValueError("无法确定双手横向基线")
        fwd /= np.linalg.norm(fwd)
        basis = np.array([fwd, np.cross(up, fwd), up])
        # Mount the virtual work area sideways to keep wrists away from limits.
        # Selected on the local replay; this is not a physical calibration.
        basis = Rotation.from_euler("z", -80, degrees=True).as_matrix() @ basis
        # RobotInpaintProcessor._get_robot_state: site axes = (-Y, -Z, X).
        tool = np.array([[0, 0, 1], [-1, 0, 0], [0, -1, 0]])
    else:
        # HiFi TCP: +X approach, +Y jaw, +Z up. Face average approach downrange.
        a = np.mean(ori[:, :, :, 0], axis=(0, 1))
        basis = Rotation.from_euler("z", -np.arctan2(a[1], a[0])).as_matrix()
        tool = np.array([[0, 0, 1], [0, 1, 0], [-1, 0, 0]])
    xyz = p[:, :, :3] @ basis.T
    center = [0.405, 0, 0.335] if human else [0.19, 0, 0.415]
    shift = np.array(center) - (xyz.max((0, 1)) + xyz.min((0, 1))) / 2
    transform = np.eye(4)
    transform[:3, :3], transform[:3, 3] = basis, shift
    target = np.empty_like(p)
    target[:, :, :3] = xyz + shift
    target[:, :, 3:] = (
        Rotation.from_matrix((basis @ ori @ tool).reshape(-1, 3, 3)).as_quat().reshape(-1, 2, 4)
    )
    return target, transform, tool


def replay(twin, src):
    human = "hands" in src
    if human:
        tracks = retarget(src["hands"])
    else:
        p, g = src["pose"], src["grip"]
        sp, sg = smooth(p, g)
        tracks = dict(pose=p, grip=g, smooth_pose=sp, smooth_grip=sg)
    target, transform, tool = placement(tracks["smooth_pose"], human)
    # No HiFi angle -> metre calibration. Keep Panda jaws fixed in that preview.
    widths = np.clip(tracks["smooth_grip"], 0, 0.08) if human else np.full((len(target), 2), 0.04)
    states, errors, joints, contacts, actual = [], [], [], [], []
    twin.start()
    for p, g in zip(target, widths):
        errors.append(twin.step(p, g))
        contacts.append(twin.detect_cross_contacts())
        d = twin.data
        ids = np.r_[14:25, 2:13]
        states.append(np.c_[d.xpos[ids], d.xquat[ids][:, [1, 2, 3, 0]]])
        joints.append(d.qpos.reshape(2, 9)[::-1, :7].copy())
        actual.append(d.site_xpos[[twin._eef_site_1, twin._eef_site_0]].copy())
    errors = np.array(errors)
    tracks.update(
        target=target,
        world_to_preview=transform,
        tool_to_site=tool,
        width_m=widths,
        body=np.array(states),
        joints=np.array(joints),
        actual=np.array(actual),
        errors=errors,
        contacts=np.array(contacts),
    )
    if any(not np.isfinite(x).all() for x in tracks.values()):
        raise ValueError("运动学解含非有限值")
    return tracks


def main(folder):
    twin = PlaybackTwin()
    twin.mesh(folder / "panda.bin")
    for item in sorted(folder.glob("*.input.npz")):
        with np.load(item, allow_pickle=False) as src:
            tracks = replay(twin, src)
        np.savez_compressed(item.with_suffix(".result.npz"), **tracks)
        e = tracks["errors"]
        print(
            item.name,
            len(e),
            np.round(np.percentile(e, [50, 95], axis=(0, 1)), 2).tolist(),
            "cross",
            np.count_nonzero(tracks["contacts"]),
            flush=True,
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
