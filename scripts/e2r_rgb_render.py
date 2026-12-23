"""Render inferred RGB actions with an Ego2Robot twin, without dataset annotations.

Input NPZ is left-first: pose[N,14] in metres and raw xyzw, grip[N,2] in metres,
valid[N,2], source_frame_indices[N], fps (original movie rate), K, R_w2c, t_w2c,
depth (metric optical Z) and mask (nonzero marks erased pixels). Camera parameters
are RGB estimates in OpenCV convention. The cleaned MP4 retains the source clock.
Run with the isolated e2r environment and third_party/ego2robot_blog on PYTHONPATH.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from contextlib import contextmanager
from fractions import Fraction
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

if sys.platform == "darwin":
    os.environ["MUJOCO_GL"] = "cgl"

import av
import cv2
import mujoco
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize
from scipy.spatial.transform import Rotation
from ego2robot.processors.robot_inpaint import mujoco_bimanual
from ego2robot.processors.robot_inpaint.processor import (
    RobotInpaintProcessor,
    TrainingData,
    TrainingDataSequence,
)

SIDES = ("left", "right")
ANGLE_LIMIT_DEG = 10.
JOINT_STEP_LIMIT_DEG = 15.
MAX_SOLVER_STEP_DEG = 14.  # One degree of margin for the independent audit.
CONTACT_SEPARATION_M = .004  # Local projection target, not a guaranteed minimum clearance.
SUBSTEPS = 9
# Per-arm starting angles, in radians. Finger joints are set separately by
# Ego2Robot's native model-specific calibration during the first IK pass.
ARM_SEEDS = {
    "Panda": (0., -.35, 0., -2.1, 0., 1.75, .78),
    "UR5e": (0., -1.57, 1.57, -1.57, -1.57, 0.),
    "IIWA": (0., .31, 0., -1.87, 0., .73, 0.),
}


def validate_pair(npz, overlay):
    # Keep the web/import stack (pandas, Arrow) out of the MuJoCo environment.
    project = Path(__file__).resolve().parents[1]
    python = Path(os.environ.get("PYRAMID_PLATFORM_PYTHON", project / ".venv/bin/python"))
    code = (
        "import json, sys; from pathlib import Path; from pyramid.e2r_import import load; "
        "ep = load(Path(sys.argv[1]), Path(sys.argv[2])); "
        "print(json.dumps([ep.meta['active_sides'], ep.meta['validation']]))"
    )
    return json.loads(subprocess.check_output(
        [str(python) if python.is_file() else sys.executable, "-B", "-c", code,
         str(npz.resolve()), str(overlay.resolve())], cwd=project,
    ))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def arrays(source, source_frames):
    """Select rows by original frame index, never by display time or approximate FPS."""
    with np.load(source, allow_pickle=False) as packed:
        a = {k: packed[k] for k in (
            "pose", "grip", "valid", "source_frame_indices", "fps", "K",
            "R_w2c", "t_w2c", "mask", "depth",
        )}
    ids = a["source_frame_indices"]
    n = len(ids)
    if (ids.dtype.kind not in "iu" or ids.shape != (n,) or n < 2
            or np.any(ids[1:] <= ids[:-1]) or ids[0] < 0 or ids[-1] >= source_frames):
        raise ValueError("无效源视频帧号")
    if a["pose"].shape not in ((n, 14), (n, 2, 7)):
        raise ValueError("pose 须为左手在前的双手位置和 xyzw 姿态")
    a["pose"] = a["pose"].reshape(n, 2, 7).astype(float)
    if (a["valid"].shape != (n, 2) or a["grip"].shape != (n, 2)
            or not np.isin(a["valid"], [False, True]).all() or not a["valid"].any()):
        raise ValueError("手别、夹爪或手部有效性数据不可用")
    a["valid"] = a["valid"].astype(bool)
    for j in range(2):
        if not a["valid"][:, j].any():
            # A never-observed arm is parked offscreen and omitted from import.
            a["pose"][:, j] = [0, 0, 0, 0, 0, 0, 1]
            a["grip"][:, j] = 0
    if (not np.isfinite(a["pose"]).all() or not np.isfinite(a["grip"]).all()
            or not np.allclose(np.linalg.norm(a["pose"][:, :, 3:], axis=2), 1, atol=1e-3)):
        raise ValueError("活动侧需有限的连续位姿和单位四元数，缺帧须另标 valid=False")
    for key, shape in (("R_w2c", (3, 3)), ("t_w2c", (3,))):
        v = a[key].astype(float)
        if key == "t_w2c" and v.shape[-2:] == (3, 1):
            v = v[..., 0]
        if v.shape in (shape, (1,) + shape):
            v = np.broadcast_to(v, (n,) + shape)
        elif v.shape == (source_frames,) + shape:
            v = v[ids]
        if v.shape != (n,) + shape or not np.isfinite(v).all():
            raise ValueError(key + " 与输入帧不匹配")
        a[key] = v
    r = a["R_w2c"]
    K = a["K"]
    if (not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-3)
            or not np.allclose(np.linalg.det(r), 1, atol=1e-3)
            or K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0, 0], K[1, 1]) <= 0):
        raise ValueError("视频估计的相机参数无效")
    for key in ("depth", "mask"):
        v = a[key]
        if v.ndim != 3 or len(v) not in (n, source_frames):
            raise ValueError(key + " 须为 N×H×W")
        if len(v) != n:
            a[key] = v[ids]
    return a


@contextmanager
def native_context(w, h, native):
    """Upstream's EGL/OSMesa shim lacks Darwin. Keep the CGL context on this thread."""
    if not native or sys.platform != "darwin":
        yield
        return
    ctx = mujoco.GLContext(w, h)
    try:
        ctx.make_current()
        with patch.object(mujoco_bimanual, "_ensure_gl_context", lambda: None):
            yield
    finally:
        ctx.free()


# Darwin command-line or sandbox sessions often have no CoreGraphics connection.
# A small CPU rasterizer replaces only the two OpenGL readbacks. The vertices,
# split normals, link transforms, visual materials and owner IDs come from MJCF.
_RASTER = r"""
#include <math.h>
#include <stdint.h>
static inline double dot(const double *r, const float *v) {
    return r[0]*v[0] + r[1]*v[1] + r[2]*v[2];
}
void draw(int width, int height, int count, const double *K, const double *M,
          const double *offset, const float *v, const float *normals,
          const float *color, int geom, float *depth, uint8_t *rgb, int32_t *object) {
    for (int f=0; f<count; ++f, v+=9, normals+=9) {
        double x[3],y[3],iz[3];
        int j;
        for (j=0;j<3;j++) {
            const float *p=v+3*j;
            double z = dot(M+6,p) + offset[2];
            if(z<=0.01) break;
            iz[j]=1./z;
            x[j]=K[0]*(dot(M,p)+offset[0])*iz[j]+K[2];
            y[j]=K[4]*(dot(M+3,p)+offset[1])*iz[j]+K[5];
        }
        if(j!=3) continue;
        int x0=fmax(0, ceil(fmin(x[0],fmin(x[1],x[2]))));
        int x1=fmin(width-1, floor(fmax(x[0],fmax(x[1],x[2]))));
        int y0=fmax(0, ceil(fmin(y[0],fmin(y[1],y[2]))));
        int y1=fmin(height-1, floor(fmax(y[0],fmax(y[1],y[2]))));
        if(x0>x1 || y0>y1) continue;
        double ax=x[1]-x[0],ay=y[1]-y[0],bx=x[2]-x[0],by=y[2]-y[0];
        double area=ax*by-ay*bx;
        if(fabs(area)<1e-8) continue;
        double inv=1./area;
        for(int iy=y0;iy<=y1;iy++) for(int ix=x0;ix<=x1;ix++) {
            double a=((ix-x[0])*by-(iy-y[0])*bx)*inv;
            double b=(ax*(iy-y[0])-ay*(ix-x[0]))*inv;
            double c=1-a-b;
            if(a<0 || b<0 || c<0) continue;
            int index=iy*width+ix;
            a*=iz[1]; b*=iz[2]; c*=iz[0];
            double d=1./(a+b+c);
            if(d>=depth[index]) continue;
            depth[index]=d;
            object[index]=geom;
            float n[3];
            for(j=0;j<3;j++) n[j]=c*normals[j]+a*normals[j+3]+b*normals[j+6];
            double scale=1./sqrt(1e-14 + n[0]*n[0]+n[1]*n[1]+n[2]*n[2]);
            double nx=dot(M,n)*scale,ny=dot(M+3,n)*scale,nz=dot(M+6,n)*scale;
            double key=fmax(0.,-.36*nx-.59*ny-.72*nz);
            double fill=fmax(0.,.79*nx-.24*ny-.56*nz);
            double spec=fmax(0.,-.19*nx-.32*ny-.928*nz);
            double intensity=.44+.48*key+.17*fill;
            double gloss=.12*pow(spec,26.);
            for(j=0;j<3;j++) rgb[3*index+j]=255.*fmin(1.,color[j]*intensity+gloss);
        }
    }
}
"""


def rasterizer():
    import ctypes as ct
    with TemporaryDirectory() as folder:
        lib = Path(folder) / "zbuffer.so"
        env = dict(os.environ, CLANG_MODULE_CACHE_PATH=folder)
        subprocess.run(
            ["cc", "-std=c99", "-O3", "-shared", "-fPIC", "-x", "c", "-", "-o", str(lib), "-lm"],
            input=_RASTER, text=True, env=env, check=True,
        )
        fn = ct.CDLL(str(lib)).draw
    def arg(dtype):
        return np.ctypeslib.ndpointer(dtype=dtype, flags="C_CONTIGUOUS")
    f, d, i = arg(np.float32), arg(np.float64), ct.c_int
    fn.argtypes = [i, i, i, d, d, d, f, f, f, i, f, arg(np.uint8), arg(np.int32)]
    fn.restype = None
    return fn


class TrackedTwin(mujoco_bimanual.MujocoTwinBimanualRobot):
    """Constrain arm joints after IK, before upstream rendering and validation."""

    def _solve_dual_ik(self, grip_right, grip_left, smooth=True):
        arm = self._all_arm_joint_ids
        self.previous = self.data.qpos[arm].copy() if smooth else None
        super()._solve_dual_ik(grip_right, grip_left, smooth)

    def _settle_contacts(self):
        super()._settle_contacts()
        arm = self._all_arm_joint_ids
        m, d = self.model, self.data
        nominal = d.qpos[arm].copy()
        lo, hi = m.jnt_range[arm].copy().T  # scalar hinge joints
        self.raw_contacts = int(self.detect_cross_contacts())
        self.raw_step = None
        if self.previous is not None:
            self.raw_step = float(np.degrees(np.max(np.abs(nominal - self.previous))))
            lo = np.maximum(lo, self.previous - np.radians(MAX_SOLVER_STEP_DEG))
            hi = np.minimum(hi, self.previous + np.radians(MAX_SOLVER_STEP_DEG))
        q = np.clip(nominal, lo, hi)
        self.projected = bool(self.raw_contacts or not np.array_equal(q, nominal))
        if not self.projected:
            return
        d.qpos[arm] = q
        super()._settle_contacts()
        # Linearize TCP pose deviations around the current joints. Weight one
        # radian as 15 cm at the tool. Never change target poses or finger qpos.
        for iteration in range(6):
            rows = []
            for site in (self._eef_site_0, self._eef_site_1):
                jp, jr = np.empty((2, 3, m.nv))
                mujoco.mj_jacSite(m, d, jp, jr, site)
                rows.extend((jp[:, arm], .15 * jr[:, arm]))
            jac = np.vstack(rows)
            hess = jac.T @ jac + .001 * np.eye(len(arm))
            constraints = []
            for c in d.contact:
                if set(self._geom_owner[[c.geom1, c.geom2]]) != {1, 2}:
                    continue
                # Require positive separation along the MuJoCo contact normal.
                j1, j2 = np.empty((2, 3, m.nv))
                for geom, j in ((c.geom1, j1), (c.geom2, j2)):
                    mujoco.mj_jac(m, d, j, None, c.pos, m.geom_bodyid[geom])
                grad = c.frame[:3] @ (j2 - j1)[:, arm]
                constraints.append(LinearConstraint(
                    grad, grad @ q + CONTACT_SEPARATION_M - c.dist, np.inf))
            if not constraints and iteration:
                break
            result = minimize(
                lambda v: .5 * (v - nominal) @ hess @ (v - nominal), q,
                jac=lambda v: hess @ (v - nominal), constraints=constraints,
                bounds=Bounds(lo, hi), method="SLSQP", options={"ftol": 1e-11, "maxiter": 60},
            )
            if not result.success or not np.isfinite(result.x).all():
                break  # Residual contacts remain visible to upstream validation.
            q = result.x
            d.qpos[arm] = q
            super()._settle_contacts()
        self._prev_arm_qpos = q.copy()


class SoftwareTwin(TrackedTwin):
    """Render the MuJoCo visual meshes from the input pinhole camera."""

    supersample = False

    def _init_rendering(self, camera_params):
        m = self.model
        self._named_cam_id = m.camera(camera_params.name).id
        self.update_camera(camera_params)
        self.draw = rasterizer()
        self.triangles = {}
        for i in np.flatnonzero(m.geom_group == 2):
            mesh = m.geom_dataid[i]
            start = m.mesh_faceadr[mesh]
            faces = slice(start, start + m.mesh_facenum[mesh])
            v = m.mesh_vert[m.mesh_vertadr[mesh] + m.mesh_face[faces]]
            n = m.mesh_normal[m.mesh_normaladr[mesh] + m.mesh_facenormal[faces]]
            mat = m.geom_matid[i]
            color = m.mat_rgba[mat, :3] if mat >= 0 else m.geom_rgba[i, :3]
            self.triangles[i] = (v, n, color)

    def _render(self):
        scale = 2 if self.supersample else 1
        h, w = self.camera_height * scale, self.camera_width * scale
        depth = np.full((h, w), np.inf, np.float32)
        rgb = np.zeros((h, w, 3), np.uint8)
        self.geom_map = np.full((h, w), -1, np.int32)
        camera = self._current_camera_params
        fx, fy = camera.focalpixel
        dx, dy = camera.principalpixel
        shift = (scale - 1) / 2
        k = np.array([[scale*fx, 0, w/2-scale*dx+shift], [0, scale*fy, h/2+scale*dy+shift],
                      [0, 0, 1.]], dtype=np.float64)
        world_to_cv = np.diag([1., -1., -1.]) @ self.data.cam_xmat[self._named_cam_id].reshape(3, 3).T
        rotations = world_to_cv @ self.data.geom_xmat.reshape(-1, 3, 3)
        offsets = (self.data.geom_xpos - self.data.cam_xpos[self._named_cam_id]) @ world_to_cv.T
        for i, (v, normals, color) in self.triangles.items():
            if self.model.geom_group[i] == 2:
                self.draw(w, h, len(v), k, rotations[i], offsets[i], v, normals, color,
                          i, depth, rgb, self.geom_map)
        if not self.supersample:
            return rgb.astype(float) / 255., depth
        # Keep the nearest visible surface for depth/owner, and average only covered
        # RGB samples. Blend silhouette coverage against the original background below.
        size = (w//2, h//2)
        self.alpha = cv2.resize((self.geom_map >= 0).astype("float32"), size,
                                interpolation=cv2.INTER_AREA)
        color = cv2.resize(rgb.astype("float32"), size, interpolation=cv2.INTER_AREA)
        color /= 255 * np.maximum(.25, self.alpha[:, :, None])
        nearest = depth[::2, ::2].copy()
        owner = self.geom_map[::2, ::2].copy()
        for j, i in ((0, 1), (1, 0), (1, 1)):
            candidate = depth[j::2, i::2]
            np.copyto(owner, self.geom_map[j::2, i::2], where=candidate < nearest)
            np.minimum(nearest, candidate, out=nearest)
        self.geom_map = owner
        return color, nearest

    def _generate_masks(self, depth):
        g = self.geom_map
        valid = g >= 0
        body = self.model.geom_bodyid[g]
        gripper = valid & np.isin(body, list(self._gripper_body_ids))
        owners = self._geom_owner[g]
        return tuple(x.astype(np.uint8) for x in (
            valid & ~gripper, gripper, valid & (owners == 1), valid & (owners == 2),
            valid & np.isin(body, list(self._end_body_ids_0)),
            valid & np.isin(body, list(self._end_body_ids_1)),
        ))


class Inpaint(RobotInpaintProcessor):
    """Provide already-estimated arrays in place of upstream dataset discovery."""

    def __init__(self, a, w, h, *, occlude_arms=False, native=False, robot="Panda"):
        self.robot = robot
        self.square = self.debug = False
        self.use_depth = True
        self.occlude_arms = occlude_arms
        self.debug_cameras = []
        self.bimanual_setup = "bimanual"
        self.active = a["valid"].any(axis=0)
        self._has_left, self._has_right = self.active
        k = a["K"]
        self.intrinsics_dict = dict(
            fx=float(k[0, 0]), fy=float(k[1, 1]), cx=float(k[0, 2]), cy=float(k[1, 2]),
            new_w=w, new_h=h,
        )
        c2w = a["R_w2c"].transpose(0, 2, 1)
        self.per_frame_extrinsics = {
            "R_c2w": c2w,
            "t_c2w": -np.einsum("nij,nj->ni", c2w, a["t_w2c"]),
        }
        self.union_indices = np.arange(len(a["pose"]))
        self.commands, self.widths = self._compute_gripper_actions(a["grip"])
        self.states = [
            [self._get_robot_state(p[:3], Rotation.from_quat(p[3:]).as_matrix(), g, j == 0)
             for j, (p, g) in enumerate(zip(frame, grip))]
            for frame, grip in zip(a["pose"], self.widths)
        ]
        twin_type = TrackedTwin if native else SoftwareTwin
        self.twin_robot = twin_type(
            self.robot, self._get_mujoco_camera_params_at_frame(0),
            camera_height=h, camera_width=w, use_raw_orientation=True, enable_cross_collision=True,
        )
        twin = self.twin_robot
        if (twin.arm_dof != len(ARM_SEEDS[self.robot])
                or not np.array_equal(twin.model.jnt_qposadr, np.arange(twin.model.nq))
                or not np.all(twin.model.jnt_limited[twin._all_arm_joint_ids])):
            raise ValueError("Expected bounded scalar arm joints")
        if twin._named_cam_id < 0:
            raise RuntimeError("MuJoCo 相机初始化失败")
        twin.IK_MAX_ITERS = 16
        twin.IK_POS_THRESHOLD = 0.0003
        twin.IK_ORI_THRESHOLD = 0.003
        self.groups = twin.model.geom_group.copy()
        self.select_mounts(a)
        self.solver_log = []

    def reset(self, left, right):
        self._move_robot_bases(right, left)
        t = self.twin_robot
        t.data.qpos[:] = .02 if self.robot == "Panda" else 0.
        t.data.qpos[t._all_arm_joint_ids] = np.tile(ARM_SEEDS[self.robot], 2)
        mujoco.mj_forward(t.model, t.data)
        t.configuration.update(t.data.qpos)
        t.posture_task.set_target_from_configuration(t.configuration)
        t._prev_arm_qpos = None
        # Repeatedly solve the first target without advancing the image clock.
        for _ in range(5):
            self.solve(0, init=True)

    def solve(self, k, init=False):
        twin = self.twin_robot
        pair = self.states[k][::-1]
        target = dict(pos=[s.pos for s in pair], ori_xyzw=[s.ori_xyzw for s in pair],
                      gripper_pos=[s.gripper_pos for s in pair])
        for j in np.flatnonzero(~self.active):
            site = [twin._eef_site_1, twin._eef_site_0][j]
            target["pos"][1-j] = twin.data.site_xpos[site].copy()
            target["ori_xyzw"][1-j] = Rotation.from_matrix(
                twin.data.site_xmat[site].reshape(3, 3)
            ).as_quat()
        return twin.move_to_target_state(target, init=init, render=False)

    def mount_score(self, a, mount, sample):
        self.reset(*mount)
        twin = self.twin_robot
        values = []
        prev = None
        for k in sample:
            linked = prev is not None and k == prev + 1
            result = self.solve(k, init=not linked)
            prev = k
            sides = [s for s, seen in zip(SIDES, a["valid"][k]) if seen]
            if not sides:
                continue
            # Rank by tracking, remaining contacts, and abrupt requested joint changes.
            pos = max(result[s+"_pos_err"] for s in sides) / self.TRACKING_ERROR_THRESHOLD
            angle = np.degrees(max(result[s+"_ori_err"] for s in sides)) / ANGLE_LIMIT_DEG
            step = (twin.raw_step or 0) / JOINT_STEP_LIMIT_DEG
            # An iiwa wrist can fold its gripper into link 5 without any
            # inter-arm collision. Score both kinds of model contact.
            own = 0
            for contact in twin.data.contact:
                first, second = twin._geom_owner[[contact.geom1, contact.geom2]]
                own += int(first and first == second and self.active[2 - first])
            values.append(pos + angle + 2 * (twin.detect_cross_contacts() + own)
                          + .2 * twin.raw_contacts + .15 * step)
        return np.mean(values) + np.percentile(values, 95) + .5 * np.max(values)

    def select_mounts(self, a):
        """One mount pair per take. Never alter the input actions or camera trajectory."""
        seen = a["valid"]
        pts = a["pose"][:, :, :3][seen]
        center = np.median(pts, axis=0)
        if not self.active.all():
            center[1] = 0
        sample = np.flatnonzero(seen.any(axis=1))
        sample = sample[np.linspace(0, len(sample)-1, min(len(sample), 24), dtype=int)]
        choices = []
        spacings = (.27, .38, .44, .49, .53)
        if self.robot == "IIWA":
            spacings += (.60,)
        for reach, drop in ((.40, .34), (.33, .41), (.45, .43), (.26, .38),
                            (.32, .25), (.32, .16), (.28, .20), (.38, .16)):
            for spacing in spacings:
                mount = np.array([center + [-reach, spacing, -drop],
                                  center + [-reach, -spacing, -drop]])
                for j in np.flatnonzero(~self.active):
                    mount[j, 1] = 2.5 if j == 0 else -2.5
                choices.append((self.mount_score(a, mount, sample), mount))
        # Rescore finalists on adjacent frames to catch branch changes between keyframes.
        sample = np.arange(len(seen))
        if len(sample) > 400:
            starts = np.linspace(0, len(sample) - 20, 20, dtype=int)
            sample = np.unique(np.r_[np.flatnonzero(seen.any(1))[0],
                                     (starts[:, None] + np.arange(20)).ravel()])
        finalists = sorted(choices, key=lambda pair: pair[0])[:6]
        self.mounts = min((mount for _, mount in finalists),
                          key=lambda m: self.mount_score(a, m, sample))
        self.reset(*self.mounts)

    def _process_robot_overlay_with_depth(self, img, hand_mask, img_depth, robot_results):
        if self.occlude_arms:
            # Preserve foreground objects under the arm too. Never use removed-arm depth.
            visible = ((self._dilate_mask(hand_mask) > 0)
                       | (img_depth + .01 >= robot_results["depth_img"]))
            robot_results = {**robot_results, "robot_mask": robot_results["robot_mask"] & visible}
        return super()._process_robot_overlay_with_depth(img, hand_mask, img_depth, robot_results)

    def process(self, a, i, frame):
        h, w = frame.shape[:2]
        valid = a["valid"][i]
        twin = self.twin_robot
        # Hide missing sides before both RGB and segmentation passes. Robot 0 is right.
        twin.model.geom_group[:] = self.groups
        for j in np.flatnonzero(~valid):
            twin.model.geom_group[twin._geom_owner == 2-j] = 5
        depth = cv2.resize(a["depth"][i].astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        depth[~np.isfinite(depth) | (depth <= 0)] = np.inf
        mask = cv2.resize((a["mask"][i] > 0).astype("uint8"), (w, h), interpolation=cv2.INTER_NEAREST)
        images = {"human_imgs": {i: frame}, "human_masks": {i: mask}, "imgs_depth": {i: depth}}
        result = self._process_single_frame(images, *self.states[i], i)
        self.solver_log.append(dict(initial_contacts=twin.raw_contacts,
                                    initial_max_step_deg=twin.raw_step,
                                    projection_attempted=twin.projected))
        log = result["log_data"]
        data = dict(frame_idx=i, overlap_ratio=result["overlap_ratio"], coverage=result["coverage"])
        for j, side in enumerate(SIDES):
            state = self.states[i][j]
            err = log["error_" + side]
            fields = dict(
                valid=bool(valid[j] and err <= self.TRACKING_ERROR_THRESHOLD),
                action_pos=state.pos, action_orixyzw=a["pose"][i, j, 3:],
                gripper_width=self.widths[i, j], action_gripper=self.commands[i, j],
                actual_pos=log["actual_pos_" + side],
                actual_orixyzw=self._convert_mujoco_ori_to_raw(log["actual_ori_" + side])
                if self.active[j] else np.full(4, np.nan),
                actual_joints=log["actual_joints_" + side],
                actual_gripper=log["actual_gripper_" + side],
                base_pos=log["base_pos_" + side], base_ori=log["base_ori_" + side],
                tracking_error=err,
            )
            data.update({key + "_" + side: value for key, value in fields.items()})
        data["valid"] = bool(result["is_valid"] and valid[self.active].all())
        overlay = result["rgb_robot_overlay"]
        if getattr(twin, "supersample", False):
            edge = (twin.alpha > 0) & (twin.alpha < 1)
            alpha = twin.alpha[edge][:, None]
            overlay[edge] = np.round(alpha * overlay[edge] + (1-alpha) * frame[edge])
        return overlay, TrainingData(**data)


def audit_contacts(td, proc, rows):
    """Replay saved joint states in fresh MuJoCo data, including the gripper joints."""
    twin = proc.twin_robot
    m = twin.model
    d = mujoco.MjData(m)
    ids = td["source_frame_indices"]
    q = np.full((len(ids), m.nq), np.nan)
    sites = {}
    for index, side in enumerate(("right", "left")):
        q[:, getattr(twin, f"_arm_joint_ids_{index}")] = td["actual_joints_" + side]
        q[:, getattr(twin, f"_gripper_joint_ids_{index}")] = td["actual_gripper_" + side]
        sites[side] = getattr(twin, f"_eef_site_{index}")
    if not np.isfinite(q).all() or not twin.enable_cross_collision:
        raise ValueError("回放需完整的关节、手指与跨臂接触检测")

    def check(values):
        d.qpos[:] = values
        mujoco.mj_forward(m, d)
        cross = own = 0
        for c in d.contact:
            first, second = twin._geom_owner[[c.geom1, c.geom2]]
            if first and second:
                if first != second:
                    cross += 1
                elif proc.active[2 - first]:
                    own += 1
        return cross, own

    max_fk = 0.
    cross_steps, own_steps, pairs, flagged = 0, 0, 0, []
    for i, row in enumerate(rows):
        cross, own = check(q[i])
        if cross != row["contacts"]:
            raise ValueError("保存的关节回放与渲染时的跨臂接触数不符")
        row["self_contacts"] = own
        for side, site in sites.items():
            error = np.linalg.norm(d.site_xpos[site] - td["actual_pos_" + side][i])
            max_fk = max(max_fk, float(error))
        if i == 0 or ids[i] != ids[i-1] + 1:
            continue
        pairs += 1
        events = []
        for k in range(1, SUBSTEPS + 1):
            cross, own = check(q[i-1] + (q[i] - q[i-1]) * (k / (SUBSTEPS + 1)))
            cross_steps += int(cross > 0)
            own_steps += int(own > 0)
            if cross or own:
                events.append(dict(step=k, cross_contacts=cross, self_contacts=own))
        if events:
            flagged.append(dict(start=int(ids[i-1]), end=int(ids[i]), events=events))
    if max_fk > 1e-6:
        raise ValueError("保存的关节回放与渲染时的末端位置不符")
    return dict(
        method="Linear interpolation of stored arm and finger qpos. MuJoCo model contacts only.",
        includes_finger_joints=True, includes_finger_collision_geoms=True,
        includes_invalid_rows=True, checks_scene_objects=False, continuous_guarantee=False,
        max_saved_fk_error_mm=max_fk * 1000,
        adjacent_pairs=pairs, skipped_source_gaps=len(ids)-1-pairs,
        interior_samples_per_pair=SUBSTEPS, samples=SUBSTEPS * pairs,
        cross_contact_samples=cross_steps, self_contact_samples=own_steps,
        pairs_with_contact=len(flagged), flagged_pairs=flagged,
    )


def audit(td, a, proc):
    """Separate check on saved FK, contacts and adjacent joint deltas. Preserve upstream valid."""
    ids = td["source_frame_indices"]
    adjacent = np.r_[False, np.diff(ids) == 1]
    contact = td["overlap_ratio"].astype(int)
    valid = td["valid"].astype(bool)
    state = valid & (contact == 0)
    large_angle = np.zeros_like(state)
    large_position = np.zeros_like(state)
    jump = np.zeros_like(state)
    rows = [dict(source_frame=int(idx), valid=bool(valid[i]), contacts=int(contact[i]),
                 **proc.solver_log[i]) for i, idx in enumerate(ids)]
    maximum = {}
    for j, side in enumerate(SIDES):
        seen = a["valid"][:, j]
        if not seen.any():
            continue
        state &= td["valid_" + side]
        pose = a["pose"][:, j]
        if not (np.allclose(pose[:, :3], td["action_pos_" + side], atol=1e-6)
                and np.allclose(pose[:, 3:], td["action_orixyzw_" + side], atol=1e-6)
                and np.allclose(proc.widths[:, j], td["gripper_width_" + side])):
            raise ValueError("渲染结果的动作与输入目标不一致")
        p = np.linalg.norm(pose[:, :3] - td["actual_pos_" + side], axis=1)
        ref = Rotation.from_quat(pose[:, 3:])
        actual = Rotation.from_quat(td["actual_orixyzw_" + side])
        angle = np.degrees((ref.inv() * actual).magnitude())
        step = np.r_[0., np.degrees(abs(np.diff(td["actual_joints_" + side], axis=0))).max(1)]
        linked = adjacent & seen & np.roll(seen, 1)
        maximum[side] = float(np.max(step[linked])) if linked.any() else None
        large_angle |= seen & (angle > ANGLE_LIMIT_DEG)
        large_position |= seen & (p > proc.TRACKING_ERROR_THRESHOLD)
        jump |= linked & (step > JOINT_STEP_LIMIT_DEG)
        for i, row in enumerate(rows):
            row[side] = dict(
                position_error_mm=float(p[i] * 1000), angle_error_deg=float(angle[i]),
                max_joint_step_deg=float(step[i]) if linked[i] else None,
            ) if seen[i] else None
    state &= ~large_angle & ~large_position
    action = adjacent & state & np.roll(state, 1) & ~jump
    for i, row in enumerate(rows):
        row.update(strict_state=bool(state[i]), strict_action_to_next=bool(
            i + 1 < len(rows) and action[i + 1]))
    interpolated = audit_contacts(td, proc, rows)
    self_contact = np.array([row["self_contacts"] > 0 for row in rows])
    return dict(
        trainable=False, scope="Discrete simulation frames only. No real-world safety inference.",
        index="Original zero-based source frames. A step or gap is indexed by its arrival frame.",
        limits=dict(angle_deg=ANGLE_LIMIT_DEG, joint_step_deg=JOINT_STEP_LIMIT_DEG,
                    position_mm=1000 * proc.TRACKING_ERROR_THRESHOLD, max_contacts=0),
        summary=dict(
            frames=len(rows), valid_frames=int(valid.sum()), strict_states=int(state.sum()),
            strict_actions=int(action.sum()), max_joint_step_deg=maximum,
            initial_contact_frames=sum(r["initial_contacts"] > 0 for r in rows),
            projection_attempts=sum(r["projection_attempted"] for r in rows),
            contact_frames=int((contact > 0).sum()), self_contact_frames=int(self_contact.sum()),
            large_angle_frames=int(large_angle.sum()),
            large_position_frames=int(large_position.sum()), jump_frames=int(jump.sum()),
        ),
        flagged_source_frames=dict(
            cross_contact=ids[contact > 0].tolist(), self_contact=ids[self_contact].tolist(),
            angle=ids[large_angle].tolist(),
            position=ids[large_position].tolist(), jump=ids[jump].tolist(),
            gap=ids[1:][~adjacent[1:]].tolist(), invalid=ids[~valid].tolist(),
        ),
        interpolation=interpolated, frames=rows,
    )


def render(source, background, output, *, occlude_arms=False, native=False, supersample=False,
           robot="Panda"):
    if native and supersample:
        raise ValueError("高分辨率采样仅适用于 CPU 渲染")
    source, background, output = map(Path, (source, background, output))
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("输出目录非空，请选择新目录")
    with TemporaryDirectory(dir=output.parent) as temp, av.open(str(background)) as movie:
        folder = Path(temp)
        stream = movie.streams.video[0]
        w, h = stream.codec_context.width, stream.codec_context.height
        if w % 2 or h % 2 or not stream.frames:
            raise ValueError("背景 MP4 必须是偶数宽高且帧数已知")
        a = arrays(source, stream.frames)
        ids = a["source_frame_indices"].astype(int)
        rate = Fraction(float(a["fps"].item())).limit_denominator(1001)
        if rate <= 0:
            raise ValueError("源视频帧率无效")
        seq = TrainingDataSequence()
        with native_context(w, h, native):
            proc = Inpaint(a, w, h, occlude_arms=occlude_arms, native=native, robot=robot)
            proc.twin_robot.supersample = supersample
            setup = "bimanual" if proc.active.all() else "single_arm"
            name = f"{robot}_{setup}"
            overlay = folder / f"video_overlay_{name}.mp4"
            npz = folder / f"training_data_{name}.npz"
            try:
                with av.open(str(overlay), "w") as dest:
                    video = dest.add_stream("libx264", rate=rate)
                    video.codec_context.width, video.codec_context.height, video.codec_context.pix_fmt = w, h, "yuv420p"
                    video.codec_context.options = {"crf": "16", "preset": "fast"}
                    i = 0
                    for k, f in enumerate(movie.decode(video=0)):
                        if k != ids[i]:
                            continue
                        rgb, training = proc.process(a, i, f.to_ndarray(format="rgb24"))
                        seq.add_frame(training)
                        pic = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgb), format="rgb24")
                        pic.pts, pic.time_base = int(k-ids[0]), 1/rate
                        dest.mux(video.encode(pic))
                        i += 1
                        if i % 50 == 0:
                            print(f"{i}/{len(ids)}", flush=True)
                        if i == len(ids):
                            break
                    dest.mux(video.encode())
                if i != len(ids):
                    raise ValueError("背景帧数不足")
            finally:
                proc.twin_robot.close()
        seq.save(str(npz))
        with np.load(npz, allow_pickle=False) as data:
            td = dict(data)
        td.update(source_frame_indices=ids, hand_detected_left=a["valid"][:, 0],
                  hand_detected_right=a["valid"][:, 1], both_hands_nd=~a["valid"].any(axis=1))
        np.savez_compressed(npz, **td)
        # The importer indexes camera arrays by original video frame. Omitted rows
        # carry no estimated pose and must never be mistaken for known calibration.
        camera = {}
        for key in ("R_w2c", "t_w2c"):
            out = np.full((stream.frames,) + a[key].shape[1:], np.nan)
            out[ids] = a[key]
            camera[key] = out
        np.savez_compressed(folder / "cam_extrinsics.npz", **camera)
        (folder / "cam_intrinsics.json").write_text(json.dumps(proc.intrinsics_dict))
        active, validation = validate_pair(npz, overlay)
        quality = audit(td, a, proc)
        (folder / "quality.json").write_text(json.dumps(quality, indent=2, allow_nan=False))
        accuracy = {}
        for j, side in enumerate(SIDES):
            detected = a["valid"][:, j]
            if not detected.any():
                continue
            actual = Rotation.from_quat(td["actual_orixyzw_" + side][detected])
            target = Rotation.from_quat(td["action_orixyzw_" + side][detected])
            angles = np.degrees((target.inv() * actual).magnitude())
            distances = 1000 * td["tracking_error_" + side][detected]
            accuracy[side] = {
                "input_valid_frames": int(detected.sum()),
                "position_mm_p50_p95_max": np.percentile(distances, [50, 95, 100]).tolist(),
                "angle_deg_p50_p95_max": np.percentile(angles, [50, 95, 100]).tolist(),
            }
        metrics = dict(
            source="RGB inference only", simulated=True, trainable=False, robot=robot,
            camera="estimated from RGB, not calibrated", source_sha256=sha(source),
            background_sha256=sha(background), overlay_sha256=sha(overlay),
            training_sha256=sha(npz), active=active,
            validation=validation, mounts_left_right=proc.mounts.tolist(), tracking=accuracy,
            coverage_mean=float(np.mean(td["coverage"])),
            cross_contact_frames=int(np.count_nonzero(td["overlap_ratio"])),
            rasterizer="native" if native else "cpu-zbuffer", occlude_arms=occlude_arms,
            supersample=supersample, quality=quality["summary"],
            ik=dict(first_target_warmup=5, max_joint_step_deg=MAX_SOLVER_STEP_DEG,
                    contact_projection_target_mm=1000 * CONTACT_SEPARATION_M,
                    contact_projection=f"MuJoCo normal Jacobians, bounded {robot} arm joints"),
        )
        (folder / "render.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2))
        output.mkdir(exist_ok=True)
        for path in folder.iterdir():
            path.replace(output / path.name)
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--background", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--robot", choices=tuple(ARM_SEEDS), default="Panda")
    p.add_argument("--occlude-arms", action="store_true", help="同时对机械臂执行前景深度遮挡")
    p.add_argument("--native", action="store_true", help="使用原生图形上下文，默认采用 CPU 深度缓冲")
    p.add_argument("--supersample", action="store_true", help="CPU 使用 2×2 抗锯齿")
    args = p.parse_args()
    print(json.dumps(render(args.input, args.background, args.output,
                            occlude_arms=args.occlude_arms, native=args.native,
                            supersample=args.supersample, robot=args.robot), indent=2))


if __name__ == "__main__":
    main()
