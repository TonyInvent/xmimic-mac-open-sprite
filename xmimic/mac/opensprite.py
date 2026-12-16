"""Bridge XSoma's OpenSprite v5 assets and native reference banks into XMimic."""

import hashlib
import os
from pathlib import Path
import sys

import numpy as np

from ..motion import _quat_to_mat_np

ROOT = Path(os.environ.get("XSOMA_ROOT", Path(__file__).resolve().parents[3] / "xsoma-open-sprite")).expanduser()
if not (ROOT / "xsoma/opensprite/assets.py").is_file():
    raise FileNotFoundError("Set XSOMA_ROOT to the xsoma-open-sprite checkout")
sys.path.insert(0, str(ROOT.resolve()))
from xsoma.opensprite.assets import ROOT as MACMIMIC, robot, scene


def model(visual=False):
    m = scene.build_model(visual=visual, studio=visual)
    names = robot.JOINT_NAMES
    joints = np.array([m.joint("robot/" + name).id for name in names])
    bodies = np.flatnonzero(m.body_jntnum)
    index = {int(b): i for i, b in enumerate(bodies)}
    if (m.nu != 31 or m.nq != 38 or not np.array_equal(joints, np.arange(1, 32))
            or not np.array_equal(m.actuator_trnid[:, 0], joints) or m.jnt_pos.any()
            or not np.isclose(m.opt.timestep * robot.DECIMATION, .02)):
        raise ValueError("Unexpected OpenSprite joint, actuator or time layout")
    limits = m.jnt_range[joints]
    meta = dict(robot="opensprite", joint_names=names, tracked_bodies=robot.TRACKED_BODIES,
                asset_revision=robot.source.ASSET_REVISION, control_profile_sha256=robot.source.CONTROL_PROFILE_SHA256,
                decimation=robot.DECIMATION, sim={}, qpos_adr=m.jnt_qposadr[joints], dof_adr=m.jnt_dofadr[joints],
                actuator_of_joint=np.arange(m.nu), free_qpos_adr=0, free_dof_adr=0,
                default_joint_pos=robot.default_joint_pos(), action_scale=robot.action_scales(),
                robot_geom_ids=np.flatnonzero(np.isin(m.geom_bodyid, bodies)),
                com_body_id=m.body("robot/" + robot.COM_BODY).id, com_range=robot.COM_RANGE,
                kin_parent=[-1] + [index[m.body_parentid[b]] for b in bodies[1:]],
                kin_joint_idx=list(range(-1, 31)), kin_axes=m.jnt_axis, kin_off_p=m.body_pos[bodies],
                kin_off_R=_quat_to_mat_np(m.body_quat[bodies]),
                kin_tracked_idx=[index[m.body("robot/" + n).id] for n in robot.TRACKED_BODIES],
                q_lo=limits[:, 0], q_hi=limits[:, 1],
                dr=dict(friction_range=robot.FRICTION_RANGE, joint_offset={".*": robot.JOINT_OFFSET},
                        reset_pos=robot.RESET_POS, reset_rot=robot.RESET_ROT, reset_lin_vel=robot.RESET_LIN_VEL,
                        reset_ang_vel=robot.RESET_ANG_VEL, reset_joint_pos=robot.RESET_JOINT_POS, reset_joint_vel=0.))
    return m, meta


def check_bank(d):
    if (str(d["asset_revision"]) != robot.source.ASSET_REVISION or float(d["fps"]) != 50
            or tuple(d["joint_names"].astype(str)) != robot.JOINT_NAMES):
        raise ValueError("Expected 50 Hz OpenSprite v5 data in the XSoma joint order")


def clips(path):
    with np.load(path, allow_pickle=False) as data:
        check_bank(data)
        names, lengths = data["motion_names"].astype(str), data["motion_lengths"]
        if "qpos" in data:
            q = data["qpos"]
        else:
            root = list(data["body_names"].astype(str)).index("pelvis_link")
            q = np.concatenate((data["body_pos_w"][:, root], data["body_quat_w"][:, root], data["joint_pos"]), -1)
            np.testing.assert_array_equal(data["motion_starts"], np.cumsum(lengths) - lengths)
        if (q.shape != (sum(lengths), 38) or not np.isfinite(q).all() or np.any(lengths < 2)
                or not np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1., atol=1e-4)):
            raise ValueError(f"Invalid reference poses in {path}")
        for name, pose in zip(names, np.split(q, np.cumsum(lengths)[:-1]), strict=True):
            yield str(name), (pose[:, :3], pose[:, 3:7], pose[:, 7:], 50.)


def prepare():
    banks = [robot.UPSTREAM / "data/motions/run002_mac/v5_locomotion.npz",
             robot.UPSTREAM / "outputs/r1-mac/original/walk_stand.npz",
             MACMIMIC / "policies/opensprite-standing-groove/standing_groove_reference.npz",
             MACMIMIC / "policies/opensprite-disco-point/disco_point_reference.npz"]
    names, poses = [], []
    for bank in banks:
        print(bank, hashlib.sha256(bank.read_bytes()).hexdigest())
        for name, (p, quat, joints, _) in clips(bank):
            names.append(name)
            poses.append(np.concatenate((p, quat, joints), -1))
    if len(set(names)) != len(names):
        raise ValueError("Duplicate clip name")
    out = Path("data/opensprite.npz")
    out.parent.mkdir(exist_ok=True)
    np.savez(out, qpos=np.concatenate(poses), joint_names=robot.JOINT_NAMES, fps=50.,
             motion_names=names, motion_lengths=list(map(len, poses)), asset_revision=robot.source.ASSET_REVISION)
    print(out, len(names), "clips", sum(map(len, poses)), "frames")


if __name__ == "__main__":
    prepare()
