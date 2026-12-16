"""Generate a 32-beat OpenSprite dance with alternate heel accents and planted toes."""

from pathlib import Path

import mujoco
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation

from .opensprite import model, robot

OUT = Path("results/opensprite/pocket-funk")
FPS, BPM = 50, 100
BEATS = 32
TICKS = BEATS * FPS * 60 // BPM
CLIP = "pocket_funk"


def feet(m, q, beats, envelope):
    """Solve both legs with fixed toe pivots and smooth alternating heel lifts."""
    d = mujoco.MjData(m)
    d.qpos[:] = q[0]
    mujoco.mj_forward(m, d)
    jp, jr = np.empty((2, 3, m.nv))
    for side, offset in (("left", 0), ("right", 6)):
        g = m.geom(f"robot/{side}_foot_collision")
        d.qpos[:] = q[0]
        mujoco.mj_forward(m, d)
        r0 = d.geom_xmat[g.id].reshape(3, 3).copy()
        edge = np.array([g.size[0], 0., -g.size[2]])
        pivot = d.geom_xpos[g.id] + r0 @ edge
        phase = beats - (1 if offset else 0)
        lift = (.5 + .5*np.cos(np.pi*phase))**3
        angle = np.deg2rad(3.2) * envelope * lift
        rot = r0 @ Rotation.from_euler('y', angle[:, None]).as_matrix()
        pos = pivot - rot @ edge
        joints = slice(7 + offset, 13 + offset)
        dofs = slice(6 + offset, 12 + offset)
        for i in range(1, len(q)):
            d.qpos[:] = q[i]
            d.qpos[joints] = q[i-1, joints]
            for _ in range(6):
                mujoco.mj_fwdPosition(m, d)
                current = d.geom_xmat[g.id].reshape(3, 3)
                error = np.r_[pos[i] - d.geom_xpos[g.id], Rotation.from_matrix(rot[i] @ current.T).as_rotvec()]
                if np.linalg.norm(error) < 1e-8:
                    break
                mujoco.mj_jacGeom(m, d, jp, jr, g.id)
                d.qpos[joints] += np.linalg.solve(np.vstack((jp, jr))[:, dofs], error)
            else:
                raise ValueError(f"Foot IK failed at {i} on the {side}")
            q[i, joints] = d.qpos[joints]


def choreography():
    m, meta = model()
    q = np.tile(m.key_qpos[0], (TICKS + 16, 1))
    # Use the level stand where both foot boxes make contact.
    q[:, 2] = .46224576
    b = np.arange(len(q)) * (BPM / (60 * FPS))
    u = np.clip(np.minimum(b, BEATS-b) / 2., 0, 1)
    env = u*u*(3 - 2*u)
    q[:, 1] = -.004 * env * np.cos(np.pi*b)
    q[:, 2] -= .0022 * env * (.5 + .5*np.cos(2*np.pi*b))
    feet(m, q, b, env)

    # Shoulder forward, abduction, yaw, elbow bend and wrist roll in degrees.
    rest = [0, 4.6, 0, 34.38, 0]
    guard = [22, 16, 6, 75, 0]
    low = [4, 26, 0, 28, -8]
    hit = [64, 20, 6, 27, 15]
    high = [110, 32, 9, 24, 12]
    wing = [14, 78, 0, 15, -12]
    wave = [32, 59, -17, 91, 19]
    tick = [27, 44, 8, 84, -18]
    v = [88, 59, -8, 21, 12]
    # Pickup, alternating punches, side waves, diagonals and a two-arm finish.
    pairs = [(rest,rest), (guard,guard), (hit,low), (guard,guard), (low,hit), (guard,guard),
             (wing,wing), (tick,tick), (wave,low), (tick,low), (wave,low), (guard,guard),
             (low,wave), (low,tick), (low,wave), (guard,guard),
             (high,low), (hit,guard), (low,high), (guard,hit), (high,low), (wing,wing),
             (low,high), (guard,guard), (tick,tick), (wave,wave), (tick,tick), (wing,wing),
             (v,v), (v,v), (wave,wave), (guard,guard), (rest,rest)]
    pose = np.asarray(pairs, float)
    pose[[0,-1],:,1] = np.abs(np.rad2deg(q[0,[22,29]]))
    pose[[0,-1],:,3] = np.abs(np.rad2deg(q[0,[24,31]]))
    t = np.minimum(b, BEATS)
    arms = PchipInterpolator(np.r_[-1, np.arange(BEATS+1), BEATS+1],
                             np.concatenate([pose[:1], pose, pose[-1:]]), axis=0)(t)
    for k, s in enumerate((1, -1)):
        f, a, y, e, w = arms[:, k].T
        q[:, 21+7*k:28+7*k] = np.deg2rad(np.stack((-s*f, s*a, s*y, -s*e, s*w*.55, .38*w, s*w), -1))
    accent = np.cos(np.pi*b)
    swing = np.sin(.5*np.pi*b)
    q[:, 19:21] = np.deg2rad(env[:,None] * np.stack((3.5*accent, 6*swing), -1))
    q[:, 35:] = np.deg2rad(env[:,None] * np.stack((-3*np.cos(2*np.pi*b), -3.5*accent, 9*swing), -1))
    if np.any(q[:,7:] < meta["q_lo"]) or np.any(q[:,7:] > meta["q_hi"]):
        raise ValueError("Reference exceeds joint range")
    return q


def main():
    q = choreography()
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "reference.npz", qpos=q.astype(np.float32), joint_names=robot.JOINT_NAMES, fps=FPS,
                        motion_names=[CLIP], motion_lengths=[len(q)], asset_revision=robot.source.ASSET_REVISION)
    print("Joint excursions (deg)", np.rad2deg(np.ptp(q[:, 7:], axis=0)).round(2))


if __name__ == "__main__":
    main()
