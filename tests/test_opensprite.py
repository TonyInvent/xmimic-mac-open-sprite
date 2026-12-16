"""OpenSprite asset, motion, kinematics and solver checks."""

from pathlib import Path
import sys

import jax
import mujoco
import numpy as np
import pytest

from xmimic.kin import Kinematics
from xmimic.model import load_model
from xmimic.motion import load_motion
from xmimic.sim import Sim

BANK = Path("data/opensprite.npz")
pytestmark = pytest.mark.skipif(not BANK.exists(), reason="Prepare OpenSprite motion bank first")


def test_reference_fk_and_layout():
    m, meta = load_model(robot="opensprite")
    kin = Kinematics(meta)
    mo = load_motion(BANK, kin, [6, 12], robot="opensprite")
    assert (mo.num_joints, mo.goal_dim(10)) == (31, 770)
    assert mo.num_frames == 5140 and len(mo.names) == 9
    assert m.opt.timestep == .002 and meta["decimation"] == 10
    np.testing.assert_array_equal(mo.future_frames(mo.clip_end, 1)[:, 0], mo.clip_end)
    data = mujoco.MjData(m)
    ids = [m.body("robot/" + name).id for name in meta["tracked_bodies"]]
    with np.load(BANK) as bank:
        poses = bank["qpos"]
    for i in np.asarray(mo.clip_start) + 20:
        data.qpos[:] = poses[i]
        mujoco.mj_forward(m, data)
        np.testing.assert_allclose(mo.body_p[i], data.xpos[ids], atol=2e-6)
        np.testing.assert_allclose(mo.body_R[i], data.xmat[ids].reshape(-1, 3, 3), atol=2e-6)


@pytest.mark.skipif(sys.platform != "darwin", reason="Requires Apple Metal")
def test_sprite_metal_step():
    from xmimic.mac.evaluation import CpuStep

    m, meta = load_model(robot="opensprite")
    n = 32
    sim = Sim(m, meta, n, None, eval_mode=True, physics="metal")
    with np.load(BANK) as bank:
        q = bank["qpos"][::100][:n].astype(np.float32)
    v = np.zeros((n, m.nv), np.float32)
    ctrl = q[:, 7:].copy()
    try:
        ref = CpuStep(m, n, 10).advance(q, v, v, ctrl)
        actual = sim.nb_step(q, v, v, ctrl, np.ones(n, np.float32), np.zeros((n, 3), np.float32),
                             iterations=100, substeps=10)
        jax.block_until_ready(actual)
        # Self-contacts in the left turn (wrist/pelvis and shoulder/waist)
        # can shift individual angular velocities. Check position separately
        # and bound both the worst joint and the typical velocity error.
        np.testing.assert_allclose(actual[0], ref[0], rtol=0, atol=5e-4)
        dv = np.asarray(actual[1]) - ref[1]
        assert np.max(np.abs(dv)) < .015
        assert np.sqrt(np.mean(dv**2)) < .001
    finally:
        sim.nb_step.engine.close()


def test_pocket_funk():
    from xmimic.mac.groove import TICKS, choreography
    from xmimic.mac.groove_eval import Mounted, measure

    q = choreography()
    assert q.shape == (TICKS + 16, 38)
    np.testing.assert_allclose(q[TICKS:], np.tile(q[0], (16, 1)), atol=1e-6)
    metrics = measure(q, q)
    assert np.all((metrics["knee_deg"] > 10) & (metrics["knee_deg"] < 16))
    assert np.all(metrics["shoulder_pitch_deg"] > 100)
    assert np.max(metrics["foot_center_xyz_mm"]) < 4
    m, meta = load_model(robot="opensprite")
    d = mujoco.MjData(m)
    d.qpos[:] = q[0]
    mount = Mounted(q[:, 7:19])
    mount.reset(m, d, meta)
    poses = [d.qpos.copy()]
    for pose in q[1:121]:
        d.ctrl[12:] = pose[19:]
        mount.step(d, meta["decimation"])
        poses.append(d.qpos.copy())
    assert mount.contacts == 0
    stats = measure(np.asarray(poses), q[:121])
    assert stats["pelvis_max_xy_mm"] == 0
    assert np.min(stats["min_sole_z_mm"]) > 100
    assert np.max(stats["foot_center_xyz_mm"]) < 10
    assert np.min(stats["knee_deg"]) > 10
