"""Compare a single Pocket Funk policy on the floor and with a rigidly mounted pelvis."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from tools.rollout_cpu import rollout
from .groove import CLIP, FPS, OUT, TICKS
from .opensprite import model, scene


class Mounted:
    """Simulate the actuated joints under gravity with no floating base DOFs."""

    def __init__(self, leg_targets=None):
        self.leg_targets = leg_targets

    def reset(self, m, d, meta):
        self.tick = 0
        spec = scene.scene_spec()
        spec.delete(spec.keys[0])
        spec.delete(spec.joint("robot/pelvis_joint"))
        spec.body("robot/pelvis_link").pos = [0, 0, .60]
        self.m = spec.compile()
        scene.apply_options(self.m)
        assert meta['robot'] == 'opensprite' and self.m.nq == self.m.nu == 31
        assert self.m.opt.timestep == m.opt.timestep
        np.testing.assert_array_equal(self.m.actuator_trnid[:, 0], np.arange(31))
        self.d = mujoco.MjData(self.m)
        self.d.qpos[:] = d.qpos[7:]
        self.d.qvel[:] = d.qvel[6:]
        d.qpos[:7] = [0, 0, .60, 1, 0, 0, 0]
        d.qvel[:6] = 0
        self.contacts = 0

    def step(self, d, substeps):
        self.d.ctrl[:] = d.ctrl
        self.tick += 1
        if self.leg_targets is not None:
            self.d.ctrl[:12] = self.leg_targets[self.tick]
        for _ in range(substeps):
            mujoco.mj_step(self.m, self.d)
            self.contacts += int(self.d.ncon > 0)
        d.qpos[7:] = self.d.qpos
        d.qvel[6:] = self.d.qvel


def measure(q, ref):
    m, meta = model()
    d = mujoco.MjData(m)
    ids = [m.geom(f"robot/{s}_foot_collision").id for s in ("left", "right")]
    centers, soles = [], []
    for pose in q:
        d.qpos[:] = pose
        mujoco.mj_fwdPosition(m, d)
        centers.append(d.geom_xpos[ids])
        soles.append(d.geom_xpos[ids, 2] - (abs(d.geom_xmat[ids, 6:]) * m.geom_size[ids]).sum(-1))
    excursion = np.rad2deg(np.ptp(q, axis=0))
    return dict(knee_deg=excursion[[10, 16]], shoulder_pitch_deg=excursion[[21, 28]],
                foot_center_xyz_mm=np.ptp(centers, axis=0)*1000, min_sole_z_mm=np.min(soles, axis=0)*1000,
                pelvis_max_xy_mm=1000*np.max(np.linalg.norm(q[:, :2]-q[0, :2], axis=1)),
                joint_rmse_deg=np.rad2deg(np.mean((q[:, 7:]-ref[:, 7:])**2)**.5),
                joint_limit_overshoot_deg=np.rad2deg(max(0., (q[:, 7:]-meta["q_hi"]).max(),
                                                            (meta["q_lo"]-q[:, 7:]).max())))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    args = p.parse_args()
    ref = np.load(OUT / "reference.npz")["qpos"][:TICKS+1]
    records = {}
    metrics = {"checkpoint": args.checkpoint.name, "reference": measure(ref, ref)}
    for name, stepper in (("floor", None), ("mounted", Mounted()), ("demo", Mounted(ref[:, 7:19]))):
        rec = rollout(args.checkpoint, CLIP, 0, TICKS/FPS, OUT / "reference.npz", stepper=stepper)
        np.testing.assert_array_equal(rec["f"], np.arange(TICKS+1))
        q = records[name] = rec["qpos"]
        assert np.isfinite(q).all()
        metrics[name] = measure(q, ref)
        if stepper:
            metrics[name]["contact_substeps"] = stepper.contacts
        else:
            metrics[name]["alive"] = bool(rec["alive"][-1])
    report = json.dumps(metrics, default=lambda a: a.round(3).tolist(), indent=2, allow_nan=False)
    print(report)
    (OUT / "measurements.json").write_text(report + "\n")
    np.savez_compressed(OUT / "rollouts.npz", **records, fps=FPS)


if __name__ == "__main__":
    main()
