"""Native MuJoCo replacement for the evaluator's Warp step."""

import os
from threading import Lock

import jax
from mujoco.batch import Batch
import numpy as np

from ..sim import DECIMATION


class CpuStep:
    def __init__(self, model, worlds, substeps=DECIMATION):
        self.substeps = substeps
        self.batch = Batch(model, worlds, nthread=min(worlds, os.cpu_count() or 1))
        self.lock = Lock()

    def advance(self, q, v, warm, ctrl):
        with self.lock:
            b = self.batch
            b.qpos[:], b.qvel[:], b.qacc_warmstart[:], b.ctrl[:] = q, v, warm, ctrl
            b.step(nstep=self.substeps)
            return tuple(x.astype(np.float32) for x in (b.qpos, b.qvel, b.qacc_warmstart))

    def __call__(self, data, target, act, dt):
        shapes = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in data[:3])
        ctrl = data.ctrl.at[:, act].set(target)
        q, v, warm = jax.pure_callback(self.advance, shapes, *data[:3], ctrl)
        return data.replace(qpos=q, qvel=v, qacc_warmstart=warm, ctrl=ctrl, time=data.time + self.substeps * dt)
