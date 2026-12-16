"""Run XMimic's converted G1 forest directly on shared Metal buffers."""

import os
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import jax
from nablaengine.metal import ffi
from nablaengine.metal.engine import MetalEngine

from .build import prepare


class MetalStep:
    def __init__(self, model, com_body, worlds, substeps):
        if version("nablaengine") != "1.0.5" or model.neq:
            raise ValueError("Metal requires NablaEngine 1.0.5 and a model without equality constraints")
        os.environ["DK_METAL_RUNTIME"] = "1"
        info = ffi.init(model=model, foot_pairs=list(range(model.npair)), com_body=com_body,
                        max_contacts=128, max_rows=576)
        if info["con_words"] != 12 or info["engine"] != "forest":
            raise RuntimeError(f"Unexpected Metal engine layout: {info}")
        directory = ffi._STATE["dir"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "g1.metal"
            prepare(directory, path)
            self.engine = MetalEngine(path, directory, worlds, nsub=substeps)
        self.substeps = substeps
        self.lock = Lock()

    def __call__(self, q, v, warm, ctrl, friction, com, *, iterations, substeps):
        if substeps != self.substeps:
            raise ValueError("Substep count must match the engine")
        shapes = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in (q, v, warm))

        def advance(*args):
            with self.lock:
                e = self.engine
                state = e.state(0)
                state["qpos"][:], state["qvel"][:], state["warm"][:], e.ctrl[0], e.fric[:], e.com[:] = args
                state["bam"][:] = 0
                e.forward(iterations=iterations)
                out = e.state(1)
                return tuple(out[k].copy() for k in ("qpos", "qvel", "warm"))

        return jax.pure_callback(advance, shapes, q, v, warm, ctrl, friction, com)


class SpriteStep(MetalStep):
    """XSoma's 33-body forest and v5 position servos, with XMimic replay state."""

    def __init__(self, worlds, substeps):
        from xsoma.opensprite import engine
        self.substeps = substeps
        self.lock = Lock()
        self.engine = engine.build(engine.model(), worlds)
