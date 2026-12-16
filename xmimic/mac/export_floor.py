"""Export the Pocket Funk floor actor and check it against the JAX rollout."""

import argparse
import hashlib
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import onnx
from onnx import TensorProto as T, helper as h, numpy_helper
import onnxruntime as ort

from tools.rollout_cpu import rollout
from .. import nets
from ..evaluate import load_ckpt
from ..kin import Kinematics
from ..motion import GOAL_Q_OFFSET, load_motion
from .groove import CLIP, FPS, OUT, TICKS
from .groove_eval import measure
from .opensprite import model

DEST = Path("policies/pocket-funk-floor")
REFERENCE = OUT / "reference.npz"
NAME = "pocket_funk_floor.onnx"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(ckpt, meta):
    params, stats, info = load_ckpt(ckpt)
    cfg = info["args"]
    if (cfg["robot"], cfg["hist"], cfg["goal_frames"], cfg["pi_act"], cfg["pi_norm"]) != (
            "opensprite", 10, 10, "elu", "none"):
        raise ValueError("Expected the 10-frame OpenSprite ELU policy")
    nets.configure(cfg)
    feet = [meta["tracked_bodies"].index(s+"_ankle_roll_link") for s in ("left", "right")]
    motion = load_motion(REFERENCE, Kinematics(meta), feet, robot="opensprite")
    if list(motion.names) != [CLIP] or motion.num_frames < TICKS + 10:
        raise ValueError("Expected the padded Pocket Funk reference")
    # Use the same batch-one computation as the rollout, including BF16 rounding.
    @jax.jit
    def encode(i):
        goal = motion.goal(i[None], 10)
        skip = (goal[:, GOAL_Q_OFFSET:GOAL_Q_OFFSET+31] - meta["default_joint_pos"]) / meta["action_scale"]
        return nets.pi_encode(params, stats, goal)[0], skip[0]

    z, skip = (np.stack(a) for a in zip(*(encode(jnp.int32(i)) for i in range(TICKS))))
    nodes, constants = [], []

    def const(key, x):
        constants.append(numpy_helper.from_array(np.asarray(x, dtype=np.float32), key))
        return key

    def op(kind, output, *inputs, **kw):
        nodes.append(h.make_node(kind, inputs, [output], **kw))
        return output

    normalizer = stats["obs_norm"]
    centered = op("Sub", "centered", "history", const("mu", normalizer["mean"]))
    scaled = op("Div", "normalized", centered, const("std", nets.rn_std(normalizer)))
    flat = op("Flatten", "observations", scaled, axis=1)
    latent = op("Gather", "latent", const("codes", z), "frame")
    residual = op("Gather", "reference_action", const("skip", skip), "frame")
    x = op("Concat", "features", latent, flat, axis=1)
    for i, layer in enumerate(params["dec"]):
        w = const(f"w{i}", jnp.asarray(layer["w"], jnp.bfloat16))
        b = const(f"b{i}", layer["b"])
        # Preserve XMimic input rounding and FP32 accumulation on a CPU.
        rounded = op("Cast", f"bf{i}", x, to=T.BFLOAT16)
        x = op("Cast", f"fp{i}", rounded, to=T.FLOAT)
        x = op("MatMul", f"product{i}", x, w)
        x = op("Add", f"linear{i}", x, b)
        if i < len(params["dec"])-1:
            x = op("Elu", f"activation{i}", x)
    op("Add", "action", x, residual)
    tensor = h.make_tensor_value_info
    graph = h.make_graph(nodes, "PocketFunkFloor", [tensor("history", T.FLOAT, [1, 10, 105]),
                         tensor("frame", T.INT64, [1])], [tensor("action", T.FLOAT, [1, 31])], constants)
    actor = h.make_model(graph, producer_name="xmimic-mac", ir_version=8, opset_imports=[h.make_opsetid("", 17)])
    h.set_model_props(actor, {"checkpoint_sha256": sha(ckpt), "motion_sha256": sha(REFERENCE),
                              "asset_revision": meta["asset_revision"], "mode": "floor", "frames": str(TICKS)})
    onnx.checker.check_model(actor, full_check=True)
    onnx.save(actor, DEST / NAME)
    return info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    ckpt = p.parse_args().checkpoint
    jax.config.update("jax_platforms", "cpu")
    DEST.mkdir(parents=True, exist_ok=True)
    m, meta = model()
    info = export(ckpt, meta)
    args = ckpt, CLIP, 0, TICKS/FPS, REFERENCE
    src = rollout(*args, record_io=True, include_reference=True)
    np.testing.assert_array_equal(src["f"], np.arange(TICKS+1))
    if not src["alive"].all():
        raise ValueError("Source rollout terminated early")
    np.testing.assert_allclose(src["qpos"], np.load(OUT/"rollouts.npz")["floor"], atol=1e-6, rtol=0)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(DEST / NAME), options, providers=["CPUExecutionProvider"])

    def infer(history, i):
        return session.run(["action"], {"history": history[None], "frame": np.array([i], np.int64)})[0][0]

    obs = src["obs"]
    actual = np.stack([infer(obs[np.maximum(0, np.arange(i-9, i+1))], i) for i in range(TICKS)])
    delta = np.abs(actual-src["action"])
    print("Replay max / RMS", delta.max(), np.mean(delta**2)**.5, flush=True)
    if not np.isfinite(delta).all() or delta.max() > .005 or np.mean(delta**2)**.5 > .0002:
        raise ValueError("ONNX replay outside numerical tolerances")
    sim = rollout(*args, actor=infer, record_io=True)
    metrics = measure(sim["qpos"], src["reference"])
    print("Closed loop", sim["alive"].all(), metrics)
    if not sim["alive"].all() or not np.isfinite(sim["action"]).all():
        raise ValueError("ONNX floor rollout failed")
    np.savez_compressed(DEST / "replay.npz", obs=obs, action=src["action"], qpos=src["qpos"][:-1],
                        qvel=src["qvel"], ort_action=actual)
    contract = dict(schema="xmimic_opensprite_floor_v1", hardware_qualified=False,
                    clip=CLIP, iteration=info["iteration"], frames=TICKS, policy_dt=1/FPS,
                    decimation=meta["decimation"], asset_revision=meta["asset_revision"],
                    control_profile_sha256=meta["control_profile_sha256"], checkpoint_sha256=sha(ckpt),
                    reference_sha256=sha(REFERENCE), onnx_sha256=sha(DEST/NAME), replay_sha256=sha(DEST/"replay.npz"),
                    inputs={"history": "float32[1,10,105]", "frame": "int64[1]"}, output={"action": "float32[1,31]"},
                    observation_offsets=dict(relative_q=0, qvel=31, gyro=62, gravity=65, prev_action=68, relative_R6=99),
                    joint_names=meta["joint_names"], default_joint_pos=meta["default_joint_pos"],
                    action_scale=meta["action_scale"], joint_range_rad=m.jnt_range[1:],
                    simulation_kp=m.actuator_gainprm[:, 0], simulation_kd=-m.actuator_biasprm[:, 2],
                    simulation_force_range=m.actuator_forcerange)
    targets = meta["default_joint_pos"] + meta["action_scale"]*sim["action"]
    excess = np.maximum(targets-meta["q_hi"], meta["q_lo"]-targets).max(0)
    report = dict(onnxruntime=ort.__version__, frames=TICKS, completed=True, replay_max_abs=float(delta.max()),
                  replay_rmse=float(np.mean(delta**2)**.5), floor=metrics,
                  target_outside_joint_range_deg={j: float(np.rad2deg(e)) for j, e in zip(meta["joint_names"], excess) if e > 0})
    for file, content in [("contract", contract), ("verification", report)]:
        (DEST / f"{file}.json").write_text(json.dumps(content, default=lambda a: a.tolist(), indent=2, allow_nan=False)+"\n")
    from .groove_video import soundtrack
    soundtrack(DEST/"beat.wav")
    files = ["beat.wav", "contract.json", NAME, "replay.npz", "replay.py", "verification.json"]
    (DEST/"SHA256SUMS").write_text("".join(f"{sha(DEST/f)}  {f}\n" for f in files))


if __name__ == "__main__":
    main()
