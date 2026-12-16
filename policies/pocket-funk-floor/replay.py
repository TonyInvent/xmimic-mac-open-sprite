"""Offline validation of the Pocket Funk floor actor. No robot or simulator I/O."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent


def observation(q, dq, gyro, R, previous, default):
    """Pack one observation. R maps pelvis coordinates to world coordinates."""
    # Pocket Funk's reference pelvis orientation is identity at every frame.
    relative = R.T[:, :2].reshape(6)
    return np.concatenate((q-default, dq, gyro, -R[2], previous, relative)).astype(np.float32)


def rotation(quat):
    """MuJoCo free joint orientation, scalar first."""
    w, x, y, z = quat / np.linalg.norm(quat)
    return np.array([[1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
                     [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
                     [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]])


def simulate(session, contract, start_q, start_v, from_rest):
    """Optional closed-loop test with the local OpenSprite simulation assets."""
    import sys
    import mujoco

    sys.path.insert(0, str(ROOT.parents[1]))
    from xmimic.mac.opensprite import model
    from xmimic.mdp import TERM_HEIGHT, TERM_TILT

    m, meta = model()
    if (list(meta["joint_names"]) != contract["joint_names"]
            or meta["asset_revision"] != contract["asset_revision"]
            or meta["control_profile_sha256"] != contract["control_profile_sha256"]):
        raise ValueError("Different asset, joint order or control profile")
    default = np.asarray(contract["default_joint_pos"])
    scale = np.asarray(contract["action_scale"])
    np.testing.assert_allclose(default, meta["default_joint_pos"])
    np.testing.assert_allclose(scale, meta["action_scale"])
    m.geom_friction[meta["robot_geom_ids"], 0] = 1.
    d = mujoco.MjData(m)
    d.qpos[:] = start_q
    d.qvel[:] = 0 if from_rest else start_v
    d.ctrl[:] = start_q[7:]
    mujoco.mj_forward(m, d)
    history = np.empty((1, 10, 105), np.float32)
    prev = np.zeros(31)
    poses = [d.qpos.copy()]
    for i in range(contract["frames"]):
        obs = observation(d.qpos[7:], d.qvel[6:], d.qvel[3:6], rotation(d.qpos[3:7]), prev, default)
        if i == 0:
            history[:] = obs
        else:
            history[0, :-1] = history[0, 1:].copy()
            history[0, -1] = obs
        prev = session.run(["action"], {"history": history, "frame": np.array([i], np.int64)})[0][0]
        d.ctrl[:] = default + scale*prev
        if not np.isfinite(d.ctrl).all():
            raise ValueError(f"Invalid target at {i}")
        mujoco.mj_step(m, d, nstep=contract["decimation"])
        if (not np.isfinite(d.qpos).all() or abs(d.qpos[2]-start_q[2]) > TERM_HEIGHT
                or abs(rotation(d.qpos[3:7])[2, 2]-1) > TERM_TILT):
            raise ValueError(f"Floor simulation lost tracking at frame {i}")
        poses.append(d.qpos.copy())
    q = np.stack(poses)
    excursion = np.linalg.norm(q[:, :2]-q[0, :2], axis=1).max()*1000
    excess = np.maximum(q[:, 7:]-meta["q_hi"], meta["q_lo"]-q[:, 7:]).max()
    print(f"MuJoCo floor | {len(poses)-1} steps | pelvis XY max {excursion:.2f} mm "
          f"| max joint overshoot {np.rad2deg(max(0., excess)):.4f} deg")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--simulate", choices=["reference", "rest"], help="Also run local MuJoCo with ONNX feedback")
    args = parser.parse_args()
    for line in (ROOT/"SHA256SUMS").read_text().splitlines():
        expected, filename = line.split()
        if hashlib.sha256((ROOT/filename).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Checksum mismatch: {filename}")
    contract = json.loads((ROOT/"contract.json").read_text())
    if contract["schema"] != "xmimic_opensprite_floor_v1" or contract["frames"] != 960:
        raise ValueError("Unexpected policy contract")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(ROOT/"pocket_funk_floor.onnx"), opts, providers=["CPUExecutionProvider"])
    io = [(v.name, v.shape, v.type) for v in session.get_inputs()+session.get_outputs()]
    if io != [("history", [1, 10, 105], "tensor(float)"), ("frame", [1], "tensor(int64)"),
              ("action", [1, 31], "tensor(float)")]:
        raise ValueError(f"Unexpected actor signature: {io}")
    with np.load(ROOT/"replay.npz", allow_pickle=False) as saved:
        obs, actions, qpos, qvel = (saved[key] for key in ("obs", "action", "qpos", "qvel"))
    n = contract["frames"]
    if [a.shape for a in (obs, actions, qpos, qvel)] != [(n,105), (n,31), (n,38), (n,37)]:
        raise ValueError("Invalid replay fixture")
    default = np.array(contract["default_joint_pos"], dtype=np.float32)
    histories = np.empty((1, 10, 105), dtype=np.float32)
    output = np.empty_like(actions)
    times = np.empty(n)
    packed = np.empty_like(obs)
    for i in range(n):
        q, v = qpos[i], qvel[i]
        prev = actions[i-1] if i else np.zeros(31)
        packed[i] = observation(q[7:], v[6:], v[3:6], rotation(q[3:7]), prev, default)
        if i == 0:
            histories[:] = packed[i]
        else:
            histories[0, :-1] = histories[0, 1:].copy()
            histories[0, -1] = packed[i]
        inputs = {"history": histories, "frame": np.array([i], dtype=np.int64)}
        start = perf_counter_ns()
        output[i] = session.run(["action"], inputs)[0][0]
        times[i] = (perf_counter_ns()-start)*1e-6
    if not all(np.isfinite(x).all() for x in (packed, obs, output, actions)):
        raise ValueError("Non-finite observation or action")
    np.testing.assert_allclose(packed, obs, atol=3e-6, rtol=1e-6)
    diff = np.abs(output-actions)
    rms = np.sqrt(np.mean(diff**2))
    print(f"ORT {ort.__version__} CPU | {n} frames | max obs error {abs(packed-obs).max():.7f}")
    print(f"Raw action error vs JAX | max {diff.max():.7f} | RMS {rms:.7f}")
    print(f"Inference only | median {np.median(times):.3f} ms | p99 {np.percentile(times,99):.3f} ms")
    if diff.max() > .005 or rms > .0002:
        raise ValueError("Replay outside numerical tolerances")
    print("PASS | offline floor replay only")
    if args.simulate:
        simulate(session, contract, qpos[0], qvel[0], args.simulate == "rest")


if __name__ == "__main__":
    main()
