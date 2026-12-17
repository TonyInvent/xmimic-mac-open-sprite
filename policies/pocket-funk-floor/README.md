# Pocket Funk · OpenSprite v5 floor policy

[Video with music](https://github.com/TonyInvent/xmimic-mac-open-sprite/raw/refs/heads/main/results/opensprite/pocket-funk/pocket-funk-floor.mp4) ·
[ONNX](pocket_funk_floor.onnx) · [Contract](contract.json) · [Verification](verification.json) ·
[Music](beat.wav) · [Motion reference](../../results/opensprite/pocket-funk/reference.npz)

**Tested on OpenSprite v5 with sling support on 17 December 2026.**
The [hardware trial](../../docs/opensprite.md#pocket-funk-hardware-trial) used this ONNX
with a separate Jetson controller. The robot completed all 960 frames and returned to
standing. This package provides the model and offline replay. The hardware controller
and its protections are external. The contract keeps `hardware_qualified` set to `false`.

The MP4 shows the free-standing MuJoCo simulation with foot contacts and all 31 policy
outputs active. Training from scratch took **2 min 29.81 s** on a MacBook Pro
(M4 Pro, 48 GB) for 1,000 updates with seed 49, including initialization and warmup.
The [training times](../../docs/opensprite.md#pocket-funk) exclude ONNX export and replay.
The MP4 uses the source JAX checkpoint. The ONNX contains the same decoder,
the precomputed motion codes and the reference action offsets for this clip.

## Run the offline check first

Copy this entire directory to the target computer. An existing Python environment with
NumPy and CPU ONNX Runtime is sufficient. No training data, robot connection, Apple GPU
or MuJoCo installation is needed for this check. Use the following commands for a sparse checkout on Linux.

```sh
git clone --depth 1 --filter=blob:none --sparse https://github.com/TonyInvent/xmimic-mac-open-sprite.git
cd xmimic-mac-open-sprite
git sparse-checkout set policies/pocket-funk-floor
cd policies/pocket-funk-floor
sha256sum -c SHA256SUMS
python3 replay.py
```

On macOS use `shasum -a 256 -c SHA256SUMS`. The script checks the same hashes on
both systems. The tested Mac environment used Python 3.12, NumPy 2.5.4 and ONNX Runtime
1.32.0 (CPU). Use a build compatible with the target platform. The model uses ONNX
opset 17, IR 8, BF16 rounding via Cast, and FP32 matrix multiplication.

Look for `PASS | offline floor replay only`. The script reconstructs observations from
960 saved MuJoCo states, feeds back the recorded JAX action from the preceding tick
and compares all 29,760 output values. On the Mac, the maximum absolute action
difference was 0.001391 or less and RMS was 0.0000481. The script rejects a maximum
above 0.005 or RMS above 0.0002. These are numerical replay tolerances. The printed
latency measures model calls only. A pass says nothing about sensor timing, controller
deadlines or physical stability.

## Implement the XMimic interface

**The 99-value MacMimic standing-groove and disco-point actors have a different interface.**
Give Pocket Funk its own model binding, observation builder, frame count and replay check.
Padding the old observation with zeros loses the relative rotation.

| Name | Type and shape | Meaning |
|---|---|---|
| `history` | float32 [1, 10, 105] | Oldest observation first, newest last. Normalization is inside ONNX. |
| `frame` | int64 [1] | One integer from 0 to 959 inclusive. Validate bounds before inference. |
| `action` | float32 [1, 31] | Raw policy action in the exact order of `joint_names` in the contract. |

Each row uses zero-based, inclusive offsets. Use radians and seconds. Let R map
pelvis-frame vectors into world coordinates. The reference rotation is identity
throughout this particular clip.

| Slice | Input |
|---|---|
| 0–30 | Measured joint angles minus `default_joint_pos` |
| 31–61 | Joint velocities in rad/s |
| 62–64 | Pelvis angular velocity in the pelvis frame, rad/s |
| 65–67 | Unit gravity in the pelvis frame, `-R[2, :]` |
| 68–98 | Previous raw action before scaling |
| 99–104 | First two columns of `R.T @ R_reference`, flattened in row-major order |

At frame zero use 31 zeros for the previous action and copy the first observation
into all ten rows. At each following 20 ms tick append one row and discard the
oldest. The last six values at identity are `[1, 0, 0, 1, 0, 0]`. A gyro and gravity
vector alone do not specify heading. Check the lab estimator's orientation convention
and yaw alignment against [the NumPy implementation](replay.py) and replay vectors.

The simulator computes position targets in radians as
`default_joint_pos + action_scale * action` with a per-joint scale of 0.25.
The graph already adds the reference offset. Never replay the raw outputs as positions
or torques. The contract records simulation gains, joint ranges, actuator force ranges,
asset revision and the training control profile fingerprint. These values describe the
simulator. Hardware calibration and controller limits require separate qualification.

## Lab handoff

1. Record the Git revision, SHA-256 results, board, runtime versions and replay output.
   Match all 31 joint names and signs, encoder zeros, units, pelvis axes, orientation
   convention and control profile against the actual installation.
2. Run the lab's native adapter offline on `replay.npz`. Each row contains the state
   **before** inference. `qpos` starts with xyz and quaternion wxyz, `qvel` starts with
   world linear and local angular velocities. Compare packed rows with `obs` and raw
   outputs with `action` (JAX) and `ort_action` (Mac CPU). Use recorded previous actions
   for this comparison. Keep output to drives disabled during offline checks.
3. Verify the target's sensing and timing in read-only mode. Resolve any mismatches,
   invalid data or missed deadlines before powered testing. Keep the lab's independent
   stop, watchdogs, limits and drive-disable procedure in place. Follow the lab's
   approved commissioning protocol for any powered trial.
4. The clip lasts 19.2 s, including exactly 960 action ticks. The 976 reference poses
   include a terminal pose and extra lookahead. Start the optional 48 kHz mono WAV
   at frame zero. Use the controller clock for scheduling. The host owns entry,
   completion and abort handling. The model provides no stand transition, recovery,
   automatic loop or drive control. End the sequence after frame 959.

## Repeat the closed-loop simulation

Use a full checkout with [Mac dependencies and the v5 robot assets](../../docs/opensprite.md#assets-and-data).
Install ONNX Runtime in that environment. Run from the project root. Neither command
requires a training checkpoint. The optional simulator uses its own previous output
and MuJoCo feedback after initialization.

```sh
.venv/bin/python policies/pocket-funk-floor/replay.py --simulate reference
.venv/bin/python policies/pocket-funk-floor/replay.py --simulate rest
```

Both runs started at the first pose. The first used reference velocities and the
second used zero velocities. Both completed 960 frames on the Mac. Maximum horizontal
pelvis displacement was 23.07 and 23.08 mm respectively. No joint exceeded its
modeled range at the sampled control ticks. See [the nominal export checks](verification.json).
These checks exclude sensor noise, communication delay and physical hardware.

## Rebuild the export

Use the [Pocket Funk training and rollout instructions](../../docs/opensprite.md#pocket-funk)
to regenerate the checkpoint and matching `rollouts.npz`. The exporter verifies the
JAX floor trajectory, exports the decoder, runs ONNX replay and closed-loop simulation,
then writes the model, fixtures, contract, WAV and checksums into this directory.
Run in a separate checkout to preserve an existing lab package.

```sh
uv pip install --python .venv/bin/python onnx==1.23.2 onnxruntime==1.32.0
.venv/bin/python -m xmimic.mac.export_floor runs/pocket49/ckpt_001000.npz
.venv/bin/python policies/pocket-funk-floor/replay.py
```

For a different motion the original XMimic checkpoint can accept a new compatible
reference at inference. This fixed-motion ONNX binds the choreography internally.
Changing the audio or replacing an external NPZ leaves its motion unchanged.
