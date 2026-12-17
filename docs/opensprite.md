# OpenSprite v5 motion tracking on Apple silicon

The XMimic policy follows a time-indexed reference in simulation. It takes ten 105-value
observations and ten future reference frames (770 values) and outputs 31 joint actions.
The JAX checkpoint reads a reference at runtime. The [Pocket Funk floor ONNX](../policies/pocket-funk-floor/README.md)
embeds the encoded reference and takes a frame index. This export completed a
[supervised hardware trial](#pocket-funk-hardware-trial) on OpenSprite v5.

## Assets and data

The adapter imports the existing XSoma OpenSprite asset loader and Metal engine.
This run used the following local checkouts.

| Variable | Default | Revision used |
|---|---|---|
| XSOMA_ROOT | sibling directory `../xsoma-open-sprite` | `9008122` |
| MACMIMIC_ROOT | `~/mac_mimic` | `8b3b06b` |
| OPENSPRITE_REPO | `$MACMIMIC_ROOT/data/OpenSprite-SuperMimic` | `bc570e2` |

Use the Python 3.12 environment in [Mac setup](mac.md#set-up). Skip the G1 data step.
The local training command below expects the four existing reference banks. Run from the
XMimic repository root. The preparation command prints the source SHA-256 values and writes
`data/opensprite.npz` (5,140 frames). It checks the v5 asset revision, joint order,
frame rate and pose layout. Source data and mesh files stay outside version control.

| Input | Clips |
|---|---|
| OpenSprite-SuperMimic `data/motions/run002_mac/v5_locomotion.npz` | Local reconstruction of straight, left, right, start and stop |
| OpenSprite-SuperMimic `outputs/r1-mac/original/walk_stand.npz` | Clearance walk and neutral stand |
| MacMimic `policies/opensprite-standing-groove/standing_groove_reference.npz` | Standing groove |
| MacMimic `policies/opensprite-disco-point/disco_point_reference.npz` | Disco point |

## Train and replay

```sh
py=.venv/bin/python
"$py" -m xmimic.mac.opensprite
run="runs/sprite-$(date +%Y%m%d-%H%M%S)"
"$py" -m xmimic.mac.train --robot opensprite --seed 49 --iters 1000 \
  --envs 768 --wm-batch 512 --pi-batch 256 --log-dir "$run"
"$py" -m xmimic.evaluate "$run" --physics cpu --reps 1 --chunk 100
"$py" -m xmimic.mac.replay "$run/ckpt_001000.npz" --clip disco_point --seconds 12 --out "$run/disco.webp"
"$py" -m xmimic.mac.replay "$run/ckpt_001000.npz" --clip v5_straight --seconds 7.96 --out "$run/walk.webp"
"$py" -m pytest -q tests/test_mac.py tests/test_opensprite.py
```

Use `--motion-dir path/to/bank.npz` for a single compatible native bank. Keep that file
available for evaluation and replay. Checkpoints store the averaged encoder, decoder and
normalizers. The run starts from random weights. No XSoma or MacMimic policy is loaded.

## Measured run

M4 Pro, 48 GB, 768 worlds, 1,944,576 physical control steps and 1,000 accepted updates in
155.25 seconds including startup. Native CPU MuJoCo evaluated each checkpoint once from
frame zero on the same nine clips used in training. The activation of the height or tilt
termination counts as failure and forfeits the rest of the clip. The normalized return is
an equal-weight mean of the nine clip scores. The task differs from the 40-clip G1 benchmark.

| Iteration | Elapsed seconds | Completed | Return |
|---:|---:|---:|---:|
| 400 | 69.70 | 7/9 | 0.6335 |
| 500 | 83.94 | 9/9 | 0.7416 |
| 700 | 112.87 | 9/9 | 0.8362 |
| 1,000 | 155.25 | 9/9 | 0.8707 |

[All checkpoints](../results/opensprite/eval_cpu_r1.csv) ·
[Scores by motion](../results/opensprite/eval_cpu_r1_clips.csv)

Final policy SHA-256 is `9b1f4eda3f3a0a390e91db7e1a8f5703b3f389da845c59e878201b518ac1fd62`.
The combined bank SHA-256 is `a8592508204fb5cce1ac1c5b4a5a2c8f019b58ee047c1e9b3655586240056fb4`.

## Implementation and checks

- XSoma supplies the v5 model through its MacMimic loader, including named gains, effort
  limits and 0.25 action scale. The scene applies implicit-fast position control with ten
  2 ms substeps per 50 Hz action. MuJoCo may warn about conflicting solver settings during
  MJCF attachment. The scene applies the final solver options after compilation.
- The 33-body Metal forest uses XSoma's 64-bit ancestry fix. The generated MLX step uses
  31 joints and a 0.55 drift weight, also used when normalizing world-model targets.
  G1 retains its four substeps and 0.625 drift. G1 mirror tying and mirrored replay are
  disabled for OpenSprite because the joint axes and foot geometry differ.
- XMimic recomputes velocities from poses and tracks all 32 moving bodies. Tests compare
  forward kinematics against MuJoCo, the fused step and reverse sweep against JAX, and a
  20 ms physics step against native MuJoCo. Self-contact on two left-turn poses produced
  a maximum angular velocity difference of 0.0111 rad/s in the 32-state check. The test
  caps absolute pose error at 0.0005 and velocity error at 0.015 with RMS below 0.001.

## Pocket Funk

[Floor ONNX and lab guide](../policies/pocket-funk-floor/README.md) ·
[Floor demo with music](../results/opensprite/pocket-funk/pocket-funk-floor.mp4) ·
[Measurements](../results/opensprite/pocket-funk/measurements.json) ·
[Training scores](../results/opensprite/pocket-funk/eval_cpu_r1.csv)

The 32-beat routine lasts 19.2 s at 100 BPM. It alternates heel accents under
punches, side waves, high reaches and a two-arm finish. The reference keeps
each toe pivot in place using leg IK. The 976 poses include the endpoint at
frame 960 and 15 extra hold frames for goal lookahead. The original nine-clip
motion bank stays unchanged.

The floor video and ONNX use a separate seed-49 policy trained from scratch on a
MacBook Pro with an M4 Pro and 48 GB of unified memory. Training took **149.81 seconds
(2 min 29.81 s)** for 1,000 updates across 768 parallel environments and 1,944,576
simulated control steps. The [trainer](../xmimic/mac/train.py) starts the clock before
model initialization. Initial collection finished at 8.57 s. Each logged time includes
warmup and compilation up to that update, before writing that checkpoint.

| Update | Elapsed seconds | CPU floor evaluation | Normalized return |
|---:|---:|---|---:|
| 300 | 51.15 | Early termination | 0.3276 |
| 400 | 65.17 | First saved checkpoint to finish | 0.9485 |
| 1,000 | 149.81 | Published policy | 0.9927 |

The CPU evaluator tested the training clip once per saved checkpoint after training.
The [timing log](../results/mac/training_times.csv) covers both OpenSprite runs and G1.
SHA-256 of the local iteration-1000 checkpoint is
`7fb0f6a834d634475164376cd938d6375a6949a35e43257fa049b271f9579734`.

The published MP4 and ONNX use the **floor** row. The other rows are simulation comparisons only.
The replay compares three simulations from the same initial joint pose.

| Recording in rollouts.npz | Pelvis | Joint targets | Knee range L/R (deg) | Foot center fore-aft range L/R (mm) |
|---|---|---|---:|---:|
| floor | Free | Policy | 12.4 / 10.6 | 1.7 / 2.4 |
| mounted | Fixed | Policy | 12.7 / 10.9 | 47.7 / 67.3 |
| demo | Fixed | Policy upper body, reference legs | 13.9 / 13.9 | 1.9 / 1.8 |

For the fixed cases the simulator removes the free joint, fixes the pelvis
0.60 m above the ground and integrates all 31 actuated joints under gravity.
In the fixed-pelvis comparison named `demo`, the 12 leg servos receive the next reference pose at each tick.
The policy observes the simulated joints and retains its raw previous action
in history. All values in the table are peak-to-peak ranges at 50 Hz. Foot
centers refer to the collision boxes. Contact counts cover all 9,600 physics
substeps per mounted run. Neither fixed case had any contacts. This idealized
mount excludes strap compliance and sway.

Run from the project root with the Mac environment and asset paths above.
The video step uses FFmpeg with H.264, AAC and animated WebP, plus the macOS Avenir Next font.
Set FFMPEG to the executable path if needed.

```bash
py=.venv/bin/python
"$py" -m xmimic.mac.groove
"$py" -m xmimic.mac.train --robot opensprite --motion-dir results/opensprite/pocket-funk/reference.npz \
  --seed 49 --iters 1000 --envs 768 --wm-batch 512 --pi-batch 256 --log-dir runs/pocket49
"$py" -m xmimic.evaluate runs/pocket49 --physics cpu --reps 1 --chunk 100
"$py" -m xmimic.mac.groove_eval runs/pocket49/ckpt_001000.npz
"$py" -m xmimic.mac.groove_video
```

## Pocket Funk hardware trial

On 17 December 2026, OpenSprite v5 performed the full 32-beat routine in a
supervised trial with sling support. The operator reported that the dance looked
very good. The [published video](../results/opensprite/pocket-funk/pocket-funk-floor.mp4)
shows the MuJoCo run. The measurements below come from the physical robot.

| Measurement | Powered trial |
|---|---:|
| Dance frames | 960 of 960 at 50 Hz (19.2 s) |
| Control window including standing and return | 43.7 s |
| Peak body tilt during the dance | 5.22° |
| Missed deadlines, policy / CAN controller | 0 / 0 |
| Longest time from oldest feedback to target acceptance | 9.33 ms of 20 ms |
| Drives that confirmed disable after the return to standing | 31 of 31 |

The Jetson ran the [published ONNX](../policies/pocket-funk-floor/README.md)
on CPU with ONNX Runtime 1.23.2. The lab adapter used the OpenIMU orientation
to align heading at dance entry while preserving roll and pitch. It reset the
ten-frame history at each policy switch and blended targets back to the standing
policy over 10 ticks (0.2 s). Before the powered run, the same build passed a
full disabled run and a separate test that triggered the 20 ms timeout.

No position targets needed clipping during the dance. During the return to
standing, the controller clipped 18 left ankle pitch targets and 3 right ankle
pitch targets. The largest correction was 0.209 rad. All sampled joint positions
stayed within the configured bounds. The controller also limited two torque
commands each at the right hip pitch and left shoulder roll motors. Measured
torque stayed within the feedback limits.

This trial covers one calibrated robot with sling support. Unsupported operation
remains unverified. The [model contract](../policies/pocket-funk-floor/contract.json)
retains `hardware_qualified: false`.
