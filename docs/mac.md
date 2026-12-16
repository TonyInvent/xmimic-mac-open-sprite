# Train XMimic on Apple silicon

This port trains the **Unitree G1, 29 joints** on 40 G1-retargeted LAFAN1 clips. It uses XMimic v2 at
`7f99ee2` and adapts the Metal build fixes, state error and MuonAdam code from the local
[XSoma Mac port](https://github.com/TonyInvent/xsoma-opensprite) at `9008122`.
The training and replay commands use simulation only. See [OpenSprite v5](opensprite.md)
for the 31-joint model, reference motions and measured results.

## Set up

Run from the repository root on an arm64 Mac with Metal access, Xcode Command Line Tools and uv.
For the existing checkout with a populated environment and data, skip to **Train**.

```sh
uv venv --python 3.12 .venv
uv pip install -r requirements-mac.txt
.venv/bin/python tools/prepare_mac_data.py
```

The last command copies missing files from `~/mac_mimic/data` and verifies all 75 SHA-256 hashes.
Pass another MacMimic data directory as its positional argument if needed. On a fresh machine
without that dataset, run `bash tools/download_data.sh` in its place.
See [the data and mesh notices](../THIRD_PARTY_NOTICES.md) for terms of use.

## Train

```sh
run="runs/g1-$(date +%Y%m%d-%H%M%S)"
.venv/bin/python -m xmimic.mac.train --iters 1200 --log-dir "$run"
.venv/bin/python -m xmimic.evaluate "$run" --physics cpu --latest --reps 1
.venv/bin/python -m xmimic.mac.replay "$run/ckpt_001200.npz" --out "$run/dance.webp"
```

Use a fresh directory for each run. Omit `--log-dir` to generate a timestamped name.
The first run builds the Swift host and Metal shaders under `~/.cache/nablaengine_metal`.
Run in a logged-in graphical session. A process without access to the GPU may report
`No Metal device available` when MLX loads.

The trainer writes `args.json`, per-iteration `train.jsonl` and an averaged policy every
100 iterations and at the final iteration. The NPZ files use the upstream inference format,
including observation and goal normalizers. They omit the world model, critic, optimizers
and replay buffer, so training starts from scratch. The logged `r` is the collection reward
per control step divided by 0.1. The full-clip evaluator measures a separate return.

The CPU evaluator runs native MuJoCo Batch using the original G1 scene. It starts each clip at
frame zero, with friction 1.0, no randomization, no observation noise and the original height
and tilt termination. A fall forfeits the remaining frames. The CSV reports mean normalized
return across clips, frame-weighted return and failed clip names. Omit `--latest` to evaluate
all checkpoints. Use `--group 2` to limit simultaneous policies. The CUDA evaluator remains
the default without `--physics cpu`.

Replay uses a separate single-world MuJoCo simulation and a shared camera for both panels.
The default interval is seconds 60–68 of `dance1_subject2`. Set `--clip`, `--start` and
`--seconds` for another segment. It reports early termination and refuses to loop or reset
the policy to finish a segment. For raw trajectories, use `tools/rollout_cpu.py`.

## Checks

```sh
.venv/bin/python -m pytest -q tests/test_mac.py
.venv/bin/python tests/test_fast_equiv.py
.venv/bin/python -m xmimic.mac.train --iters 5 --envs 128 --wm-batch 128 --pi-batch 64 --horizon 8
```

The Mac suite checks contact dynamics against native MuJoCo, the generated Metal step and
its reverse pass against JAX, tracking terms and critic inputs, both learner losses on
synthetic replay, and ELU gradients at large inputs. The second command runs the upstream
reference versus fast JAX suite separately.

## Implementation

- NablaEngine 1.0.5 runs four 5 ms physics steps per action. The Metal adapter reuses the
  upstream forest model conversion and its torso mass correction. The build allocates 128
  contacts and 576 constraint rows per world with strict checks. The original 64-contact
  limit was exceeded during training. The source fixes target this version's private Metal API.
- CPU JAX handles XMimic resets, domain randomization, history, normalization, replay,
  mirrored world-model samples and difficult-frame sampling. A worker collects the next
  batch while MLX learns from the completed one. Probes are disabled.
- MLX trains a 512–512–512 RMSNorm world model, a 512–256 goal encoder, a 512–512–256
  policy decoder and the original critic. The actor uses 10 observations and 10 future
  frames. Each iteration uses five 8-step world-model updates, one 32-step imagined rollout
  batch, mirror-projected policy gradients and two critic epochs with GAE targets.
- The fused Metal forward and reverse steps come from `tools/gen_step_kernel.py`.
  Imagined actions use the same ±20 bounds as collection. The actor and critic mask positive
  inputs **before** the ELU exponential. This matches JAX and avoids an infinite exponential
  multiplied by zero during backpropagation. Nonfinite imagined updates leave
  the actor, critic, running average and associated optimizer states unchanged. The log tracks
  the cumulative `skipped` count. Five consecutive rejections or a nonfinite world-model
  update stop the run.
- This configuration uses smaller networks and batches, a shorter replay buffer, fewer
  critic epochs and different numerical reductions than upstream H100 training. CPU MuJoCo
  and Warp can diverge over long contact sequences. Use the published Warp protocol for
  comparisons to the paper.

## M4 Pro results

On a 14-core M4 Pro with 48 GB, seed 0 and the 1,200-iteration command above, all 1,200 policy and
critic updates completed. The run used 1,024 environments and 3,104,768 physical control steps.
Training took 315.2 seconds including initialization, compilation and warmup. Throughput averaged
4.63 iterations/s from iterations 101 through 1,200. Some CPU evaluation ran concurrently.

| Iteration | Elapsed seconds | Mean normalized return | Clips completed |
|---:|---:|---:|---:|
| 300 | 120.33 | 0.4054 | 15/40 |
| 600 | 185.98 | 0.6375 | 28/40 |
| 1,200 | 315.20 | 0.7286 | 34/40 |

[Evaluation CSV with failed clips](../results/mac/evaluation.csv). Each checkpoint was tested
once per clip in native CPU MuJoCo. Four of the six final failures were fall-and-recovery
motions. This run falls short of the upstream target of 0.82 and zero failures over three
consecutive checkpoints. The final NPZ has SHA-256
`28632b4487bef680aa718392c44e2d4393aa8cb84f54823e31fac40d5ce2888b`.
