"""Train an XMimic motion tracker on Apple silicon."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import time

import jax
import jax.numpy as jnp
import mlx.core as mx
from mlx.utils import tree_map
import numpy as np

from ..config import Config
from ..fast import FastXMimic
from ..runtime import export_policy
from .data import sample
from .learner import Learner


def to_mlx(tree):
    return tree_map(lambda x: mx.array(np.asarray(x)), tree)


def train(c):
    directory = Path(c.log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "args.json").open("x") as f:
        json.dump(asdict(c), f, indent=2)
    os.environ["XMIMIC_FAST_OPTS"] = "goaltab"
    os.environ["XMIMIC_BIN_SAMPLER"] = "icdf"
    jax.config.update("jax_compilation_cache_dir", str(Path("runs/.jax").resolve()))
    start = time.perf_counter()
    print(mx.device_info()["device_name"], "Metal + MLX", directory, flush=True)
    xm = FastXMimic(c, probes=False)
    try:
        loop(xm, directory, start)
    finally:
        xm.sim.nb_step.engine.close()


def loop(xm, directory, start):
    c = xm.cfg
    print(f"{len(xm.motion.names)} clips, {xm.motion.num_frames} frames, {c.num_envs} worlds", flush=True)
    const, init = xm.init(jax.random.PRNGKey(c.seed))
    learner = Learner(xm)
    pi, wm, critic, avg, op, ow, ov, stats = to_mlx(
        (init["pi"], init["wm"], init["critic"], init["avg"], init["opt_pi"], init["opt_wm"],
         init["opt_v"], init["critic_b"]["norm"]))
    key = init["key"]
    state = {k: init[k] for k in ("env", "obs_hist", "buf", "pi_b", "wm_b", "sim_steps")}
    policy = init["pi"]
    del init

    def collect(const, state, policy, key, steps):
        state, metrics = xm.collect(const, {**state, "pi": policy}, key, steps)
        del state["pi"]
        return state, metrics

    collect = jax.jit(collect, donate_argnums=(1,))
    draw = jax.jit(lambda motion, state, key: sample(xm, motion, state, key))
    key, kw = jax.random.split(key)
    state, _ = collect(const, state, policy, kw, jnp.int32(c.warmup_steps))
    jax.block_until_ready(state)
    rng = np.random.default_rng(c.seed)
    n = c.horizon * c.pi_batch
    print(f"Initial collection complete at {time.perf_counter() - start:.2f}s", flush=True)
    recent = []
    skipped = consecutive = 0
    with ThreadPoolExecutor(max_workers=1) as worker, (directory / "train.jsonl").open("w") as log:
        for it in range(1, c.iterations + 1):
            key, ks, kc = jax.random.split(key, 3)
            windows, batch, norms = to_mlx(draw(xm.motion, state, ks))
            pb = to_mlx(state["pi_b"])
            steps = int(it/c.utd) - int((it-1)/c.utd)
            future = worker.submit(collect, const, state, policy, kc, jnp.int32(steps))
            lr = float(xm.lr_at(jnp.float32(it-1)))
            pi_lr = lr * float(xm.pi_mult(it-1, c.lr_decay_by if it > c.lr_decay_by else -1))
            losses = []
            for i in range(c.wm_batches):
                wm, ow, loss, wgn = learner.fit(wm, ow, tuple(a[i] for a in windows), norms, mx.array(xm.wm_lr(lr)))
                losses.append(loss)
            next_pi, next_op, next_avg, gn, (loss, features, rewards, alive) = learner.improve(
                pi, op, avg, pb, wm, critic, stats, batch, norms, mx.array(pi_lr))
            perms = np.stack([rng.permutation(n) for _ in range(c.critic_epochs)]).astype(np.int32)
            rows = mx.array(perms.reshape(c.critic_epochs * c.critic_minibatches, -1))
            next_critic, next_ov, next_stats, v, vgn = learner.regress(
                critic, ov, stats, features, rewards, alive, rows, mx.array(xm.critic_lr(lr)))
            # A rare diverging imagined trajectory can poison both optimizers.
            # Commit them together only after their gradients and losses are finite.
            proposed = (next_pi, next_op, next_avg, next_critic, next_ov, next_stats)
            mx.eval(proposed, wm, ow, losses, wgn, gn, vgn, loss, v)
            state, metrics = future.result()
            row = dict(iteration=it, wall_time=time.perf_counter() - start, sim_steps=int(state["sim_steps"]),
                       r=float(metrics["r"])/steps, wm=float(mx.mean(mx.stack(losses))), wm_gn=float(wgn), pi_lr=pi_lr)
            if not np.isfinite(list(row.values())).all():
                raise FloatingPointError(row)
            update = dict(pi=float(loss), critic=float(v), gn=float(gn), critic_gn=float(vgn))
            if np.isfinite(list(update.values())).all():
                pi, op, avg, critic, ov, stats = proposed
                policy = tree_map(lambda a: jnp.asarray(np.asarray(a)), pi)
                row.update(update)
                consecutive = 0
            else:
                skipped += 1
                consecutive += 1
                print(f"Rejected nonfinite imagined update at {it}: {update}", flush=True)
                if consecutive >= 5:
                    raise FloatingPointError("Repeated nonfinite imagined updates")
            row["skipped"] = skipped
            print(json.dumps(row, allow_nan=False), file=log, flush=True)
            recent.append(row["r"])
            if "pi" in row and (it == 1 or it % c.log_every == 0 or it == c.iterations):
                print(f'{it:5d} {row["wall_time"]:7.2f}s steps={row["sim_steps"]} r={np.mean(recent):.4f} '
                      f'wm={row["wm"]:.4f} pi={row["pi"]:.4f} v={row["critic"]:.4f} gn={row["gn"]:.4f}', flush=True)
                recent.clear()
            if it % c.ckpt_every == 0 or it == c.iterations:
                if skipped == it:
                    raise FloatingPointError("No accepted policy updates")
                export_policy(str(directory / f"ckpt_{it:06d}.npz"), avg, dict(row, args=asdict(c)))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log-dir", default=time.strftime("runs/mac-%Y%m%d-%H%M%S"))
    p.add_argument("--robot", choices=("g1", "opensprite"), default="g1")
    p.add_argument("--motion-dir")
    p.add_argument("--seed", type=int, default=0)
    for name, default in dict(iters=1000, envs=1024, wm_batch=1024, pi_batch=512, horizon=32,
                              log_every=20, ckpt_every=100).items():
        p.add_argument("--" + name.replace("_", "-"), type=int, default=default)
    a = p.parse_args()
    if min(a.iters, a.envs, a.wm_batch, a.pi_batch, a.horizon, a.log_every, a.ckpt_every) < 1 or a.pi_batch*a.horizon % 4:
        p.error("Sizes must be positive and pi-batch times horizon divisible by four")
    sprite = a.robot == "opensprite"
    path = a.motion_dir or ("data/opensprite.npz" if sprite else "data/lafan1_g1")
    train(Config(robot=a.robot, log_dir=a.log_dir, motion_dir=path, seed=a.seed, iterations=a.iters, num_envs=a.envs,
                 wm_batch=a.wm_batch, pi_batch=a.pi_batch, horizon=a.horizon, log_every=a.log_every, ckpt_every=a.ckpt_every,
                 physics="metal", buffer_steps=256, warmup_steps=32, utd=.4, eprobe_share=0.,
                 wm_hidden="512,512,512", enc_hidden="512,256", dec_hidden="512,512,256",
                 wm_norm="rms", wm_lr_mult=2., critic_lr_mult=2., pi_sym=int(not sprite), wm_mirror=0. if sprite else .5, lr_decay_ret=5.,
                 lr_decay_by=700, lr_decay_len=200, fail_decay=.99, def_share=.8, soft_k=2.,
                 max_episode_steps=125, ep_long_share=.25, pi_ema=.99, hard_slots=.25, hard_pi_p=0.,
                 hard_follow=1., term_rot=1.5, pi_gclip=2., pi_gam=1.02, critic_epochs=2))


if __name__ == "__main__":
    main()
