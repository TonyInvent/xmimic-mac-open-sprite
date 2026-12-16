"""Sample upstream replay and prepare contiguous arrays for the MLX learner."""

import jax
import jax.numpy as jnp

from .. import fast_nets as fn, nets
from ..mdp import invariant_features, unflatten_state


def sample(xm, motion, state, key):
    c, buf = xm.cfg, state["buf"]
    wb, pb = state["wm_b"], state["pi_b"]
    x, y, o = wb["in_norm"], wb["out_norm"], pb["obs_norm"]
    nf = 13 + 2 * xm.J
    im, std = x["mean"], nets.rn_std(x)
    constants = fn.step_consts(nets.rn_std(y, 1e-4), y["mean"], xm.mdp.default_q, o["mean"], nets.rn_std(o), im, std)
    scale = jnp.maximum(nets.rn_std(wb["inc_norm"], 1e-4), xm.err_floor)
    fw = xm._follow_w(state["env"]) if c.hard_follow else None

    def initial(raw):
        s = unflatten_state(raw)
        return fn.pack_state(s), (invariant_features(s) - im[:nf]) / std[:nf]

    def window(k):
        w = xm.sample_wm_batch(buf, k, fw)
        tail = jnp.concatenate((w["a"], xm.layout.normalize(w["xi"])), -1)
        inputs = ((tail - im[nf:]) / std[nf:]).swapaxes(0, 1)
        return (*initial(w["s"][:, 0]), inputs, fn.pack_state(unflatten_state(w["s1"])), w["mask"])

    kw, kp, kn = jax.random.split(key, 3)
    windows = jax.vmap(window)(jax.random.split(kw, c.wm_batches))
    start, history = xm.sample_policy_batch({"motion": motion}, buf, kp)
    f = start["f"][None] + jnp.arange(c.horizon + 1)[:, None]
    f = jnp.minimum(f, motion.clip_end[motion.clip_id[start["f"]]])
    ref = tuple(a[f] for a in (motion.root_p, motion.root_R, motion.q, motion.body_p, motion.body_R,
                               motion.body_v, motion.body_w, motion.ref_contact))
    goal = motion.goal(f, c.goal_frames)
    off, q0, alpha = xm.ref
    skip = (goal[:-1, :, off:off + xm.J] - q0) / alpha
    noise = xm._noise(jax.random.split(kn, c.horizon), c.pi_batch)
    batch = (*initial(start["s"]), start["a_prev"], xm.layout.normalize(start["xi"]), start["xi"][:, xm.layout.joint_offset],
             nets.rn_apply(o, history).reshape(c.pi_batch, -1), goal, nets.rn_apply(pb["goal_norm"], goal[:-1]),
             skip, noise, ref)
    return windows, batch, (constants, scale, im[nf:], std[nf:])
