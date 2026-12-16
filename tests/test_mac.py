"""Apple silicon parity tests against upstream XMimic."""

import sys

import jax
import jax.numpy as jnp
import numpy as np
import pytest

if sys.platform != "darwin":
    pytest.skip("Requires Apple Metal", allow_module_level=True)

import mlx.core as mx

from xmimic import fast_nets as fn
from xmimic.mac.step import make_step


@pytest.mark.parametrize("j,substeps", [(29, 4), (31, 10)])
def test_metal_step_and_reverse(j, substeps):
    rng = np.random.default_rng(7)
    n = 67

    def random(d):
        return rng.normal(size=(n, d)).astype(np.float32) * .1

    nx, ny, no, nf = 18 + 2*j, 12 + 2*j, 12 + 3*j, 13 + 2*j
    x = random(nx)
    x[:, 3:12] = np.eye(3).reshape(-1)
    args = [x, random(ny), random(j), random(9), random(no), random(j), np.ones(2*(ny+no+nf)+j, np.float32)]
    cot = [random(d) for d in (nx, no, nf)]
    def reference(*xs):
        return fn.step_glue_jax(*xs, drift=(substeps+1)/(2*substeps))

    expected, back = jax.vjp(reference, *map(jnp.asarray, args))
    grads = back(tuple(map(jnp.asarray, cot)))
    outputs, actual = mx.vjp(make_step(j, substeps), list(map(mx.array, args)), list(map(mx.array, cot)))
    for a, b in zip([*outputs, *actual[:3]], [*expected, *grads[:3]], strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=2e-4, atol=1e-5)


def test_tracking_against_jax():
    from types import SimpleNamespace

    from xmimic.config import Config
    from xmimic.kin import Kinematics
    from xmimic.mac.task import Tracking
    from xmimic.mac.train import to_mlx
    from xmimic.mdp import MDP
    from xmimic.model import load_meta
    from xmimic.rot import so3_exp

    meta = load_meta()
    kin = Kinematics(meta)
    mdp = MDP(kin, meta["default_joint_pos"], [3, 6], 33)
    c = Config(term_rot=1.5)
    rng = np.random.default_rng(1)

    def sample(d):
        return jnp.array(rng.normal(size=(12, d)) * .25, jnp.float32)

    state = (sample(3), so3_exp(sample(3)), sample(3), sample(3), sample(29), sample(29))
    target = tuple(x + .05 * rng.normal(size=x.shape).astype(np.float32) for x in state)
    bp, br, bv, bw = kin.forward(*target)
    ref = SimpleNamespace(root_p=target[0], root_R=target[1], q=target[4], body_p=bp, body_R=br,
                          body_v=bv, body_w=bw, ref_contact=jnp.ones((12, 2)))
    f = jnp.arange(12)
    a, prev, xi = sample(29), sample(29), sample(33)[:3]
    reward = mdp.reward(ref, state, f, a, prev, c.contact_reward)
    alive = 1 - mdp.soft_termination(ref, state, f, rot=c.term_rot)
    features = mdp.critic_features(ref, state, f, jnp.tile(xi, (4, 1)))

    def rows(x):
        return x.reshape(4, 3, *x.shape[1:])

    batch = to_mlx((rows(fn.pack_state(state)), rows(a)[1:], rows(prev)[1:],
                    tuple(rows(x) for x in vars(ref).values()), xi))
    actual = Tracking(mdp, c)(*batch)
    for x, y in zip(actual, (rows(reward)[1:], rows(alive)[1:], rows(features)), strict=True):
        np.testing.assert_allclose(np.asarray(x), np.asarray(y), rtol=1e-4, atol=2e-6)


def test_metal_physics_against_mujoco():
    from xmimic.mac.evaluation import CpuStep
    from xmimic.model import load_model
    from xmimic.sim import Sim

    model, meta = load_model()
    n = 32
    sim = Sim(model, meta, n, None, eval_mode=True, physics="metal")
    q = np.tile(model.qpos0.astype(np.float32), (n, 1))
    q[:, 2] = np.linspace(.75, .85, n)
    q[:, sim.qadr] = sim.default_q
    v = np.zeros((n, model.nv), np.float32)
    ctrl = np.zeros((n, model.nu), np.float32)
    ctrl[:, sim.act] = sim.default_q
    try:
        ref = CpuStep(model, n).advance(q, v, v, ctrl)
        actual = sim.nb_step(q, v, v, ctrl, np.ones(n, np.float32), np.zeros((n, 3), np.float32),
                             iterations=100, substeps=4)
        for x, y in zip(actual[:2], ref[:2], strict=True):
            np.testing.assert_allclose(np.asarray(x), y, rtol=1e-3, atol=2e-3)
    finally:
        sim.nb_step.engine.close()


def test_learner_on_upstream_replay():
    import harness
    from xmimic import sym
    from xmimic.algorithm import XMimic
    from xmimic.config import Config
    from xmimic.fast import FastXMimic
    from xmimic.mac.data import sample
    from xmimic.mac.learner import Learner
    from xmimic.mac.train import to_mlx

    c = Config(**harness.SMALL, horizon=4, wm_norm="rms", pi_gam=1.02, pi_gclip=2., term_rot=1.5)
    xm = harness.build(FastXMimic, c)
    xm.sym = sym.build(xm)
    const, state = harness.make_state(xm)
    # Use the normal output gain so both implementations stay inside the action range.
    state["pi"]["dec"][-1]["w"] /= 30
    learner = Learner(xm)
    key = jax.random.PRNGKey(13)
    kw, kp, kn = jax.random.split(key, 3)
    windows, batch, norms = to_mlx(sample(xm, xm.motion, state, key))
    window = xm.sample_wm_batch(state["buf"], jax.random.split(kw, c.wm_batches)[0])
    wm_loss, _ = XMimic.wm_loss(xm, state["wm"], state["wm_b"], window)
    args = [state[k] for k in ("pi", "pi_b", "wm", "wm_b", "critic", "critic_b")]
    start, history = xm.sample_policy_batch(const, state["buf"], kp)
    expected, aux = xm.imagine(*args, xm.motion, start, history, jax.random.split(kn, c.horizon))
    pi, _, wm, _, critic, stats = to_mlx(args)
    actual = learner.wm_loss(wm, tuple(w[0] for w in windows), norms)
    loss, _, rewards, alive = learner.imagine(pi, wm, critic, stats["norm"], batch, norms)
    np.testing.assert_allclose(float(actual), float(wm_loss), rtol=.005)
    np.testing.assert_allclose(float(loss), float(expected), atol=.002, rtol=.005)
    np.testing.assert_allclose(np.asarray(rewards), np.asarray(aux["r"]), atol=.001)
    np.testing.assert_allclose(np.asarray(alive), 1 - np.asarray(aux["d"]), atol=.002)


def test_elu_reverse_at_large_activations():
    from xmimic.mac.learner import elu

    values = np.array([-150., -1., 0., 1., 150.], np.float32)
    grad = mx.compile(mx.grad(lambda x: elu(x).sum()))(mx.array(values))
    expected = jax.grad(lambda x: jax.nn.elu(x).sum())(jnp.asarray(values))
    np.testing.assert_allclose(np.asarray(grad), np.asarray(expected), atol=1e-6)
