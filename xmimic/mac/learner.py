"""MLX world model, differentiable policy rollouts and MuonAdam updates."""

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten, tree_map

from .. import optim
from .step import make_step
from .task import Tracking


def elu(x):
    # Mask before exponentiation as in jax.nn.elu. In the reverse pass an
    # unused exp(large positive) branch would otherwise multiply inf by zero.
    return mx.where(x > 0, x, mx.exp(mx.where(x > 0, 0., x)) - 1)


def mlp(layers, x, policy=False):
    for i, layer in enumerate(layers):
        x = (x.astype(mx.bfloat16) @ layer["w"].astype(mx.bfloat16)).astype(mx.float32) + layer["b"]
        if i == len(layers) - 1:
            return x
        if "rms_g" in layer:
            x = mx.fast.rms_norm(x, layer["rms_g"], 1e-6 if policy else 1e-5)
        x = elu(x) if policy else nn.silu(x)


def state_error(pred, truth):
    """Express displacement and velocity errors in the true heading and pelvis frames."""
    shape = truth.shape[:-1] + (3, 3)
    r = truth[..., 3:12].reshape(shape)
    diff = pred - truth
    x, y = r[..., 0, 0], r[..., 1, 0]
    length = mx.sqrt(x*x + y*y + 1e-9)
    dx, dy = diff[..., 0], diff[..., 1]
    dp = mx.stack(((x*dx + y*dy)/length, (x*dy - y*dx)/length, diff[..., 2]), -1)
    dv = (diff[..., 12:18].reshape(*shape[:-2], 2, 3) @ r).reshape(diff[..., 12:18].shape)
    rel = r.swapaxes(-1, -2) @ pred[..., 3:12].reshape(shape)
    skew = rel - rel.swapaxes(-1, -2)
    v = mx.stack((skew[..., 2, 1], skew[..., 0, 2], skew[..., 1, 0]), -1) * 0.5
    sin = mx.sqrt(mx.sum(v*v, axis=-1) + 1e-12)
    cos = (rel[..., 0, 0] + rel[..., 1, 1] + rel[..., 2, 2] - 1) * 0.5
    rot = v * (mx.arctan2(sin, cos) / sin)[..., None]
    return mx.concatenate((dp, rot, dv, diff[..., 18:]), -1)


def newton_schulz(g):
    a, b, c = optim.NS_COEFFS
    tall = g.shape[0] > g.shape[1]
    x = ((g.T if tall else g) / mx.maximum(mx.linalg.norm(g), 1e-7)).astype(mx.bfloat16)
    for _ in range(5):
        gram = x @ x.T
        x = a * x + (b * gram + c * (gram @ gram)) @ x
    return (x.T if tall else x).astype(mx.float32)


def update(params, grads, opt, mask, lr, *, policy=False):
    norm = mx.sqrt(sum(mx.sum(g*g) for _, g in tree_flatten(grads)))
    clip = mx.minimum(1., 1. / (norm + 1e-6))
    t = opt["t"] + 1
    beta2 = .95 if policy else .999
    rate = lr / (1 - .9**t)
    correction = mx.sqrt(1 - beta2**t)
    result, leaves = {}, {}
    for name, layers in params.items():
        result[name], leaves[name] = [], []
        for i, layer in enumerate(layers):
            new, leaf = {}, {}
            for k, w in layer.items():
                g, old = grads[name][i][k] * clip, opt["leaves"][name][i][k]
                if policy:
                    g = mx.clip(g, -.1, .1)
                if mask[name][i][k]:
                    buf = .95 * old["buf"] + .05 * g
                    step = newton_schulz(g + .95 * (buf - g))
                    new[k] = w - lr * (.2 * max(w.shape)**.5) * step
                    leaf[k] = {"buf": buf}
                else:
                    m = .9 * old["m"] + .1 * g
                    v = beta2 * old["v"] + (1 - beta2) * g * g
                    new[k] = w - rate * m / (mx.sqrt(v) / correction + 1e-8)
                    leaf[k] = {"m": m, "v": v}
            result[name].append(new)
            leaves[name].append(leaf)
    return result, {"leaves": leaves, "t": t}, norm


def clip_carry(k):
    @mx.custom_function
    def identity(*args):
        return args

    @identity.vjp
    def backward(primals, gradients, outputs):
        n = mx.sqrt(sum((g*g).sum(-1) for g in gradients))
        gain = mx.minimum(1., k * mx.median(n) / (n + 1e-30))
        return tuple(g * gain[:, None] for g in gradients)

    return identity


def normalize(x, stats):
    return (x - stats["mean"]) * mx.rsqrt(stats["var"] + 1e-4)


def project(grads, maps):
    for name, layers in grads.items():
        for i, layer in enumerate(layers):
            (p, s), (q, t) = maps[name][i:i+2]
            w, b = layer["w"], layer["b"]
            layer["w"] = .5 * (w + mx.take(mx.take(w, p, 0), q, 1) * s[:, None] * t)
            layer["b"] = .5 * (b + b[q] * t)
    return grads


class Learner:
    def __init__(self, xm):
        self.xm, self.c = xm, xm.cfg
        self.task = Tracking(xm.mdp, xm.cfg)
        self.step = make_step(xm.J, xm.meta.get("decimation", 4))
        self.clip = clip_carry(self.c.pi_gclip)
        self.maps = tree_map(mx.array, xm.sym["pi"]) if self.c.pi_sym else None
        self.fit = mx.compile(self._fit)
        self.improve = mx.compile(self._improve)
        self.regress = mx.compile(self._regress)

    def wm_loss(self, wm, batch, norms):
        x, ft, inputs, truth, mask = batch
        b = x.shape[0]
        a, rr, nz = mx.zeros((b, self.xm.J)), mx.zeros((b, 9)), mx.zeros((b, self.xm.obs_dim))
        predicted = []
        for i in range(self.c.wm_window):
            y = mlp(wm["net"], mx.concatenate((ft, inputs[i]), -1))
            x, _, ft = self.step(x, y, a, rr, nz, a, norms[0])
            predicted.append(x)
        error = state_error(mx.stack(predicted, 1), truth) / norms[1]
        return (mx.mean(error**2, -1) * mask).sum(1).mean()

    def _fit(self, wm, opt, batch, norms, lr):
        loss, grad = mx.value_and_grad(self.wm_loss)(wm, batch, norms)
        wm, opt, gn = update(wm, grad, opt, self.xm.wm_mask, lr)
        return wm, opt, loss / self.c.wm_window, gn

    def imagine(self, pi, wm, critic, stats, batch, norms):
        x, ft, prev, xi, dq, history, goal, encoded_input, skip, noise, ref = batch
        constants, _, mu, sigma = norms
        c = self.c
        z = mx.tanh(mlp(pi["enc"], encoded_input, True))
        states, actions, previous = [x], [], []
        last = prev
        for i in range(c.horizon):
            a = mlp(pi["dec"], mx.concatenate((z[i], history), -1), True) + skip[i]
            # Match collect_step's action range. The autoregressive history can
            # otherwise amplify a bad prediction even after soft termination.
            a = mx.clip(a, -20., 20.)
            tail = (mx.concatenate((a, xi), -1) - mu) / sigma
            y = mlp(wm["net"], mx.concatenate((ft, tail), -1))
            x, obs, ft = self.step(x, y, a, ref[1][i+1].reshape(-1, 9), noise[i], dq, constants)
            states.append(x)
            actions.append(a)
            previous.append(last)
            history = mx.concatenate((history[:, self.xm.obs_dim:], obs), -1)
            x, ft, history, last = self.clip(x, ft, history, a)
        reward, alive, features = self.task(mx.stack(states), mx.stack(actions), mx.stack(previous), ref, xi)
        features = mx.concatenate((features, goal), -1)
        value = mlp(critic["net"], normalize(features[-1], stats), True)[:, 0]
        # Reverse recurrence avoids differentiating through a cumulative product at zero.
        total = c.gamma**c.horizon * value
        for i in reversed(range(c.horizon)):
            total = c.pi_gam**i * reward[i] + alive[i] * total
        return -total.mean(), features, reward, alive

    def _improve(self, pi, opt, avg, pb, wm, critic, stats, batch, norms, lr):
        out, grad = mx.value_and_grad(self.imagine)(pi, wm, critic, stats, batch, norms)
        if self.maps is not None:
            grad = project(grad, self.maps)
        pi, opt, gn = update(pi, grad, opt, self.xm.pi_mask, lr, policy=True)
        decay = mx.where(opt["t"] == 1, 0., self.c.pi_ema)
        avg = tree_map(lambda a, p: a + (1 - decay) * (p - a), avg, (pi, pb))
        return pi, opt, avg, gn, out

    def _regress(self, critic, opt, stats, features, reward, alive, perms, lr):
        c = self.c
        count = stats["count"]
        n = features.shape[0] * features.shape[1]
        delta = features.mean((0, 1)) - stats["mean"]
        mean = stats["mean"] + delta * n / (count + n)
        var = (stats["var"] * count + features.var((0, 1)) * n + delta**2 * count*n / (count+n)) / (count+n)
        stats = tree_map(lambda a, b: mx.where(count < 2e8, a, b),
                         {"mean": mean, "var": var, "count": count+n}, stats)
        x = normalize(features, stats)
        values = mlp(critic["net"], x, True)[..., 0]
        target = values[-1]
        targets = []
        for i in reversed(range(c.horizon)):
            target = reward[i] + c.gamma * alive[i] * ((1 - c.lam) * values[i+1] + c.lam * target)
            targets.append(target)
        y = mx.stack(targets[::-1]).reshape(-1)
        x = x[:-1].reshape(-1, x.shape[-1])

        def mse(params, rows):
            return ((mlp(params["net"], x[rows], True)[:, 0] - y[rows])**2).mean()

        for i in range(perms.shape[0]):
            loss, grad = mx.value_and_grad(mse)(critic, perms[i])
            critic, opt, gn = update(critic, grad, opt, self.xm.critic_mask, lr)
        return critic, opt, stats, loss, gn
