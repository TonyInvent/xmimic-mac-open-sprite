"""MLX implementation of XMimic's imagined reward, termination and critic features."""

import math

import mlx.core as mx
import numpy as np

from .. import mdp as task


def mv(r, v):
    return (r * v[..., None, :]).sum(-1)


def mm(a, b):
    return (a[..., :, :, None] * b[..., None, :, :]).sum(-2)


def yaw(r):
    x, y = r[..., 0, 0], r[..., 1, 0]
    scale = mx.rsqrt(x*x + y*y + 1e-9)
    c, s = x * scale, y * scale
    z = mx.zeros_like(c)
    return mx.stack([c, -s, z, s, c, z, z, z, mx.ones_like(c)], -1).reshape(*c.shape, 3, 3)


def orientation(a, b):
    return mx.arccos(mx.clip(((a*b).sum((-1, -2)) - 1) * .5, -1 + 1e-6, 1 - 1e-6)) ** 2


class Tracking:
    def __init__(self, mdp, cfg):
        self.cfg = cfg
        self.joints = mdp.J
        self.lo, self.hi = mx.array(mdp.soft_lo), mx.array(mdp.soft_hi)
        self.feet = mx.array(mdp.feet)
        self.kin = k = mdp.kin
        self.links = {}
        # Fold joint offsets into the three constant coefficients of Rodrigues' formula.
        for i in range(1, k.num_bodies):
            axis, r = k.axes[i], k.off_R[i]
            x, y, z = axis
            skew = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], np.float32)
            outer = r @ np.outer(axis, axis)
            self.links[i] = tuple(map(mx.array, (k.off_p[i], r @ axis, outer, r - outer, r @ skew)))

    def forward(self, p, r, v, w, q, qd):
        links = [(p, r, v, w)]
        co, si = mx.cos(q), mx.sin(q)
        for i, (off, axis, base, c, s) in self.links.items():
            j = self.kin.joint_idx[i]
            pp, rp, vp, wp = links[self.kin.parent[i]]
            dp = mv(rp, off)
            rotation = base + c * co[..., j, None, None] + s * si[..., j, None, None]
            a, b, d = (wp[..., n] for n in range(3))
            x, y, z = (dp[..., n] for n in range(3))
            cross = mx.stack((b*z - d*y, d*x - a*z, a*y - b*x), -1)
            links.append((pp + dp, mm(rp, rotation), vp + cross, wp + mv(rp, axis) * qd[..., j, None]))
        return tuple(mx.stack([links[i][k] for i in self.kin.tracked_idx], axis)
                     for k, axis in enumerate((-2, -3, -2, -2)))

    def __call__(self, states, actions, previous, ref, xi):
        # All states include the start for the critic. Reward starts after the first action.
        rp, rr, rq, rbp, rbr, rbv, rbw, contact = ref
        p, r = states[..., :3], states[..., 3:12].reshape(*states.shape[:-1], 3, 3)
        v, w = states[..., 12:15], states[..., 15:18]
        q, qd = states[..., 18:18+self.joints], states[..., 18+self.joints:]
        bp, br, bv, bw = self.forward(p, r, v, w, q, qd)
        rt = r.swapaxes(-1, -2)
        delta = yaw(mm(r, rr.swapaxes(-1, -2)))[..., None, :, :]
        anchor = mx.concatenate((p[..., :2], rp[..., 2:3]), -1)
        error = anchor[..., None, :] + mv(delta, rbp - rp[..., None, :]) - bp

        def track(e, std):
            return mx.exp(-e[1:] / std**2)

        def distance(e):
            return (e**2).sum(-1).mean(-1)

        reward = (track(distance(error), task.BODY_POS_STD)
                  + track(orientation(mm(delta, rbr), br).mean(-1), task.BODY_ORI_STD)
                  + track(distance(rbv - bv), task.BODY_LINVEL_STD)
                  + track(distance(rbw - bw), task.BODY_ANGVEL_STD)
                  + .5 * track(((rp - p)**2).sum(-1), task.ROOT_POS_STD)
                  + .5 * track(orientation(rr, r), task.ROOT_ORI_STD))
        reward += task.W_ACTION_RATE * ((actions - previous)**2).sum(-1)
        reward += task.W_JOINT_LIMIT * (mx.maximum(q[1:] - self.hi, 0) + mx.maximum(self.lo - q[1:], 0)).sum(-1)
        fz = mx.take(bp[1:], self.feet, axis=-2)[..., 2]
        slip = (mx.take(bv[1:], self.feet, axis=-2)[..., :2]**2).sum(-1)
        sim = mx.sigmoid((task.CONTACT_Z - fz) / .005)
        reward += self.cfg.contact_reward * (1 - (sim - contact[1:])**2 + contact[1:] * mx.exp(-slip / .09)).mean(-1)

        height = mx.abs(rp[..., 2] - p[..., 2])
        tilt = mx.abs(rr[..., 2, 2] - r[..., 2, 2])
        alive = (1 - mx.sigmoid((height - task.TERM_HEIGHT) / .02)) * (1 - mx.sigmoid((tilt - task.TERM_TILT) / .04))
        if self.cfg.term_rot:
            cosine = ((rr * r).sum((-1, -2)) - 1) * .5
            alive *= 1 - mx.sigmoid((math.cos(self.cfg.term_rot) - cosine) / .04)

        ht = yaw(r).swapaxes(-1, -2)
        flat = lambda x: x.reshape(*p.shape[:-1], -1)
        features = mx.concatenate((p[..., 2:3], flat(mm(ht, r)[..., :2]), mv(rt, v), mv(rt, w), q, qd, rq - q,
                                   flat(mv(ht[..., None, :, :], error)), mv(ht, rp - p), flat(mm(rt, rr)[..., :2]),
                                   mx.broadcast_to(xi, (*p.shape[:-1], xi.shape[-1]))), -1)
        return reward * task.CONTROL_DT, alive[1:], features
