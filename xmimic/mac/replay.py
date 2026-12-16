"""Compare a recorded reference and an independently simulated G1 policy at 25 fps."""

import argparse
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from tools.rollout_cpu import rollout
from ..evaluate import load_ckpt
from ..model import load_model


def render(rec, path, clip, iteration, start, robot):
    sprite = robot == "opensprite"
    label = "OpenSprite v5" if sprite else "G1"
    model, _ = load_model(robot=robot, visual=True)
    model.vis.quality.shadowsize = 2048
    model.vis.headlight.ambient[:] = .5
    model.vis.map.fogstart, model.vis.map.fogend = 2, 6
    model.vis.rgba.fog[:] = [.065, .115, .17, 1]
    data = mujoco.MjData(model)
    camera = mujoco.MjvCamera()
    camera.azimuth, camera.elevation, camera.distance = 145, -10, (1.72 if sprite else 2.65)
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=15)
    frames = []
    with mujoco.Renderer(model, height=440, width=432) as renderer:
        for i in range(0, len(rec["qpos"]) - 1, 2):
            frame = Image.new("RGB", (866, 500), "#101d2b")
            draw = ImageDraw.Draw(frame)
            draw.text((20, 18), "Reference", font=font, fill="#eef5fc")
            draw.text((410, 20), clip, anchor="ra", font=small, fill="#b2c6dc")
            draw.text((454, 18), f"XMimic   /   {label}   /   it. {iteration}", font=font, fill="#61e4cb")
            draw.text((846, 20), f"{start+i/50:.2f} s", anchor="ra", font=small, fill="#eef5fc")
            camera.lookat[:2] = rec["reference"][max(0, i-12):i+13, :2].mean(0)
            camera.lookat[2] = .49 if sprite else .76
            for left, key in ((0, "reference"), (434, "qpos")):
                data.qpos[:] = rec[key][i]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera=camera)
                renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
                frame.paste(Image.fromarray(renderer.render()), (left, 56))
            frames.append(frame)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=40, loop=0, quality=88)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--clip")
    p.add_argument("--start", type=float)
    p.add_argument("--seconds", type=float, default=8.)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    meta = load_ckpt(a.checkpoint)[2]
    robot = meta["args"].get("robot", "g1")
    if a.clip is None:
        a.clip = "disco_point" if robot == "opensprite" else "dance1_subject2"
    if a.start is None:
        a.start = 0. if robot == "opensprite" else 60.
    if a.seconds < .04 or a.start < 0:
        p.error("Specify a nonnegative start and at least 0.04 seconds")
    rec = rollout(a.checkpoint, a.clip, a.start, a.seconds, meta["args"]["motion_dir"], include_reference=True)
    if not np.all(np.diff(rec["f"]) == 1):
        p.error("Replay exceeds the available reference. Shorten the interval.")
    if not rec["alive"][-1]:
        raise RuntimeError(f"Tracking terminated at {np.argmin(rec['alive']) / 50:.2f}s into the replay")
    path = a.out or a.checkpoint.with_suffix(".webp")
    render(rec, path, a.clip, meta["iteration"], a.start, robot)
    print(f"Tracked {len(rec['qpos'])-1} control steps without a reset. Saved {path}")


if __name__ == "__main__":
    main()
