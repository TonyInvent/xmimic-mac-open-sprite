"""Render simulated OpenSprite motion with an original 100 BPM beat."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.io.wavfile import write

from .groove import BEATS, BPM, FPS, OUT, TICKS
from .opensprite import model

SIZE = 960


def frames(kind):
    q = np.load(OUT / "rollouts.npz")[kind]
    m, _ = model(visual=True)
    m.vis.global_.offwidth = m.vis.global_.offheight = SIZE
    m.vis.quality.shadowsize = 2048
    m.vis.headlight.ambient[:] = .37
    m.vis.map.fogstart, m.vis.map.fogend = 1.6, 6
    m.vis.rgba.fog[:] = [.055, .095, .165, 1]
    d = mujoco.MjData(m)
    cam = mujoco.MjvCamera()
    cam.elevation, cam.distance = -7, 1.77
    cam.lookat[:] = [.035, 0, .69 if kind == "demo" else .55]
    label = "Fixed pelvis" if kind == "demo" else "Floor"
    face = "/System/Library/Fonts/Avenir Next.ttc"
    title = ImageFont.truetype(face, 37, index=0)
    font = ImageFont.truetype(face, 20, index=2)
    mint = "#61f2ca"
    with mujoco.Renderer(m, height=SIZE, width=SIZE) as renderer:
        for i in range(TICKS):
            cam.azimuth = 180 - 40*np.cos(i/TICKS*np.pi)
            d.qpos[:] = q[i]
            mujoco.mj_forward(m, d)
            renderer.update_scene(d, camera=cam)
            renderer.scene.flags[mujoco.mjtRndFlag.mjRND_FOG] = 1
            frame = Image.fromarray(renderer.render())
            draw = ImageDraw.Draw(frame)
            draw.text((36, 26), "Pocket Funk", font=title, fill="white")
            draw.text((38, 80), f"OpenSprite v5   /   {label} simulation", font=font, fill=mint)
            draw.text((SIZE-36, 37), f"{BPM} BPM", anchor="ra", font=font, fill="white")
            beat = i*BEATS/TICKS
            for j in range(4):
                x = SIZE-120+j*26
                r = 6 + 4*(1-beat%1)**3 if int(beat)%4 == j else 5
                draw.ellipse((x-r,85-r,x+r,85+r), fill=mint if int(beat)%4 == j else "#637e91")
            yield frame


def soundtrack(path):
    """Synthesize bass, keys, kick, claps and hats on a sixteenth-note grid."""
    sr = 48000
    mix = np.zeros(round(sr*TICKS/FPS))
    rng = np.random.default_rng(49)

    def hit(step, sound, gain):
        start = round(step*sr*15/BPM)
        segment = mix[start:start+len(sound)]
        segment += gain*sound[:len(segment)]

    def note(step, pitch, duration, gain, bass=False):
        t = np.arange(round(sr*duration))/sr
        a = 2*np.pi*440*2**((pitch-69)/12)*t
        tone = np.sin(a) + .37*np.sin(2*a) + .22*np.sin(3*a) if bass else np.sin(a + 1.7*np.exp(-18*t)*np.sin(3*a))
        env = np.minimum(1, t*220)*np.minimum(1, (duration-t)*45)*np.exp(-t*(4 if bass else 7))
        hit(step, tone*env, gain)

    t = np.arange(round(.34*sr))/sr
    kick = np.sin(2*np.pi*(51*t + 3.4*(1-np.exp(-34*t))))*np.exp(-14*t)
    for bar, (root, chord) in enumerate([(38, [60, 64, 65, 69]), (43, [59, 62, 65, 69]),
                                         (36, [59, 62, 64, 67]), (33, [58, 61, 64, 67])]*2):
        base = bar*16
        for j in (0, 6, 8, 11) if bar != 7 else (0, 6, 8, 12):
            hit(base+j, kick, .95)
        for j in (4, 12):
            clap = sum(np.where(t > dt, np.exp(-26*(t-dt)), 0) for dt in (0, .011, .024))
            hit(base+j, .13*clap*rng.normal(size=t.size) + .4*np.sin(1170*t)*np.exp(-32*t), .75)
        for j in range(16):
            hat = np.diff(rng.normal(size=t.size+1))*np.exp(-t*(19 if j == 14 else 76))
            hit(base+j, hat, [.055, .012, .09, .025][j%4])
        for j, semitones, length in [(0,0,.37), (3,12,.10), (6,7,.19), (8,0,.31), (11,12,.11), (14,7,.18)]:
            if bar < 7 or j < 12:
                note(base+j, root+semitones, length, .48, bass=True)
        for j in (2, 7, 10) if bar%2 == 0 else (2, 6, 11):
            for n in chord:
                note(base+j, n, .24, .13)
        if bar in (1, 3, 5, 6):
            for j, n in zip([12, 14, 15], [chord[-1], chord[-2], chord[1]]):
                note(base+j, n+12, .15, .16)
    note(124, 38, .56, .46, bass=True)
    for n in [57, 60, 64, 65, 69]:
        note(124, n, .55, .16)
    mix[-sr//3:] *= np.linspace(1., 0., sr//3)
    write(path, sr, (.86*np.tanh(mix)*32767).astype(np.int16))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ffmpeg", default=os.environ.get("FFMPEG", "ffmpeg"))
    p.add_argument("--include-mounted", action="store_true", help="Also render the fixed-pelvis comparison")
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        wav = Path(tmp)/"beat.wav"
        soundtrack(wav)
        for kind in (("floor", "demo") if args.include_mounted else ("floor",)):
            dest = OUT / f"pocket-funk-{kind}.mp4"
            cmd = [args.ffmpeg, "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", f"{SIZE}x{SIZE}", "-r", str(FPS), "-i", "-", "-i", str(wav),
                   "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "fast", "-crf", "17",
                   "-movflags", "+faststart", "-c:a", "aac", "-b:a", "160k", str(dest)]
            with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
                for frame in frames(kind):
                    encoder.stdin.write(frame.tobytes())
            if encoder.returncode:
                raise subprocess.CalledProcessError(encoder.returncode, cmd)
            print(dest, flush=True)
            if kind == "floor":
                subprocess.run([args.ffmpeg, "-loglevel", "error", "-y", "-i", str(dest), "-an",
                                "-vf", "fps=15,scale=500:500:flags=lanczos", "-c:v", "libwebp_anim",
                                "-quality", "79", "-loop", "0", str(OUT/"floor-preview.webp")], check=True)


if __name__ == "__main__":
    main()
