"""Cuts the shareable clip from the stacked show: a moving divider, short captions, half speed right after the sun goes."""
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rtgi.living_room import SHOW, SHOW_SECONDS, show_step

FPS, W, H = 60, 1920, 1080
FONT = sys.argv[1]
SLOW = (3.4, 5.2)  # seconds of the show played at half speed
SPOT_YELLOW = (242, 183, 5)


def font(size, weight):
    face = ImageFont.truetype(FONT, size)
    face.set_variation_by_axes([weight])
    return face


def split_at(t):
    """Divider position: centred for the first switch, then slow sweeps."""
    return 0.5 if t < 6.5 else 0.5 + 0.28 * np.sin((t - 6.5) * 2 * np.pi / 7.5)


def overlay(lines):
    layer = Image.new("RGBA", (W, H))
    pen = ImageDraw.Draw(layer)
    for text, x, y, face, anchor in lines:
        pen.text((x + 2, y + 3), text, font=face, anchor=anchor, fill=(0, 0, 0, 150))
        pen.text((x, y), text, font=face, anchor=anchor, fill=(255, 255, 255, 255))
    return layer


def main():
    big, small = font(92, 700), font(38, 500)
    labels = [("Standard light cache", 60, 60, small, "la"), ("One memory per lamp", W - 60, 60, small, "ra")]
    source = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(ROOT / "outputs/show/show.mp4"), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    target = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                               "-c:v", "libx264", "-crf", "17", "-preset", "fast", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(ROOT / "outputs/light_memory.mp4")], stdin=subprocess.PIPE)
    cache = {}
    for i in range(int(SHOW_SECONDS * FPS)):
        raw = source.stdout.read(W * H * 2 * 3)
        if len(raw) < W * H * 6:
            break
        both, t = np.frombuffer(raw, np.uint8).reshape(2 * H, W, 3), i / FPS
        slow = SLOW[0] <= t < SLOW[1]
        caption = "Light adds up." if t >= SHOW_SECONDS - 1.9 else show_step(t)[4]
        note = "Half speed" if slow else "For about 8% more GPU time" if t >= SHOW_SECONDS - 1.9 else ""
        if (caption, note) not in cache:
            cache[caption, note] = overlay(labels + [(caption, 60, H - 70, big, "ls"), (note, W - 60, H - 70, small, "rs")])
        cut = int(split_at(t) * W)
        frame = both[H:].copy()
        frame[:, :cut] = both[:H, :cut]
        frame[:, max(cut - 2, 0):cut + 2] = SPOT_YELLOW
        shade = np.ones((H, 1, 1), np.float32)
        shade[-260:, 0, 0] = np.linspace(1, 0.45, 260)
        image = Image.fromarray((frame * shade).astype(np.uint8))
        image.paste(cache[caption, note], (0, 0), cache[caption, note])
        for _ in range(2 if slow else 1):
            target.stdin.write(image.tobytes())
    target.stdin.close()
    target.wait()


if __name__ == "__main__":
    main()
