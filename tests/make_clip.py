"""Task-8 sound-off readable clip and thread assets.

The clip is generated deterministically from experiment outputs. It is deliberately text-forward:
no voice-over or external video assets are required.
"""

import sys, os, json, csv, math, subprocess, argparse
from pathlib import Path

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter

W, H, FPS, DURATION = 1920, 1080, 24, 54.0
OUT = R / "outputs/clip.mp4"
PREVIEW = R / "outputs/clip_preview.jpg"
FONT_DIR = Path("/usr/share/fonts/truetype/dejavu")
FONT = str(FONT_DIR / "DejaVuSans.ttf")
BOLD = str(FONT_DIR / "DejaVuSans-Bold.ttf")

BG = (9, 13, 27)
PANEL = (18, 25, 45)
PANEL2 = (25, 34, 58)
WHITE = (239, 244, 255)
MUTED = (169, 180, 202)
CYAN = (70, 205, 255)
GREEN = (78, 220, 140)
ORANGE = (255, 177, 66)
RED = (255, 91, 91)
BLUE = (105, 145, 255)
PURPLE = (184, 128, 255)

_fonts = {}


def font(size, bold=False):
    key = (size, bold)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(BOLD if bold else FONT, size)
    return _fonts[key]


def ease(x):
    x = max(0.0, min(1.0, x))
    return x * x * (3 - 2 * x)


def wrap_text(draw, text, fnt, width):
    lines = []
    for para in text.split("\n"):
        words = para.split()
        cur = ""
        for word in words:
            trial = word if not cur else cur + " " + word
            if draw.textbbox((0, 0), trial, font=fnt)[2] <= width:
                cur = trial
            else:
                if cur:
                    lines.append(cur)
                cur = word
        lines.append(cur)
    return lines


def text(draw, xy, s, size=32, color=WHITE, bold=False, width=None, line_gap=8, anchor=None):
    fnt = font(size, bold)
    if width is None:
        draw.text(xy, s, font=fnt, fill=color, anchor=anchor)
        return draw.textbbox(xy, s, font=fnt, anchor=anchor)
    lines = wrap_text(draw, s, fnt, width)
    x, y = xy
    for line in lines:
        draw.text((x, y), line, font=fnt, fill=color)
        y += size + line_gap
    return y


def panel(draw, box, fill=PANEL, outline=(58, 72, 104), radius=22, width=2):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def chip(draw, xy, s, color=CYAN, size=22):
    x, y = xy
    fnt = font(size, True)
    bb = draw.textbbox((0, 0), s, font=fnt)
    w = bb[2] + 28
    h = bb[3] + 14
    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius=h // 2, fill=(color[0] // 5, color[1] // 5, color[2] // 5), outline=color, width=2
    )
    draw.text((x + 14, y + 6), s, font=fnt, fill=color)
    return w, h


def fit_image(img, box, cover=True):
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    iw, ih = img.size
    scale = max(bw / iw, bh / ih) if cover else min(bw / iw, bh / ih)
    nw, nh = max(1, int(iw * scale)), max(1, int(ih * scale))
    im = img.resize((nw, nh), Image.Resampling.LANCZOS)
    if cover:
        left = (nw - bw) // 2
        top = (nh - bh) // 2
        im = im.crop((left, top, left + bw, top + bh))
    out = Image.new("RGB", (bw, bh), BG)
    out.paste(im, ((bw - im.width) // 2, (bh - im.height) // 2))
    return out


def paste_box(base, img, box, border=(80, 95, 130), radius=18, cover=True):
    x0, y0, x1, y1 = map(int, box)
    im = fit_image(img, (0, 0, x1 - x0, y1 - y0), cover=cover)
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width, im.height), radius=radius, fill=255)
    base.paste(im, (x0, y0), mask)
    ImageDraw.Draw(base).rounded_rectangle((x0, y0, x1, y1), radius=radius, outline=border, width=2)


def load_episode(method, fleet_seed=7501, world=64):
    z = np.load(R / f"outputs/robot_data/{method}_{fleet_seed}.npz")
    arr = z["x"][world].copy()
    z.close()
    return arr


def load_assets():
    assets = {}
    for m in ("direct", "pt1", "sharc", "memory"):
        assets[m] = load_episode(m)
    assets["corner"] = Image.open(R / "outputs/corner_go_no_go.png").convert("RGB")
    return assets


def reset_rows():
    rows = list(csv.DictReader(open(R / "outputs/reset_verdict.csv")))
    return rows


def aggregate_reset(budget="12.0"):
    rows = reset_rows()
    out = {}
    for frame in (1, 2, 4, 8, 16, 32):
        out[frame] = {}
        for method in ("memory", "state", "sharc"):
            vals = [float(r[method]) for r in rows if r["budget_ms"] == budget and int(r["frame"]) == frame]
            out[frame][method] = float(np.mean(vals))
    return out


def make_reset_chart(path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    agg = aggregate_reset("12.0")
    frames = sorted(agg)
    series = {
        "state + memory": ([f for f in frames], [agg[f]["memory"] for f in frames], "#4edc8c"),
        "state network": ([f for f in frames], [agg[f]["state"] for f in frames], "#ffb142"),
        "tuned SHaRC": ([f for f in frames], [agg[f]["sharc"] for f in frames], "#46cdff"),
    }
    plt.figure(figsize=(10.5, 5.5), dpi=180)
    fig = plt.gcf()
    fig.patch.set_facecolor("#121a2e")
    ax = plt.gca()
    ax.set_facecolor("#121a2e")
    for name, (x, y, c) in series.items():
        ax.plot(x, y, marker="o", lw=3.2, ms=7, label=name, color=c)
    ax.set_xscale("log", base=2)
    ax.set_xticks(frames, [str(x) for x in frames])
    ax.set_ylim(0, 0.19)
    ax.grid(True, alpha=0.18, color="white")
    ax.tick_params(colors="#c8d2e8", labelsize=12)
    for spine in ax.spines.values():
        spine.set_color("#52617e")
    ax.set_xlabel("frames since reset", color="#e8eefb", fontsize=14)
    ax.set_ylabel("bounced-light error", color="#e8eefb", fontsize=14)
    ax.set_title("12 ms/frame budget — lower is better", color="white", fontsize=17, pad=12)
    ax.set_xlim(1, 45)
    label_y = {"state + memory": 0.010, "state network": 0.030, "tuned SHaRC": 0.050}
    for name, (x, y, c) in series.items():
        ax.text(33.2, label_y[name], name.replace(" + ", "+\n"), color=c, fontsize=11, va="center", clip_on=False)
    ax.annotate(
        "frame 32\nmemory 0.017\nstate 0.027\nSHaRC 0.050",
        xy=(32, agg[32]["memory"]),
        xytext=(13, 0.105),
        color="white",
        fontsize=12,
        arrowprops=dict(arrowstyle="->", color="#4edc8c", lw=2),
        bbox=dict(boxstyle="round,pad=.45", fc="#1b2540", ec="#4edc8c"),
    )
    plt.tight_layout()
    plt.savefig(path, facecolor=fig.get_facecolor())
    plt.close()


def robot_summary():
    p = R / "outputs/robot_detector.json"
    if not p.exists():
        return None
    rows = json.load(open(p))
    out = {}
    for m in ("direct", "pt1", "sharc", "memory"):
        rs = [r for r in rows if r["method"] == m]
        if rs:
            out[m] = dict(
                warned=float(np.mean([r["share_warned"] for r in rs])),
                warning=float(np.nanmean([r["mean_warning_seconds"] for r in rs])),
                false_alarm=float(np.mean([r["episode_false_alarm_rate"] for r in rs])),
                seeds=len(rs),
            )
    return out


def base_frame(title, section, subtitle=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    # subtle grid
    for x in range(0, W, 80):
        d.line((x, 0, x, H), fill=(12, 18, 34), width=1)
    for y in range(0, H, 80):
        d.line((0, y, W, y), fill=(12, 18, 34), width=1)
    text(d, (72, 54), title, 46, WHITE, True, width=1320, line_gap=6)
    chip(d, (1610, 58), section, CYAN, 21)
    if subtitle:
        text(d, (74, 122), subtitle, 25, MUTED, False, width=1380)
    # footer and progress shell
    d.line((72, H - 54, W - 72, H - 54), fill=(53, 65, 94), width=2)
    text(d, (72, H - 42), "SIMULATION  •  equal-time renderer study  •  sound-off readable", 19, MUTED)
    return im, d


def add_progress(d, t):
    x0, x1, y = 72, W - 72, H - 56
    frac = max(0, min(1, t / DURATION))
    d.line((x0, y, x0 + frac * (x1 - x0), y), fill=CYAN, width=4)


def robot_image(assets, method, frame):
    arr = assets[method][int(np.clip(frame, 0, 63))]
    return Image.fromarray(arr).convert("RGB")


def segment_hook(t, u, assets):
    im, d = base_frame(
        "Can a robot brake for a hidden person?",
        "1 / 8  HOOK",
        "The warning is hidden in bounced light — before the person enters the camera view.",
    )
    # video window, time runs through the episode but stops before direct visibility
    frame = int(np.clip(8 + u * 45, 8, 53))
    img = robot_image(assets, "memory", frame)
    paste_box(im, img, (760, 190, 1810, 830), border=(85, 110, 145), radius=24)
    d = ImageDraw.Draw(im)
    text(d, (790, 846), f"robot camera, simulation — frame {frame}; person still hidden", 24, MUTED)
    # left explanatory panel
    panel(d, (72, 210, 705, 790), fill=(14, 20, 38))
    text(d, (112, 252), "No person is visible here.", 34, WHITE, True, width=545)
    text(
        d,
        (112, 348),
        "Yet the wall already carries a tiny trace of someone moving around the corner.",
        34,
        CYAN,
        False,
        width=545,
        line_gap=10,
    )
    if u > 0.48:
        a = ease((u - 0.48) / 0.25)
        col = tuple(int(RED[i] * a + PANEL[i] * (1 - a)) for i in range(3))
        text(d, (112, 510), "The question:", 29, MUTED, width=500)
        text(
            d,
            (112, 570),
            "can a renderer make that trace visible to a small detector — in real time?",
            35,
            col,
            True,
            width=545,
            line_gap=10,
        )
    if u > 0.72:
        text(d, (112, 690), 'Hypothesis: "The wall told it."', 31, RED, True, width=540)
    return im


def segment_physics(t, u, assets):
    im, d = base_frame(
        "Physics: bounced light can reveal hidden motion",
        "2 / 8  PHYSICS",
        "A hidden person changes light that has already bounced off visible walls and the floor.",
    )
    corner = assets["corner"]
    # Crop one comparison strip from the corner montage: total/direct/difference columns.
    strip = corner.crop((0, 720, 960, 960))
    paste_box(im, strip, (80, 215, 910, 475), border=(95, 112, 145), radius=22, cover=False)
    labels = ["all light", "direct only", "difference ×5"]
    for i, lab in enumerate(labels):
        x = 105 + i * 278
        chip(d, (x, 492), lab, [GREEN, ORANGE, PURPLE][i], 20)
    text(d, (90, 575), "one controlled corner probe", 24, MUTED)
    text(d, (90, 635), "left: total light   middle: direct light   right: amplified difference", 26, WHITE, width=780)
    text(
        d,
        (90, 715),
        "The dark moving shape in the difference view is the hidden person\u2019s bounced-light footprint.",
        30,
        PURPLE,
        True,
        width=780,
        line_gap=8,
    )
    panel(d, (970, 215, 1810, 790), fill=(14, 20, 38))
    text(d, (1015, 258), "Direct rays stop at the corner.", 36, WHITE, True, width=730)
    text(d, (1015, 350), "Bounced rays do not.", 43, CYAN, True, width=730)
    body = "In this controlled probe the person is invisible in the direct view. After amplifying the difference five times, a moving shadow is obvious."
    text(d, (1015, 455), body, 33, MUTED, False, width=720, line_gap=11)
    if u > 0.5:
        text(
            d,
            (1015, 650),
            "That is the physical signal. It is real, small, and easy to bury in noise.",
            32,
            ORANGE,
            True,
            width=720,
            line_gap=9,
        )
    return im


def segment_graphics(t, u, assets):
    im, d = base_frame(
        "Graphics: realism on a millisecond budget",
        "3 / 8  GRAPHICS",
        "Ray tracing follows simulated light paths. One sample per pixel is fast but noisy; reusing the right rays buys stability.",
    )
    frame = 40
    for i, (method, name, col) in enumerate(
        (("pt1", "path tracing\n1 sample / pixel", CYAN), ("memory", "state + memory\n12 ms / frame", GREEN))
    ):
        x0 = 105 + i * 880
        img = robot_image(assets, method, frame)
        paste_box(im, img, (x0, 215, x0 + 760, 785), border=col, radius=22)
        d = ImageDraw.Draw(im)
        text(d, (x0 + 20, 805), name, 29, col, True, width=700, line_gap=3)
    text(
        d,
        (100, 920),
        "The budget includes scene updates, tracing, copies, the neural network, and the memory solve.",
        27,
        MUTED,
        width=1680,
    )
    return im


def draw_arrow(d, start, end, color, width=5):
    d.line((start, end), fill=color, width=width)
    x0, y0 = start
    x1, y1 = end
    ang = math.atan2(y1 - y0, x1 - x0)
    L = 18
    for da in (2.55, -2.55):
        d.line((x1, y1, x1 + L * math.cos(ang + da), y1 + L * math.sin(ang + da)), fill=color, width=width)


def segment_ml(t, u, assets):
    im, d = base_frame(
        "ML: a fast guess, then a small correction",
        "4 / 8  ML",
        "The network predicts bounced light from the simulator state. The memory fixes room-specific errors without retraining.",
    )
    # flow diagram
    y = 410
    boxes = [
        (100, y, 390, y + 150, "scene state\nlamps • shape • person", CYAN),
        (520, y, 810, y + 150, "neural basis\nW₀(state)", ORANGE),
        (940, y, 1230, y + 150, "rays at 12 ms\n2,688 / room / frame", PURPLE),
        (1360, y, 1740, y + 150, "memory correction\nW₀ + ΔW", GREEN),
    ]
    for x0, y0, x1, y1, label, col in boxes:
        panel(d, (x0, y0, x1, y1), fill=(16, 23, 43), outline=col, radius=20, width=3)
        lines = label.split("\n")
        text(d, ((x0 + x1) // 2, y0 + 32), lines[0], 29, col, True, anchor="ma")
        text(d, ((x0 + x1) // 2, y0 + 78), lines[1], 23, WHITE, False, anchor="ma")
    for a, b in ((390, 520), (810, 940), (1230, 1360)):
        draw_arrow(d, (a + 12, y + 75), (b - 12, y + 75), (130, 150, 190), 4)
    panel(d, (180, 680, 1740, 885), fill=(14, 20, 38))
    text(d, (220, 715), "Offline error on unseen rooms:", 29, MUTED)
    text(d, (220, 770), "same network, memory off 0.0281", 33, ORANGE, True)
    text(d, (880, 770), "memory on 0.0171", 33, GREEN, True)
    text(d, (220, 838), "No gradient descent or network retraining happens at run time.", 26, CYAN)
    return im


def segment_stats(t, u, assets):
    im, d = base_frame(
        "Statistics: one ridge solve per room",
        "5 / 8  STATISTICS",
        "A few thousand rays write down what the network got wrong; one linear solve corrects it.",
    )
    panel(d, (110, 235, 860, 790), fill=(14, 20, 38))
    text(d, (160, 280), "residual measurements", 32, MUTED)
    # matrix visual
    rng = np.random.default_rng(3)
    for row in range(8):
        for col in range(4):
            val = 0.2 + 0.75 * rng.random()
            c = tuple(int((40, 180, 230)[i] * val + 15) for i in range(3))
            d.rounded_rectangle((165 + col * 105, 350 + row * 45, 245 + col * 105, 382 + row * 45), radius=5, fill=c)
    text(d, (620, 382), "≈", 58, WHITE, True)
    text(d, (680, 350), "what the\nwalls remember", 29, CYAN, True)
    panel(d, (970, 235, 1810, 790), fill=(14, 20, 38))
    text(d, (1020, 285), "ΔW = solve(A + Λ, b)", 48, GREEN, True, width=700)
    text(
        d,
        (1020, 390),
        "one closed-form correction — not a transformer, not online training",
        33,
        WHITE,
        False,
        width=700,
        line_gap=10,
    )
    text(
        d,
        (1020, 545),
        "The same idea family appears in ALPaCA/R2D2-style test-time regression. The renderer uses it as a per-room radiance memory.",
        28,
        MUTED,
        width=700,
        line_gap=8,
    )
    return im


def segment_results(t, u, assets):
    im, d = base_frame(
        "Result: memory helps right after reset",
        "6 / 8  RESULT",
        "Equal-time test: new rooms, three training runs, caches initially empty.",
    )
    chart_path = R / "outputs/reset_chart_for_clip.png"
    if not chart_path.exists():
        make_reset_chart(chart_path)
    chart = Image.open(chart_path).convert("RGB")
    paste_box(im, chart, (105, 205, 1815, 835), border=(75, 95, 128), radius=22)
    d = ImageDraw.Draw(im)
    text(
        d,
        (120, 865),
        "12 ms/frame: memory passes the strict 10% rule at frames 1, 2, 4, 8, 16 and 32 — six protocol points.",
        27,
        GREEN,
        True,
        width=1720,
    )
    text(
        d,
        (120, 925),
        "Means over eval rooms and training seeds. The robot test and the failures come next.",
        25,
        MUTED,
        width=1600,
    )
    return im


def segment_robot(t, u, assets):
    im, d = base_frame(
        "Robotics: better pixels did not buy warnings",
        "7 / 8  ROBOTICS",
        "One tiny detector is trained on each renderer, then tested on high-quality path-traced sequences it never saw.",
    )
    rs = robot_summary()
    frame = int(np.clip(20 + u * 28, 20, 48))
    paste_box(im, robot_image(assets, "memory", frame), (90, 220, 700, 820), border=(85, 110, 145), radius=22)
    text(d, (112, 838), "simulated robot camera — memory renderer", 23, MUTED)
    panel(d, (770, 220, 1815, 830), fill=(14, 20, 38))
    if rs is None:
        text(d, (820, 300), "robot metrics missing", 42, RED, True)
        return im
    headers = ["renderer", "warned", "mean warning"]
    xs = [820, 1210, 1420]
    for x, h in zip(xs, headers):
        text(d, (x, 275), h, 25, MUTED, True)
    names = dict(direct="direct only", pt1="1-spp path tracing", sharc="tuned SHaRC", memory="state + memory")
    colors = dict(direct=MUTED, pt1=CYAN, sharc=ORANGE, memory=GREEN)
    for i, m in enumerate(("direct", "pt1", "sharc", "memory")):
        y = 345 + i * 100
        if m not in rs:
            continue
        text(d, (820, y), names[m], 31, colors[m], True)
        text(d, (1210, y), f"{100 * rs[m]['warned']:.1f}%", 34, colors[m], True)
        wt = rs[m]["warning"]
        s = "—" if not np.isfinite(wt) else f"{wt:.2f} s"
        text(d, (1420, y), s, 34, colors[m], True)
    text(d, (820, 735), "direct light is level; memory is not a robot win", 25, RED, True, width=900)
    text(
        d, (820, 785), "5% validation false-alarm episodes; warning times condition on a handful of warnings", 21, MUTED
    )
    return im


def segment_honest(t, u, assets):
    im, d = base_frame(
        "What this does not show.",
        "8 / 8  LIMITS",
        "The narrow result is more believable than a blanket victory claim.",
    )
    bullets = [
        (
            "3 ms/frame",
            "the learned renderer does not fit the budget at all; tuned SHaRC is the only usable method.",
            RED,
        ),
        (
            "6 ms/frame",
            "memory passes only one strict scoring point (frame 32); early frames do not beat the state network enough.",
            ORANGE,
        ),
        (
            "frame 63",
            "at 12 ms, a few near-black pixels dominate the relative-error mean; every method explodes, memory most of all.",
            PURPLE,
        ),
        (
            "static rooms",
            "converged static SHaRC is strong: 0.0174, essentially tied with the high-sample memory check (0.0171).",
            CYAN,
        ),
        ("scope", "simulation only. No real robot, no safety claim, and no claim to be first.", WHITE),
    ]
    y = 225
    for i, (head, body, col) in enumerate(bullets):
        yy = y + i * 130
        panel(d, (100, yy, 1810, yy + 105), fill=(14, 20, 38), outline=col, radius=18, width=2)
        text(d, (140, yy + 20), head, 28, col, True)
        text(d, (380, yy + 18), body, 28, WHITE, False, width=1350)
    if u > 0.58:
        text(
            d,
            (105, 900),
            "Narrow claim: at 12 ms/frame, memory improves bounced light after reset — not robot warnings here.",
            28,
            GREEN,
            True,
            width=1700,
        )
        text(
            d,
            (105, 970),
            "Physics + graphics + machine learning + statistics + robotics.  ALL IN SIMULATION.",
            29,
            CYAN,
            True,
            width=1700,
        )
    return im


SEGMENTS = [
    (0.0, 6.0, segment_hook),
    (6.0, 12.0, segment_physics),
    (12.0, 18.0, segment_graphics),
    (18.0, 25.0, segment_ml),
    (25.0, 31.0, segment_stats),
    (31.0, 39.0, segment_results),
    (39.0, 47.0, segment_robot),
    (47.0, 54.0, segment_honest),
]


def frame_at(t, assets):
    for a, b, fn in SEGMENTS:
        if a <= t < b or (t >= DURATION and b == DURATION):
            u = (t - a) / (b - a)
            im = fn(t, u, assets)
            break
    else:
        im = SEGMENTS[-1][2](t, 1.0, assets)
    d = ImageDraw.Draw(im)
    # fade in/out and progress
    add_progress(d, t)
    fade = min(1.0, t / 0.45, (DURATION - t) / 0.55)
    if fade < 1:
        black = Image.new("RGB", im.size, (0, 0, 0))
        im = Image.blend(black, im, max(0, fade))
    return im


def write_post_assets(assets):
    """Write one representative 1920x1080 frame per thread post."""
    names = ["hook", "physics", "graphics", "ml", "statistics", "result", "robotics", "limits"]
    times = [1.0, 7.0, 13.0, 19.0, 26.0, 33.0, 41.0, 52.5]
    paths = []
    for i, (name, t) in enumerate(zip(names, times), 1):
        p = R / f"outputs/thread_post_{i}_{name}.png"
        frame_at(t, assets).save(p)
        paths.append(str(p))
    return paths


def render():
    assets = load_assets()
    cmd = [
        "ffmpeg",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{W}x{H}",
        "-r",
        str(FPS),
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "medium",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(OUT),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    nframes = int(DURATION * FPS)
    try:
        for i in range(nframes):
            im = frame_at(i / FPS, assets)
            proc.stdin.write(np.asarray(im, dtype=np.uint8).tobytes())
            if i % 96 == 0:
                print(f"frame {i}/{nframes}", flush=True)
        proc.stdin.close()
        err = proc.stderr.read().decode(errors="replace")
        rc = proc.wait()
    finally:
        try:
            proc.stdin.close()
        except Exception:
            pass
    if rc != 0:
        raise RuntimeError(err[-4000:])
    paths = write_post_assets(assets)
    print(f"wrote {OUT}")
    print("wrote post frames", len(paths))


def preview():
    assets = load_assets()
    times = [1, 7, 13, 19, 26, 33, 41, 49]
    ims = []
    for t in times:
        im = frame_at(t, assets).resize((960, 540), Image.Resampling.LANCZOS)
        ims.append(im)
    sheet = Image.new("RGB", (1920, 2160), BG)
    for i, im in enumerate(ims):
        sheet.paste(im, ((i % 2) * 960, (i // 2) * 540))
    sheet.save(PREVIEW, quality=92)
    print(f"wrote {PREVIEW}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preview", action="store_true")
    args = ap.parse_args()
    if args.preview:
        preview()
    else:
        render()


if __name__ == "__main__":
    main()
