#!/usr/bin/env python3
"""Render the side-by-side Redis A/B race video from race_telemetry.json.

  python3 examples/redis-docker/render_race_video.py [--telemetry race_telemetry.json]

Outputs (next to this script by default):
  redis_race.mp4  1280x720, 30 fps, H.264
  redis_race.gif  960x540

Every animated value (timer, progress bar, ops counter, ops/sec, p99, RAM) is interpolated
from the timestamped telemetry samples recorded by stress_test.py against the live servers.
The video timeline is linear in race time: video_t = intro + race_t / scale.
"""
import argparse
import json
import os
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
W, H, FPS = 1280, 720, 30
INTRO = 0.8
HOLD = 2.5
TARGET_TOTAL = 12.0

BG = (11, 15, 22)
PANEL = (20, 26, 36)
PANEL_EDGE = (40, 50, 66)
TEXT = (232, 238, 245)
MUTED = (140, 152, 170)
AMBER = (255, 166, 64)
AMBER_DIM = (120, 78, 30)
CYAN = (34, 224, 214)
EMERALD = (52, 211, 153)
CYAN_DIM = (20, 100, 100)
TRACK = (34, 42, 56)

FONT_DIR = "/usr/share/fonts/truetype/dejavu"


def font(size, bold=False, mono=False):
    name = "DejaVuSansMono-Bold.ttf" if mono else ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf")
    path = os.path.join(FONT_DIR, name)
    if os.path.exists(path):
        return ImageFont.truetype(path, size)
    return ImageFont.load_default()


F_TITLE = font(32, bold=True)
F_SUB = font(17)
F_PANEL = font(24, bold=True)
F_SMALL = font(15)
F_TIMER = font(64, bold=True, mono=True)
F_BIG = font(30, bold=True, mono=True)
F_BADGE = font(22, bold=True)
F_SCORE = font(40, bold=True)
F_LABEL = font(14, bold=True)


def interp(samples, t, key):
    if t <= samples[0]["elapsed_s"]:
        return 0 if key == "ops_done" else samples[0][key]
    for a, b in zip(samples, samples[1:]):
        if a["elapsed_s"] <= t <= b["elapsed_s"]:
            span = b["elapsed_s"] - a["elapsed_s"]
            f = 0 if span <= 0 else (t - a["elapsed_s"]) / span
            return a[key] + (b[key] - a[key]) * f
    return samples[-1][key]


def rrect(d, box, r, fill=None, outline=None, width=1):
    d.rounded_rectangle(box, radius=r, fill=fill, outline=outline, width=width)


def ctext(d, cx, y, text, f, fill):
    w = d.textlength(text, font=f)
    d.text((cx - w / 2, y), text, font=f, fill=fill)


def draw_panel(d, x0, side, accent, accent2, dim, title, subtitle, t, total, finish, badge):
    x1 = x0 + 600
    rrect(d, (x0, 124, x1, 660), 18, fill=PANEL, outline=PANEL_EDGE, width=2)
    d.rectangle((x0 + 18, 120, x1 - 18, 125), fill=accent)
    cx = (x0 + x1) / 2
    ctext(d, cx, 140, title, F_PANEL, accent)
    ctext(d, cx, 174, subtitle, F_SMALL, MUTED)

    tt = min(t, finish)
    finished = t >= finish
    ops = interp(side["samples"], tt, "ops_done")
    frac = max(0.0, min(1.0, ops / total))
    if finished:
        ops, frac = total, 1.0

    ctext(d, cx, 204, "%06.3f s" % tt, F_TIMER, TEXT if not finished else accent2)

    bx0, bx1, by0, by1 = x0 + 40, x1 - 40, 300, 340
    rrect(d, (bx0, by0, bx1, by1), 12, fill=TRACK)
    fw = (bx1 - bx0) * frac
    if fw > 4:
        rrect(d, (bx0, by0, bx0 + fw, by1), 12, fill=accent)
    ctext(d, cx, 348, "%5.1f%%" % (frac * 100), F_BIG, TEXT)

    d.text((x0 + 40, 404), "COMMANDS DONE", font=F_LABEL, fill=MUTED)
    d.text((x0 + 40, 422), "%s / %s" % (format(int(ops), ","), format(total, ",")), font=F_BIG, fill=TEXT)
    rate = side["ops_per_sec"] if finished else interp(side["samples"], tt, "ops_per_sec")
    lab = "CMDS / SEC"
    d.text((x1 - 40 - d.textlength(lab, font=F_LABEL), 404), lab, font=F_LABEL, fill=MUTED)
    rs = format(int(rate), ",")
    d.text((x1 - 40 - d.textlength(rs, font=F_BIG), 422), rs, font=F_BIG, fill=accent2)

    p99 = side["p99_us"] if finished else interp(side["samples"], tt, "p99_us")
    mem = side["mem_mb"] if finished else interp(side["samples"], tt, "mem_mb")
    for i, (bl, val) in enumerate((("p99 latency / cmd", "%.1f us" % p99), ("server RAM (RSS)", "%.1f MiB" % mem))):
        a0 = x0 + 40 + i * 270
        rrect(d, (a0, 480, a0 + 250, 540), 12, fill=(26, 33, 46), outline=dim, width=2)
        d.text((a0 + 14, 488), bl.upper(), font=F_LABEL, fill=MUTED)
        d.text((a0 + 14, 506), val, font=font(22, bold=True, mono=True), fill=TEXT)

    if finished:
        txt = "FINISHED  %.3f s" % finish
        if badge:
            txt += "   " + badge
        tw = d.textlength(txt, font=F_BADGE)
        rrect(d, (cx - tw / 2 - 18, 566, cx + tw / 2 + 18, 606), 20, fill=accent)
        ctext(d, cx, 574, txt, F_BADGE, (10, 14, 20))
    else:
        ctext(d, cx, 576, "running...", F_SMALL, MUTED)
    d.text((x0 + 40, 626), "port %s   final ZCARD %s   errors %d" % (
        side["port"], format(side["final_card"], ","), side["errors"]), font=F_SMALL, fill=MUTED)


def render_frame(tele, vt, scale):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    nat = tele["sides"]["native"]
    sim = tele["sides"]["simd"]
    total = tele["total_commands"]
    tn, ts = nat["elapsed_s"], sim["elapsed_s"]
    t = max(0.0, (vt - INTRO) * scale)

    ctext(d, W / 2, 18, "Redis 8 Sorted-Set Race: vanilla ZSET  vs  simd_zset (AVX-512)", F_TITLE, TEXT)
    wl = "Workload: pipeline depth %d  |  bulk ZADD load of N=%s members (1,000 pairs per ZADD)" \
         "  +  %s interleaved ZRANK/ZSCORE lookups" % (tele["pipeline"], format(tele["members"], ","),
                                                    format(tele["lookup_commands"], ","))
    ctext(d, W / 2, 66, wl, font(15), MUTED)
    ctext(d, W / 2, 94, "%s commands per side  |  live redis-server 8.0.2 over TCP/RESP  |  driven by recorded telemetry"
          % format(total, ","), F_SMALL, MUTED)

    if ts <= tn:
        sim_badge, nat_badge = "(%.2fx faster)" % (tn / ts), ""
    else:
        sim_badge, nat_badge = "", "(%.2fx faster)" % (ts / tn)
        sim_badge = "(%.2fx slower)" % (ts / tn)

    draw_panel(d, 30, nat, AMBER, (255, 196, 120), AMBER_DIM, "Vanilla Redis 8  ZSET",
               "without simd_zset   -   ZADD / ZRANK / ZSCORE", t, total, tn, nat_badge)
    draw_panel(d, 650, sim, CYAN, EMERALD, CYAN_DIM, "Redis 8 + simd_zset.so",
               "with simd_zset   -   SIMD.ZADD / SIMD.ZRANK / SIMD.ZSCORE", t, total, ts, sim_badge)

    if t >= max(tn, ts):
        img = img.convert("RGBA")
        img.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 150)))
        d = ImageDraw.Draw(img)
        if ts <= tn:
            line, col = "simd_zset wins: %.2fx faster" % (tn / ts), EMERALD
        else:
            line, col = "vanilla Redis wins: %.2fx faster" % (ts / tn), AMBER
        rrect(d, (170, 250, 1110, 480), 22, fill=(16, 22, 32, 245), outline=col, width=3)
        ctext(d, W / 2, 272, "FINAL SCOREBOARD", F_BADGE, MUTED)
        ctext(d, W / 2, 304, line, F_SCORE, col)
        ctext(d, W / 2, 372, "vanilla ZSET  %.3f s  (%s cmds/s)        simd_zset  %.3f s  (%s cmds/s)" % (
            tn, format(int(nat["ops_per_sec"]), ","), ts, format(int(sim["ops_per_sec"]), ",")), F_SUB, TEXT)
        ctext(d, W / 2, 410, "p99/cmd  %.1f us vs %.1f us        server RAM (RSS)  %.1f MiB vs %.1f MiB" % (
            nat["p99_us"], sim["p99_us"], nat["mem_mb"], sim["mem_mb"]), F_SUB, MUTED)
        ctext(d, W / 2, 444, "same commands, same data, same client, pipeline depth %d" % tele["pipeline"], F_SMALL, MUTED)
        img = img.convert("RGB")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--telemetry", default=os.path.join(HERE, "race_telemetry.json"))
    ap.add_argument("--out-mp4", default=os.path.join(HERE, "redis_race.mp4"))
    ap.add_argument("--out-gif", default=os.path.join(HERE, "redis_race.gif"))
    a = ap.parse_args()
    tele = json.load(open(a.telemetry))
    if "native" not in tele["sides"] or "simd" not in tele["sides"]:
        raise SystemExit("telemetry must contain both 'native' and 'simd' sides (run stress_test.py --mode both)")
    race_len = max(tele["sides"]["native"]["elapsed_s"], tele["sides"]["simd"]["elapsed_s"])
    scale = race_len / (TARGET_TOTAL - INTRO - HOLD)  # race seconds per video second
    nframes = int(round(TARGET_TOTAL * FPS))
    tmp = tempfile.mkdtemp(prefix="redis_race_")
    try:
        for i in range(nframes):
            render_frame(tele, i / FPS, scale).save(os.path.join(tmp, "f%05d.png" % i))
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(FPS), "-i",
                        os.path.join(tmp, "f%05d.png"), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
                        "-preset", "medium", "-movflags", "+faststart", a.out_mp4], check=True)
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", a.out_mp4, "-vf",
                        "fps=15,scale=960:540:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                        "[b][p]paletteuse=dither=bayer", "-loop", "0", a.out_gif], check=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("wrote %s and %s (%d frames, %.1fs, race %.3fs slowed %.2fx)" % (
        a.out_mp4, a.out_gif, nframes, nframes / FPS, race_len, 1 / scale), flush=True)


if __name__ == "__main__":
    main()
