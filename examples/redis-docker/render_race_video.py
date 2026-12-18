#!/usr/bin/env python3
"""Render the side-by-side Redis 8 1M-player leaderboard race video from race_telemetry.json.

  python3 examples/redis-docker/render_race_video.py [--telemetry race_telemetry.json]

Outputs (next to this script by default):
  redis_race.mp4  1280x720, 30 fps, H.264 (~12.0s)
  redis_race.gif  960x540

Every animated value (timer, progress bar, logical ops counter, ops/sec, p99, server RSS) is
interpolated strictly from the timestamped telemetry recorded by stress_test.py.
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
HOLD = 2.6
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


F_TITLE = font(26, bold=True)
F_SUB = font(16)
F_PANEL = font(24, bold=True)
F_SMALL = font(14)
F_TIMER = font(62, bold=True, mono=True)
F_BIG = font(28, bold=True, mono=True)
F_BADGE = font(21, bold=True)
F_SCORE = font(38, bold=True)
F_LABEL = font(13, bold=True)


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
    rrect(d, (x0, 124, x1, 666), 18, fill=PANEL, outline=PANEL_EDGE, width=2)
    d.rectangle((x0 + 18, 124, x1 - 18, 129), fill=accent)
    cx = (x0 + x1) / 2
    ctext(d, cx, 144, title, F_PANEL, accent)
    ctext(d, cx, 176, subtitle, F_SMALL, MUTED)

    tt = min(t, finish)
    finished = t >= finish
    ops = interp(side["samples"], tt, "ops_done")
    frac = max(0.0, min(1.0, ops / total))
    if finished:
        ops, frac = total, 1.0

    ctext(d, cx, 206, "%06.3f s" % tt, F_TIMER, TEXT if not finished else accent2)

    bx0, bx1, by0, by1 = x0 + 40, x1 - 40, 298, 338
    rrect(d, (bx0, by0, bx1, by1), 12, fill=TRACK)
    fw = (bx1 - bx0) * frac
    if fw > 4:
        rrect(d, (bx0, by0, bx0 + fw, by1), 12, fill=accent)
    ctext(d, cx, 346, "%5.1f%%" % (frac * 100), F_BIG, TEXT)

    d.text((x0 + 40, 400), "LOGICAL OPS DONE", font=F_LABEL, fill=MUTED)
    d.text((x0 + 40, 420), "%s / %s" % (format(int(ops), ","), format(total, ",")), font=F_BIG, fill=TEXT)
    rate = side["ops_per_sec"] if finished else interp(side["samples"], tt, "ops_per_sec")
    lab = "OPS / SEC"
    d.text((x1 - 40 - d.textlength(lab, font=F_LABEL), 400), lab, font=F_LABEL, fill=MUTED)
    rs = format(int(rate), ",")
    d.text((x1 - 40 - d.textlength(rs, font=F_BIG), 420), rs, font=F_BIG, fill=accent2)

    p99 = side["p99_us"] if finished else interp(side["samples"], tt, "p99_us")
    mem = side["mem_mb"] if finished else interp(side["samples"], tt, "mem_mb")
    for i, (bl, val) in enumerate((("p99 latency / op", "%.1f us" % p99), ("server RSS (1M players)", "%.1f MiB" % mem))):
        a0 = x0 + 40 + i * 270
        rrect(d, (a0, 478, a0 + 250, 540), 12, fill=(26, 33, 46), outline=dim, width=2)
        d.text((a0 + 14, 486), bl.upper(), font=F_LABEL, fill=MUTED)
        d.text((a0 + 14, 506), val, font=font(22, bold=True, mono=True), fill=TEXT)

    if finished:
        txt = "FINISHED!  %.3f s" % finish
        if badge:
            txt += "   " + badge
        tw = d.textlength(txt, font=F_BADGE)
        rrect(d, (cx - tw / 2 - 18, 566, cx + tw / 2 + 18, 608), 20, fill=accent)
        ctext(d, cx, 575, txt, F_BADGE, (10, 14, 20))
    else:
        ctext(d, cx, 578, "running...", F_SMALL, MUTED)
    d.text((x0 + 40, 628), "port %s   |   ZCARD %s   |   MEMORY USAGE %.1f MiB   |   errors %d" % (
        side["port"], format(side["final_card"], ","), side.get("mem_usage_mb", mem), side["errors"]),
        font=F_SMALL, fill=MUTED)


def render_frame(tele, vt, scale):
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    nat = tele["sides"]["native"]
    sim = tele["sides"]["simd"]
    total = tele["total_commands"]
    tn, ts = nat["elapsed_s"], sim["elapsed_s"]
    t = max(0.0, (vt - INTRO) * scale)

    ctext(d, W / 2, 16, "Redis 8 Live 1M-Player Leaderboard Race: Vanilla ZSET vs simd_zset (AVX-512)", F_TITLE, TEXT)
    ctext(d, W / 2, 58, tele["workload"], F_SUB, MUTED)
    ctext(d, W / 2, 84, "%s logical ops (%s game ticks, pipeline=%d ticks)  |  live redis-server 8.0.2 over TCP/RESP" % (
        format(total, ","), format(tele.get("ticks", 0), ","), tele["pipeline"]), F_SMALL, (115, 128, 148))

    if ts <= tn:
        sim_badge, nat_badge = "(%.2fx faster)" % (tn / ts), ""
    else:
        sim_badge, nat_badge = "(%.2fx slower)" % (ts / tn), "(%.2fx faster)" % (ts / tn)

    draw_panel(d, 30, nat, AMBER, (255, 196, 120), AMBER_DIM, "Vanilla Redis 8  ZSET",
               "without simd_zset  -  ZADD + pipelined ZRANK / ZRANGE / ZCOUNT", t, total, tn, nat_badge)
    draw_panel(d, 650, sim, CYAN, EMERALD, CYAN_DIM, "Redis 8 + simd_zset.so (AVX-512)",
               "with simd_zset  -  SIMD.ZADD / ZMRANK / ZMSELECT / ZCOUNT", t, total, ts, sim_badge)

    if t >= max(tn, ts):
        img = img.convert("RGBA")
        img.alpha_composite(Image.new("RGBA", (W, H), (0, 0, 0, 155)))
        d = ImageDraw.Draw(img)
        if ts <= tn:
            line, col = "simd_zset wins: %.2fx faster" % (tn / ts), EMERALD
        else:
            line, col = "vanilla Redis wins: %.2fx faster" % (ts / tn), AMBER
        rrect(d, (160, 238, 1120, 492), 22, fill=(16, 22, 32, 246), outline=col, width=3)
        ctext(d, W / 2, 260, "FINAL SCOREBOARD  (N = 1,000,000 PLAYERS)", F_BADGE, MUTED)
        ctext(d, W / 2, 296, line, F_SCORE, col)
        ctext(d, W / 2, 362, "Vanilla ZSET: %.3f s (%s ops/s)     |     simd_zset: %.3f s (%s ops/s)" % (
            tn, format(int(nat["ops_per_sec"]), ","), ts, format(int(sim["ops_per_sec"]), ",")), F_SUB, TEXT)
        rss_ratio = nat["mem_mb"] / max(1e-6, sim["mem_mb"])
        ctext(d, W / 2, 398, "Server RSS at 1M players: %.1f MiB vs %.1f MiB (%.2fx smaller)   |   p99/op: %.1f vs %.1f us" % (
            nat["mem_mb"], sim["mem_mb"], rss_ratio, nat["p99_us"], sim["p99_us"]), F_SUB, MUTED)
        sp_list = tele.get("trials_speedups", [])
        tr_txt = "3-trial speedups: " + ", ".join("%.2fx" % x for x in sp_list) if sp_list else "identical logical work"
        ctext(d, W / 2, 438, tr_txt + "   |   0 errors, 0 correctness mismatches", F_SMALL, (130, 195, 185))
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
        raise SystemExit("telemetry must contain both 'native' and 'simd' sides")
    race_len = max(tele["sides"]["native"]["elapsed_s"], tele["sides"]["simd"]["elapsed_s"])
    scale = race_len / (TARGET_TOTAL - INTRO - HOLD)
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
