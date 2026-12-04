from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).resolve().parent
DEMO = HERE.parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo_clips_scripts"))
import render_lib as R  # noqa: E402

OUT = HERE / "CIS5810_Group28_Demo_Video.mp4"
PREVIEW = HERE / "preview"
FF = imageio_ffmpeg.get_ffmpeg_exe()

W, H = 1920, 1080
FPS = 30
HEADER_H = 72
BAND_H = 180
CY0, CY1 = HEADER_H, H - BAND_H
FADE = 6
CRF = 18

COL = {
    "bg": "#0B1016",
    "panel": "#131A23",
    "panel2": "#1B2533",
    "line": "#273241",
    "sep": "#1C2531",
    "text": "#E8EDF3",
    "muted": "#93A1B2",
    "amber": "#F5A623",
    "ice": "#DCE6F2",
    "bar": "#5B6878",
    "track": "#222C38",
}

FONT_FILES = {
    "regular": ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf"],
    "semibold": ["C:/Windows/Fonts/seguisb.ttf", "C:/Windows/Fonts/arialbd.ttf"],
    "bold": ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"],
}

OVERVIEW_ENH = dict(span=12.0, gamma=0.58, blur=0.9)


def rgb(h: str) -> tuple[int, int, int]:
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


BG = np.array(rgb(COL["bg"]), np.float32)


@lru_cache(maxsize=None)
def F(size: int, weight: str = "regular") -> ImageFont.FreeTypeFont:
    for p in FONT_FILES[weight]:
        if Path(p).exists():
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def ascent(size: int, weight: str) -> int:
    return -F(size, weight).getbbox("Ag", anchor="ls")[1]


def rich_words(text: str) -> list[list[tuple[str, bool]]]:
    words, bold = [], False
    for raw in text.split(" "):
        segs = []
        for k, part in enumerate(raw.split("**")):
            if k:
                bold = not bold
            if part:
                segs.append((part, bold))
        if segs:
            words.append(segs)
    return words


def word_w(word, size, wn, wb) -> float:
    return sum(F(size, wb if b else wn).getlength(s) for s, b in word)


def wrap(text: str, size: int, max_w: float, wn: str = "semibold", wb: str = "bold") -> list:
    lines = []
    for para in text.split("\n"):
        sp = F(size, wn).getlength(" ")
        cur, cw = [], 0.0
        for w in rich_words(para):
            ww = word_w(w, size, wn, wb)
            if cur and cw + sp + ww > max_w:
                lines.append(cur)
                cur, cw = [w], ww
            else:
                cw = ww if not cur else cw + sp + ww
                cur.append(w)
        lines.append(cur)
    return lines


def line_w(line, size, wn, wb) -> float:
    sp = F(size, wn).getlength(" ")
    return sum(word_w(w, size, wn, wb) for w in line) + sp * max(0, len(line) - 1)


def draw_lines(d: ImageDraw.ImageDraw, x, base0, lines, size, line_h, color, wn="semibold", wb="bold",
               bold_color=None, align="left", box_w=0):
    bold_color = bold_color or COL["amber"]
    sp = F(size, wn).getlength(" ")
    for k, line in enumerate(lines):
        y = base0 + k * line_h
        xx = x
        if align == "center":
            xx = x + (box_w - line_w(line, size, wn, wb)) / 2
        for j, w in enumerate(line):
            if j:
                xx += sp
            for s, b in w:
                f = F(size, wb if b else wn)
                d.text((xx, y), s, font=f, fill=rgb(bold_color if b else color), anchor="ls")
                xx += f.getlength(s)


def text_block(d, x, top, text, size, max_w, color, weight="regular", bold="bold", line_h=None, align="left",
               bold_color=None) -> int:
    line_h = line_h or int(round(size * 1.28))
    lines = wrap(text, size, max_w, weight, bold)
    draw_lines(d, x, top + ascent(size, weight), lines, size, line_h, color, weight, bold, bold_color, align, max_w)
    return top + line_h * len(lines)


def chip(d, x, yc, s, size, fill, color, weight="bold", pad_x=14, pad_y=8, side="left", outline=None) -> tuple:
    f = F(size, weight)
    tw = f.getlength(s)
    l, t, r, b = f.getbbox(s, anchor="lm")
    h = (b - t) + 2 * pad_y
    x0 = x if side == "left" else x - tw - 2 * pad_x
    x1 = x0 + tw + 2 * pad_x
    d.rounded_rectangle((x0, yc - h / 2, x1, yc + h / 2), radius=8, fill=rgb(fill) if fill else None,
                        outline=rgb(outline) if outline else None, width=2 if outline else 0)
    d.text((x0 + pad_x, yc), s, font=f, fill=rgb(color), anchor="lm")
    return x0, x1


def arrow(d, p, q, color, width=3, head=12):
    d.line([p, q], fill=rgb(color), width=width)
    v = np.array(q, float) - np.array(p, float)
    v /= max(np.linalg.norm(v), 1e-6)
    n = np.array([-v[1], v[0]])
    a = np.array(q, float)
    pts = [tuple(a), tuple(a - v * head + n * head * 0.6), tuple(a - v * head - n * head * 0.6)]
    d.polygon(pts, fill=rgb(color))


def num(v, dec=None, missing="–") -> str:
    if v is None:
        return missing
    if dec is not None:
        return f"{v:,.{dec}f}"
    if float(v).is_integer():
        return f"{int(v):,}"
    return f"{v:,.1f}"


def ordinal(n) -> str:
    if n is None:
        return "–"
    n = int(n)
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


def build_context(numbers: dict, labels: dict) -> dict:
    miss = labels.get("not_reported", "–")
    v = numbers["video"]
    ctx = {
        "frames": num(v["frames"]),
        "fps": num(v["fps"]),
        "strip_w": num(v["strip_width_px"]),
        "strip_h": num(v["strip_height_px"]),
        "cells": num(v["cells_approx"]),
    }
    for r in numbers["track_length"]["rows"]:
        k = r["key"]
        ctx[f"{k}_name"] = r["name"]
        ctx[f"{k}_mean_span"] = num(r["mean_span"], missing=miss)
        ctx[f"{k}_secs"] = f"{r['mean_span'] / v['fps']:.1f}"
        ctx[f"{k}_secs_int"] = f"{round(r['mean_span'] / v['fps'])}"
        ctx[f"{k}_ge60"] = num(r.get("ge60"), missing=miss)
        ctx[f"{k}_ge90"] = num(r.get("ge90"), missing=miss)
    idt = numbers["identity"]
    ctx["id_claims"] = num(idt["claims_total"])
    for r in idt["rows"]:
        k = r["key"]
        for f in ("same_kept", "same_scored", "diff_apart", "diff_scored"):
            ctx[f"id_{k}_{f}"] = num(r[f])
        ctx[f"id_{k}_unscored"] = num(idt["claims_total"] - r["same_scored"] - r["diff_scored"])
    nd = numbers["nudt"]
    use, code = nudt_values(nd, labels)
    ctx["nudt_benchmark"] = nd["benchmark"]
    ctx["nudt_methods"] = num(nd["published_methods"])
    ctx["nudt_pd_snr"] = num(use["snr_le3"]["pd"], 2)
    ctx["nudt_fa_snr"] = num(use["snr_le3"]["fa"], 2)
    ctx["nudt_pd_all"] = num(use["all20"]["pd"], 2)
    ctx["nudt_fa_all"] = num(use["all20"]["fa"], 2)
    ctx["nudt_rank"] = ordinal(use.get("rank_snr_le3_pd"))
    ctx["nudt_rank_of"] = num(use.get("rank_of"))
    ctx["nudt_code"] = code
    return ctx


def nudt_values(nd: dict, labels: dict) -> tuple[dict, str]:
    v7 = nd.get("v7") or {}
    filled = all((v7.get(s) or {}).get(m) is not None for s in ("snr_le3", "all20") for m in ("pd", "fa"))
    if filled:
        return v7, labels["nudt_code_v7"]
    return nd["v5"], labels["nudt_code_v5"]


class ClipSource:
    def __init__(self, path: Path, box: tuple[int, int], gamma: float | None = None):
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise FileNotFoundError(path)
        self.n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
        self.path = path
        s = min(box[0] / self.sw, box[1] / self.sh)
        self.size = (int(round(self.sw * s)), int(round(self.sh * s)))
        self.interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LANCZOS4
        self.lut = None
        if gamma:
            self.lut = np.clip(((np.arange(256) / 255.0) ** gamma) * 255, 0, 255).astype(np.uint8)
        self.cap = None
        self.pos = -1
        self.raw = None
        self.cur = None
        self.cur_k = None

    def get(self, k: int) -> np.ndarray:
        k = max(0, min(self.n - 1, k))
        if self.cur is not None and k == self.cur_k:
            return self.cur
        if self.cap is None or k < self.pos:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(str(self.path))
            self.pos = -1
        while self.pos < k:
            ok, fr = self.cap.read()
            if not ok:
                self.pos = k
                break
            self.pos += 1
            self.raw = fr
        img = cv2.cvtColor(self.raw, cv2.COLOR_BGR2RGB)
        if self.lut is not None:
            img = self.lut[img]
        self.cur = cv2.resize(img, self.size, interpolation=self.interp)
        self.cur_k = k
        return self.cur

    def close(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None


class Seg:
    band = True

    def __init__(self, spec: dict, env: "Env"):
        self.spec = spec
        self.env = env
        self.type = spec["type"]
        self.section = spec.get("section")
        self.captions = [(env.fmt(c["text"]), float(c["dur"])) for c in spec.get("captions", [])]
        self.tag = env.fmt(spec["tag"]) if spec.get("tag") else None
        self.step = spec.get("step")
        self.duration = float(spec.get("duration", sum(d for _, d in self.captions)))
        self.n = int(round(self.duration * FPS))

    def finalize(self):
        self.n = int(round(self.duration * FPS))

    @property
    def header_text(self) -> str:
        if not self.section:
            return ""
        s = f"{self.section} / {len(self.env.sections)} · {self.env.sections[str(self.section)]}"
        if self.step:
            s += f"   ›   {self.step}"
        return s

    def caption_at(self, i: int) -> str | None:
        if not self.captions:
            return None
        t = i / FPS
        acc = 0.0
        for txt, d in self.captions:
            acc += d
            if t < acc - 1e-9:
                return txt
        return self.captions[-1][0]

    def alpha(self, i: int) -> float:
        return min(1.0, (i + 1) / FADE, (self.n - i) / FADE)

    def content(self, i: int) -> np.ndarray:
        raise NotImplementedError

    def close(self):
        pass


def blank() -> np.ndarray:
    a = np.empty((H, W, 3), np.uint8)
    a[:] = rgb(COL["bg"])
    return a


class ClipSeg(Seg):
    def __init__(self, spec, env):
        super().__init__(spec, env)
        m = spec.get("margin", 16)
        mx = 40 if m else 0
        self.box = (mx, CY0 + m, W - 2 * mx, CY1 - CY0 - 2 * m)
        self.src = ClipSource(DEMO / spec["source"], (self.box[2], self.box[3]), spec.get("gamma"))
        self.fps = float(spec["fps"])
        self.repeat = int(spec.get("repeat", 1))
        self.pause = float(spec.get("pause", 0.0))
        self.L = self.src.n / self.fps
        play = self.repeat * self.L + (self.repeat - 1) * self.pause
        cap_total = sum(d for _, d in self.captions)
        self.duration = max(cap_total, play + float(spec.get("hold", 0.0)))
        if self.duration > cap_total + 0.05:
            env.notes.append(f"{spec['source']}: clip plays {play:.2f} s, captions {cap_total:.2f} s; "
                             f"last caption extended")
        self.finalize()
        w, h = self.src.size
        self.x0 = self.box[0] + (self.box[2] - w) // 2
        self.y0 = self.box[1] + (self.box[3] - h) // 2
        self.frame_base = blank()
        if spec.get("margin", 16):
            cv2.rectangle(self.frame_base, (self.x0 - 2, self.y0 - 2), (self.x0 + w + 1, self.y0 + h + 1),
                          rgb(COL["line"]), 2)

    def src_index(self, i: int) -> int:
        t = i / FPS
        period = self.L + self.pause
        r = int(t // period)
        if r >= self.repeat:
            return self.src.n - 1
        tt = t - r * period
        if tt >= self.L:
            return self.src.n - 1
        return min(self.src.n - 1, int(tt * self.fps + 1e-6))

    def content(self, i):
        img = self.frame_base.copy()
        fr = self.src.get(self.src_index(i))
        h, w = fr.shape[:2]
        img[self.y0:self.y0 + h, self.x0:self.x0 + w] = fr
        return img

    def close(self):
        self.src.close()


class OverviewSeg(Seg):
    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.f0, self.f1 = spec["frames"]
        self.fps = float(spec["fps"])
        play = (self.f1 - self.f0 + 1) / self.fps
        cap_total = sum(d for _, d in self.captions)
        self.duration = max(cap_total, play)
        self.finalize()
        half = int(np.ceil(R.CHUNK_W / 2))
        self.boxes = [(0, 0, half, R.CHUNK_H), (R.CHUNK_W - half, 0, half, R.CHUNK_H)]
        self.gap = 14
        avail_h = CY1 - CY0
        sw = min(W - 80, int((avail_h - self.gap) / 2 * half / R.CHUNK_H))
        self.sw = sw
        self.sh = int(round(R.CHUNK_H * sw / half))
        self.x0 = (W - sw) // 2
        top = CY0 + (avail_h - 2 * self.sh - self.gap) // 2
        self.ys = [top, top + self.sh + self.gap]
        self.labels = [f"left half · x 0–{half:,} px", f"right half · x {R.CHUNK_W - half:,}–{R.CHUNK_W:,} px"]
        self.cache_f = None
        self.cache = None

    def render_src(self, f: int) -> np.ndarray:
        img = blank()
        enh = R.enhance(R.load_chunk(f), **OVERVIEW_ENH)
        for box, y in zip(self.boxes, self.ys):
            strip, _ = R.crop_scaled(enh, box, self.sw)
            img[y:y + self.sh, self.x0:self.x0 + self.sw] = strip[:self.sh]
        pil = Image.fromarray(img)
        d = ImageDraw.Draw(pil)
        for lab, y in zip(self.labels, self.ys):
            chip(d, self.x0 + 12, y + 26, lab, 22, COL["panel"], COL["muted"], weight="semibold", pad_x=10, pad_y=5)
        hud = f"frame {f}  ·  {f / R.FPS_VIDEO:.1f} s"
        chip(d, self.x0 + self.sw - 12, self.ys[1] + self.sh - 24, hud, 22, COL["panel"], COL["muted"],
             weight="semibold", pad_x=10, pad_y=5, side="right")
        return np.asarray(pil)

    def content(self, i):
        f = min(self.f1, self.f0 + int(i / FPS * self.fps + 1e-6))
        if f != self.cache_f:
            self.cache = self.render_src(f)
            self.cache_f = f
        return self.cache.copy()


class StaticSeg(Seg):
    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.img = None

    def content(self, i):
        if self.img is None:
            self.img = self.draw()
        return self.img.copy()

    def draw(self) -> np.ndarray:
        raise NotImplementedError


class SectionSeg(StaticSeg):
    band = False

    def draw(self):
        env = self.env
        pil = Image.fromarray(blank())
        d = ImageDraw.Draw(pil)
        n = len(env.sections)
        name = env.sections[str(self.section)]
        x = 200
        d.rectangle((160, 330, 167, 600), fill=rgb(COL["amber"]))
        d.text((x, 330), f"Section {self.section} of {n}", font=F(36, "semibold"), fill=rgb(COL["amber"]),
               anchor="la")
        d.text((x, 385), name, font=F(104, "bold"), fill=rgb(COL["text"]), anchor="la")
        text_block(d, x, 530, env.fmt(self.spec.get("subtitle", "")), 40, W - x - 160, COL["muted"], "regular")
        agenda(d, env, self.section)
        return np.asarray(pil).copy()


def agenda(d, env, current):
    n = len(env.sections)
    x0, x1 = 120, W - 100
    step = (x1 - x0) / n
    for k in range(1, n + 1):
        xa = x0 + (k - 1) * step
        cur = k == current
        col = COL["amber"] if cur else (COL["bar"] if k < current else COL["line"])
        d.rectangle((xa, 930, xa + step - 18, 934), fill=rgb(col))
        tcol = COL["amber"] if cur else COL["muted"]
        d.text((xa, 948), f"{k}  {env.sections[str(k)]}", font=F(22, "semibold" if cur else "regular"),
               fill=rgb(tcol), anchor="la")


class TitleSeg(Seg):
    band = False

    def __init__(self, spec, env):
        super().__init__(spec, env)
        self.src = ClipSource(DEMO / spec["background"], (W, H))
        self.fps = float(spec.get("background_fps", 12))
        ov = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        d = ImageDraw.Draw(ov)
        x = 140
        chip(d, x, 205, env.fmt(spec["kicker"]).upper(), 40, COL["amber"], COL["bg"], weight="bold", pad_x=22,
             pad_y=12)
        d.text((x, 262), env.fmt(spec["title"]), font=F(88, "bold"), fill=rgb(COL["text"]), anchor="la")
        d.text((x, 385), env.fmt(spec["subtitle"]), font=F(40, "regular"), fill=rgb(COL["muted"]), anchor="la")
        d.text((x, 462), env.fmt(spec["credit"]), font=F(38, "semibold"), fill=rgb(COL["text"]), anchor="la")
        d.text((x, 525), env.fmt(spec["footer"]), font=F(28, "regular"), fill=rgb(COL["muted"]), anchor="la")
        a = np.asarray(ov).astype(np.float32)
        self.ov_rgb = a[..., :3]
        self.ov_a = a[..., 3:] / 255.0

    def content(self, i):
        k = min(self.src.n - 1, int(i / FPS * self.fps + 1e-6))
        base = self.src.get(k).astype(np.float32) * 0.85 + BG * 0.15
        out = base * (1 - self.ov_a) + self.ov_rgb * self.ov_a
        return out.astype(np.uint8)

    def close(self):
        self.src.close()


class ClosingSeg(StaticSeg):
    band = False

    def draw(self):
        env, spec = self.env, self.spec
        hero = cv2.cvtColor(cv2.imread(str(DEMO / "assets/stills/hero_bleed_v7.png")), cv2.COLOR_BGR2RGB)
        hero = cv2.resize(hero, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        ramp = np.clip((np.arange(H, dtype=np.float32) - 860) / 180, 0, 1)[:, None, None] * 0.4
        base = BG * (1 - ramp) + hero * ramp
        pil = Image.fromarray(base.astype(np.uint8))
        d = ImageDraw.Draw(pil)
        x = 200
        d.rectangle((160, 150, 167, 290), fill=rgb(COL["amber"]))
        d.text((x, 148), f"Section {self.section} of {len(env.sections)}", font=F(36, "semibold"),
               fill=rgb(COL["amber"]), anchor="la")
        d.text((x, 196), env.fmt(spec["title"]), font=F(88, "bold"), fill=rgb(COL["text"]), anchor="la")
        y = 360
        for k, b in enumerate(spec["bullets"], 1):
            cy = y + 24
            d.ellipse((x - 2, cy - 26, x + 50, cy + 26), fill=rgb(COL["amber"]))
            d.text((x + 24, cy), str(k), font=F(30, "bold"), fill=rgb(COL["bg"]), anchor="mm")
            bottom = text_block(d, x + 80, y + 4, env.fmt(b), 44, W - x - 80 - 160, COL["text"], "semibold",
                                line_h=58)
            y = bottom + 42
        d.text((x, 800), env.fmt(spec["credit"]), font=F(30, "regular"), fill=rgb(COL["muted"]), anchor="la")
        return np.asarray(pil).copy()


def card_base(title: str, subtitle: str) -> tuple[Image.Image, ImageDraw.ImageDraw]:
    pil = Image.fromarray(blank())
    d = ImageDraw.Draw(pil)
    d.text((130, 100), title, font=F(52, "bold"), fill=rgb(COL["text"]), anchor="la")
    text_block(d, 130, 182, subtitle, 30, W - 260, COL["muted"], "regular")
    return pil, d


class PipelineSeg(StaticSeg):
    def draw(self):
        env, spec = self.env, self.spec
        pil = Image.fromarray(blank())
        d = ImageDraw.Draw(pil)
        d.text((105, 104), env.fmt(spec["title"]), font=F(52, "bold"), fill=rgb(COL["text"]), anchor="la")
        bw, bh, gap = 390, 165, 50
        x0 = (W - (4 * bw + 3 * gap)) // 2
        rows = [(spec["online_label"], spec["online"], 290), (spec["offline_label"], spec["offline"], 578)]
        for label, boxes, top in rows:
            d.text((x0 + 30, top - 66), label, font=F(28, "semibold"), fill=rgb(COL["ice"]), anchor="la")
            for k, b in enumerate(boxes):
                bx = x0 + k * (bw + gap)
                has = b.get("clip") is not None
                d.rounded_rectangle((bx, top, bx + bw, top + bh), radius=14, fill=rgb(COL["panel"]),
                                    outline=rgb(COL["amber"] if has else COL["line"]), width=3 if has else 2)
                tl = wrap(b["title"], 30, bw - 48, "semibold", "bold")
                draw_lines(d, bx + 24, top + 22 + ascent(30, "semibold"), tl, 30, 36,
                           COL["text"] if has else COL["muted"], "semibold", "bold")
                sl = wrap(b["sub"], 22, bw - 48, "regular", "regular")
                draw_lines(d, bx + 24, top + 30 + 36 * len(tl) + ascent(22, "regular"), sl, 22, 28,
                           COL["muted"], "regular", "regular")
                if has:
                    d.ellipse((bx - 20, top - 20, bx + 20, top + 20), fill=rgb(COL["amber"]))
                    d.text((bx, top), str(b["clip"]), font=F(24, "bold"), fill=rgb(COL["bg"]), anchor="mm")
                if k < len(boxes) - 1:
                    arrow(d, (bx + bw + 8, top + bh // 2), (bx + bw + gap - 8, top + bh // 2), COL["muted"])
        r1_top, r2_top = rows[0][2], rows[1][2]
        xl = x0 + 3 * (bw + gap) + bw // 2
        yc = r1_top + bh + 30
        d.line([(xl, r1_top + bh + 6), (xl, yc), (x0 - 44, yc), (x0 - 44, r2_top + bh // 2)], fill=rgb(COL["muted"]),
               width=3, joint="curve")
        arrow(d, (x0 - 44, r2_top + bh // 2), (x0 - 8, r2_top + bh // 2), COL["muted"])
        ly = r2_top + bh + 62
        d.ellipse((x0 - 20 + 20, ly - 20, x0 + 20 + 20, ly + 20), fill=rgb(COL["amber"]))
        d.text((x0 + 20, ly), "n", font=F(24, "bold"), fill=rgb(COL["bg"]), anchor="mm")
        d.text((x0 + 56, ly), env.fmt(spec["legend"]), font=F(28, "regular"), fill=rgb(COL["muted"]), anchor="lm")
        return np.asarray(pil).copy()


class LengthSeg(StaticSeg):
    def draw(self):
        env, spec = self.env, self.spec
        rows = env.numbers["track_length"]["rows"]
        pil, d = card_base(env.fmt(spec["title"]), env.fmt(spec["subtitle"]))
        xn, xb, bmax = 130, 720, 640
        xc60, xc90 = 1560, 1772
        top_h = 248
        d.text((xn, top_h), spec["col_tracker"], font=F(24, "semibold"), fill=rgb(COL["muted"]), anchor="la")
        d.text((xb, top_h), spec["col_span"], font=F(24, "semibold"), fill=rgb(COL["muted"]), anchor="la")
        for xc, key in ((xc60, "col_ge60"), (xc90, "col_ge90")):
            for j, ln in enumerate(spec[key].split("\n")):
                d.text((xc, top_h + 30 * j), ln, font=F(24, "semibold"), fill=rgb(COL["muted"]), anchor="ma")
        y0, rh = 322, 84
        vmax = max(r["mean_span"] for r in rows) * 1.12
        d.line([(xb, y0), (xb, y0 + rh * len(rows))], fill=rgb(COL["line"]), width=2)
        for k, r in enumerate(rows):
            top = y0 + k * rh
            cy = top + rh // 2
            hl = r.get("highlight")
            if hl:
                d.rounded_rectangle((100, top + 4, W - 100, top + rh - 4), radius=10, fill=rgb(COL["panel2"]))
                d.rectangle((100, top + 4, 106, top + rh - 4), fill=rgb(COL["amber"]))
            elif k:
                d.line([(110, top), (W - 110, top)], fill=rgb(COL["sep"]), width=1)
            ncol = COL["amber"] if hl else COL["text"]
            d.text((xn, cy - 6), r["name"], font=F(34, "bold" if hl else "semibold"), fill=rgb(ncol), anchor="ls")
            d.text((xn, cy + 26), r["note"], font=F(22, "regular"), fill=rgb(COL["muted"]), anchor="ls")
            bl = max(4, int(round(r["mean_span"] / vmax * bmax)))
            d.rounded_rectangle((xb + 2, cy - 13, xb + 2 + bl, cy + 13), radius=4,
                                fill=rgb(COL["amber"] if hl else COL["bar"]))
            d.text((xb + bl + 16, cy), num(r["mean_span"]), font=F(34, "bold" if hl else "semibold"),
                   fill=rgb(COL["text"]), anchor="lm")
            for xc, key in ((xc60, "ge60"), (xc90, "ge90")):
                v = r.get(key)
                d.text((xc, cy), num(v, missing=env.labels["not_reported"]),
                       font=F(38, "bold" if hl else "semibold"),
                       fill=rgb(COL["amber"] if hl and v is not None else (COL["text"] if v is not None
                                                                          else COL["muted"])), anchor="mm")
        text_block(d, 130, y0 + rh * len(rows) + 14, env.fmt(spec["footnote"]), 22, W - 260, COL["muted"],
                   "regular")
        return np.asarray(pil).copy()


class IdentitySeg(StaticSeg):
    def draw(self):
        env, spec = self.env, self.spec
        idt = env.numbers["identity"]
        rows = idt["rows"]
        total = idt["claims_total"]
        pil, d = card_base(env.fmt(spec["title"]), env.fmt(spec["subtitle"]))
        xv = 130
        cols = [(760, "same"), (1200, "diff"), (1620, "unscored")]
        top_h = 256
        d.text((xv, top_h), spec["col_version"], font=F(26, "semibold"), fill=rgb(COL["muted"]), anchor="la")
        for xc, key in cols:
            for j, ln in enumerate(spec[f"col_{key}"].split("\n")):
                d.text((xc, top_h + 32 * j), ln, font=F(26, "semibold"), fill=rgb(COL["muted"]), anchor="ma")
        best = {}
        for key in ("same", "diff"):
            ratios = [r[f"{key}_{'kept' if key == 'same' else 'apart'}"] / r[f"{key}_scored"] for r in rows]
            best[key] = int(np.argmax(ratios))
        y0, rh = 336, 140
        for k, r in enumerate(rows):
            top = y0 + k * rh
            cy = top + rh // 2
            hl = r.get("highlight")
            if hl:
                d.rounded_rectangle((100, top + 6, W - 100, top + rh - 6), radius=10, fill=rgb(COL["panel2"]))
                d.rectangle((100, top + 6, 106, top + rh - 6), fill=rgb(COL["amber"]))
            elif k:
                d.line([(110, top), (W - 110, top)], fill=rgb(COL["sep"]), width=1)
            d.text((xv, cy), r["name"], font=F(48, "bold"), fill=rgb(COL["amber"] if hl else COL["text"]),
                   anchor="lm")
            for xc, key in cols[:2]:
                good = r["same_kept"] if key == "same" else r["diff_apart"]
                n = r[f"{key}_scored"]
                isbest = best[key] == k
                tc = COL["amber"] if isbest else COL["text"]
                d.text((xc, cy - 14), f"{good} / {n}", font=F(54, "bold" if isbest else "semibold"), fill=rgb(tc),
                       anchor="ms")
                bw = 280
                d.rounded_rectangle((xc - bw // 2, cy + 6, xc + bw // 2, cy + 16), radius=4, fill=rgb(COL["track"]))
                d.rounded_rectangle((xc - bw // 2, cy + 6, xc - bw // 2 + max(6, int(bw * good / n)), cy + 16),
                                    radius=4, fill=rgb(COL["amber"] if isbest else COL["bar"]))
                d.text((xc, cy + 48), f"{100 * good / n:.0f}%" + ("  best" if isbest else ""),
                       font=F(24, "semibold" if isbest else "regular"),
                       fill=rgb(COL["amber"] if isbest else COL["muted"]), anchor="ms")
            uns = total - r["same_scored"] - r["diff_scored"]
            d.text((cols[2][0], cy), num(uns), font=F(48, "semibold"), fill=rgb(COL["muted"]), anchor="mm")
        text_block(d, 130, y0 + rh * len(rows) + 22, env.fmt(spec["footnote"]), 24, W - 260, COL["muted"],
                   "regular")
        return np.asarray(pil).copy()


class NudtSeg(StaticSeg):
    def draw(self):
        env, spec = self.env, self.spec
        use, code = nudt_values(env.numbers["nudt"], env.labels)
        pil, d = card_base(env.fmt(spec["title"]), env.fmt(spec["subtitle"]))
        chip(d, W - 130, 130, code[0].upper() + code[1:], 28, None, COL["amber"], weight="semibold", side="right",
             outline=COL["amber"], pad_x=18, pad_y=10)
        tiles = [(130, spec["tile_snr"], use["snr_le3"], True), (990, spec["tile_all"], use["all20"], False)]
        tw, top, th = 800, 262, 440
        for x, title, vals, rank in tiles:
            d.rounded_rectangle((x, top, x + tw, top + th), radius=16, fill=rgb(COL["panel"]),
                                outline=rgb(COL["line"]), width=2)
            d.text((x + 44, top + 34), env.fmt(title), font=F(34, "semibold"), fill=rgb(COL["text"]), anchor="la")
            for k, (lab, key, hint) in enumerate((("Pd", "pd", "higher is better"), ("Fa", "fa", "lower is better"))):
                xx = x + 44 + k * 380
                d.text((xx, top + 120), lab, font=F(30, "semibold"), fill=rgb(COL["muted"]), anchor="la")
                d.text((xx, top + 160), num(vals[key], 2), font=F(100, "bold"), fill=rgb(COL["text"]), anchor="la")
                d.text((xx, top + 300), hint, font=F(24, "regular"), fill=rgb(COL["muted"]), anchor="la")
            if rank and use.get("rank_snr_le3_pd"):
                chip(d, x + 44, top + 380, env.fmt(spec["rank_text"]), 32, COL["amber"], COL["bg"], weight="bold",
                     pad_x=18, pad_y=10)
        text_block(d, 130, top + th + 34, env.fmt(spec["legend"]), 26, W - 260, COL["muted"], "regular")
        return np.asarray(pil).copy()


SEG_TYPES = {
    "title": TitleSeg,
    "section": SectionSeg,
    "clip": ClipSeg,
    "overview": OverviewSeg,
    "pipeline": PipelineSeg,
    "results_length": LengthSeg,
    "results_identity": IdentitySeg,
    "results_nudt": NudtSeg,
    "closing": ClosingSeg,
}


class Env:
    def __init__(self, numbers: dict, captions: dict):
        self.numbers = numbers
        self.labels = captions["labels"]
        self.sections = captions["sections"]
        self.ctx = build_context(numbers, self.labels)
        self.notes: list[str] = []
        self._header = {}
        self._band = {}

    def fmt(self, s: str) -> str:
        return s.format_map(self.ctx)

    def header(self, text: str, tag: str | None) -> np.ndarray:
        key = (text, tag)
        if key not in self._header:
            pil = Image.new("RGB", (W, HEADER_H), rgb(COL["bg"]))
            d = ImageDraw.Draw(pil)
            d.line([(0, HEADER_H - 1), (W, HEADER_H - 1)], fill=rgb(COL["line"]), width=1)
            _, x1 = chip(d, 32, HEADER_H // 2, self.labels["badge"].upper(), 24, COL["amber"], COL["bg"],
                         weight="bold", pad_x=14, pad_y=8)
            if text:
                d.text((x1 + 22, HEADER_H // 2), text, font=F(28, "semibold"), fill=rgb(COL["text"]), anchor="lm")
            if tag:
                chip(d, W - 32, HEADER_H // 2, tag, 24, COL["panel2"], COL["ice"], weight="semibold", side="right",
                     outline=COL["line"], pad_x=14, pad_y=7)
            else:
                d.text((W - 32, HEADER_H // 2), self.labels["corner_right"], font=F(24, "regular"),
                       fill=rgb(COL["muted"]), anchor="rm")
            self._header[key] = np.asarray(pil).copy()
        return self._header[key]

    def band(self, text: str | None) -> np.ndarray:
        if text not in self._band:
            pil = Image.new("RGB", (W, BAND_H), rgb(COL["panel"]))
            d = ImageDraw.Draw(pil)
            d.line([(0, 0), (W, 0)], fill=rgb(COL["line"]), width=2)
            if text:
                x, max_w = 104, W - 104 - 96
                for size in (46, 42, 40, 38, 36):
                    lines = wrap(text, size, max_w, "semibold", "bold")
                    if len(lines) <= 2:
                        break
                if len(lines) > 2:
                    self.notes.append(f"caption needs {len(lines)} lines at 36 px: {text!r}")
                if len(lines) == 2:
                    mw = max_w
                    while mw > 400:
                        trial = wrap(text, size, mw - 20, "semibold", "bold")
                        if len(trial) > 2:
                            break
                        mw -= 20
                        lines = trial
                lh = int(round(size * 1.3))
                f = F(size, "semibold")
                asc = -f.getbbox("Ag", anchor="ls")[1]
                desc = f.getbbox("Ag", anchor="ls")[3]
                block = asc + (len(lines) - 1) * lh + desc
                base0 = (BAND_H - block) / 2 + asc
                d.rectangle((60, (BAND_H - block) / 2 - 4, 66, (BAND_H + block) / 2 + 4), fill=rgb(COL["amber"]))
                draw_lines(d, x, base0, lines, size, lh, "#F4F7FA", "semibold", "bold")
            self._band[text] = np.asarray(pil).copy()
        return self._band[text]


def load_segments(env: Env, captions: dict) -> list[Seg]:
    segs = []
    for spec in captions["segments"]:
        if spec.get("enabled", True) is False:
            continue
        segs.append(SEG_TYPES[spec["type"]](spec, env))
    return segs


def compose(env: Env, seg: Seg, i: int) -> np.ndarray:
    fr = seg.content(i)
    if seg.band:
        fr[CY1:] = env.band(seg.caption_at(i))
    a = seg.alpha(i)
    if a < 1:
        sub = fr[HEADER_H:].astype(np.float32)
        fr[HEADER_H:] = (sub * a + BG * (1 - a)).astype(np.uint8)
    fr[:HEADER_H] = env.header(seg.header_text, seg.tag)
    return fr


def timeline(segs: list[Seg]) -> list[dict]:
    out, t = [], 0
    for k, s in enumerate(segs):
        out.append({
            "index": k,
            "type": s.type,
            "section": s.section,
            "name": s.header_text or "Title",
            "source": s.spec.get("source", ""),
            "start_frame": t,
            "start": fmt_time(t / FPS),
            "duration_s": round(s.n / FPS, 2),
        })
        t += s.n
    return out


def fmt_time(sec: float) -> str:
    m = int(sec // 60)
    return f"{m}:{sec - 60 * m:04.1f}"


def preview_index(seg: Seg) -> int:
    if seg.type == "clip" and seg.spec.get("fps", 0) >= 30:
        return int(seg.n * 0.42)
    if seg.type == "title":
        return int(seg.n * 0.7)
    return int(seg.n * 0.62)


def preview_name(k: int, seg: Seg) -> str:
    tag = seg.type
    if seg.type == "clip":
        tag = Path(seg.spec["source"]).stem
    return f"{k:02d}_s{seg.section or 0}_{tag}.png"


def render_stills(env: Env, segs: list[Seg], only: list[int] | None):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    for k, s in enumerate(segs):
        if only and k not in only:
            continue
        img = compose(env, s, preview_index(s))
        Image.fromarray(img).save(PREVIEW / preview_name(k, s))
        s.close()
        print("still", preview_name(k, s))


def render_video(env: Env, segs: list[Seg], out: Path):
    tmp = out.with_name(out.stem + ".partial.mp4")
    wr = imageio_ffmpeg.write_frames(str(tmp), (W, H), fps=FPS, codec="libx264", pix_fmt_in="rgb24",
                                     pix_fmt_out="yuv420p", quality=None, macro_block_size=1,
                                     ffmpeg_log_level="error",
                                     output_params=["-crf", str(CRF), "-preset", "medium", "-profile:v", "high",
                                                    "-movflags", "+faststart"])
    wr.send(None)
    t0 = time.time()
    total = sum(s.n for s in segs)
    done = 0
    for k, s in enumerate(segs):
        for i in range(s.n):
            wr.send(np.ascontiguousarray(compose(env, s, i)))
        s.close()
        done += s.n
        print(f"segment {k:2d} {s.type:16s} {s.n:5d} frames  ({done}/{total}, {time.time() - t0:.0f} s)", flush=True)
    wr.close()
    if out.exists():
        out.unlink()
    tmp.rename(out)


def extract_previews(segs: list[Seg], tl: list[dict], src: Path):
    PREVIEW.mkdir(parents=True, exist_ok=True)
    for old in PREVIEW.glob("*.png"):
        old.unlink()
    for k, (s, row) in enumerate(zip(segs, tl)):
        t = (row["start_frame"] + preview_index(s)) / FPS
        dst = PREVIEW / preview_name(k, s)
        subprocess.run([FF, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{t:.3f}", "-i", str(src),
                        "-frames:v", "1", str(dst)], check=True)


def probe(path: Path) -> dict:
    r = subprocess.run([FF, "-hide_banner", "-i", str(path)], capture_output=True, text=True, encoding="utf-8",
                       errors="replace")
    s = r.stderr
    dur = re.search(r"Duration: (\d+):(\d+):([\d.]+)", s)
    vid = re.search(r"Video: (\w+) \(([^)]*)\).*?, (\w+)\(.*?, (\d+)x(\d+).*?, ([\d.]+) fps", s)
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    info = {"file": str(path), "bytes": path.stat().st_size, "frames": n}
    if dur:
        info["duration_s"] = round(int(dur.group(1)) * 3600 + int(dur.group(2)) * 60 + float(dur.group(3)), 2)
    if vid:
        info.update(codec=vid.group(1), profile=vid.group(2), pix_fmt=vid.group(3), width=int(vid.group(4)),
                    height=int(vid.group(5)), fps=float(vid.group(6)))
    info["audio"] = "Audio:" in s
    return info


def main():
    ap = argparse.ArgumentParser(description="Render the CIS 5810 Group 28 demo video from numbers.json and "
                                             "captions.json.")
    ap.add_argument("--stills", action="store_true", help="only render one preview frame per segment (no video)")
    ap.add_argument("--only", type=int, nargs="*", help="segment indices for --stills")
    a = ap.parse_args()
    numbers = json.loads((HERE / "numbers.json").read_text(encoding="utf-8"))
    captions = json.loads((HERE / "captions.json").read_text(encoding="utf-8"))
    env = Env(numbers, captions)
    segs = load_segments(env, captions)
    tl = timeline(segs)
    for row in tl:
        print(f"{row['index']:2d}  {row['start']:>7s}  {row['duration_s']:6.2f} s  {row['type']:16s} {row['name']}")
    total = sum(s.n for s in segs) / FPS
    print(f"total {fmt_time(total)} ({total:.2f} s)")
    if a.stills:
        render_stills(env, segs, a.only)
    else:
        render_video(env, segs, OUT)
        (HERE / "timeline.json").write_text(json.dumps(tl, indent=1, ensure_ascii=False), encoding="utf-8")
        extract_previews(segs, tl, OUT)
        print(json.dumps(probe(OUT), indent=1))
    for n in env.notes:
        print("note:", n)


if __name__ == "__main__":
    main()
