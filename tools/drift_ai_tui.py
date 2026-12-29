#!/usr/bin/env python3
"""RX-7 FD3S // Tokyo 7-Story Drift AI Pit-Wall TUI.

A zero-dependency motorsport telemetry & AI training dashboard designed for gamers,
car enthusiasts, and non-coders. Translates real-time RL training and 240 Hz vehicle
dynamics into an FD3S cockpit cluster, 4-corner tire grip heatmap, MoTeC G-G friction
circle, scrolling pedal/steering traces, 7-story tower climb indicator, live Braille
2D floor drift-ribbon minimap, 7-floor scoreboard, and plain-English Pit-Wall Radio.

Modes:
  python3 tools/drift_ai_tui.py --train [extra drift_ai_train args...]
  python3 tools/drift_ai_tui.py --watch-log path/to/training.jsonl
  python3 tools/drift_ai_tui.py --demo [--course 0..6] [--seconds 60]
  python3 tools/drift_ai_tui.py --snapshot path/to/training.jsonl [--plain]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import termios
import time
import tty
from collections import deque
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# True-color ANSI helpers (24-bit Midnight-Club / Initial-D / MoTeC palette)
# ---------------------------------------------------------------------------
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")


def fg(r: int, g: int, b: int) -> str:
    return f"\033[38;2;{r};{g};{b}m"


def bg(r: int, g: int, b: int) -> str:
    return f"\033[48;2;{r};{g};{b}m"


C_BORDER = fg(78, 92, 114)
C_TITLE = fg(245, 248, 255)
C_SUB = fg(148, 163, 184)
C_DIM = fg(96, 110, 130)
C_RED = fg(244, 63, 94)        # FD3S Vintage Red / Redline / Crash
C_AMBER = fg(251, 191, 36)     # Drift gold / Multiplier / Pillar clip
C_GREEN = fg(52, 211, 153)     # Clean run / Throttle / Grip OK
C_CYAN = fg(56, 189, 248)      # Twin-turbo boost / Steering / Ramp
C_MAGENTA = fg(232, 121, 249)  # Rotary Club neon / Drift King tier
C_ORANGE = fg(251, 146, 60)    # Hot rear tires / Pushing hard
C_WHITE = fg(241, 245, 249)
BG_BAR = bg(22, 27, 38)
BG_HI = bg(35, 44, 62)

FLOOR_ORDER_TOP_DOWN = [
    (6, "RF ", "ROOF DECK"),
    (5, "4F ", "P3 SLALOM"),
    (4, "3F ", "P2 NIGHT SHIFT"),
    (3, "2F ", "FIGURE EIGHT"),
    (2, "1F ", "GYMKHANA"),
    (1, "B1F", "B2 PRACTICE"),
    (0, "B2F", "B2 GARAGE"),
]

# Level enum order in C++ (Level::TokyoB2..Level::Slalom) -> tower floor index (0..6)
LEVEL_TO_FLOOR = {0: 0, 1: 6, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}
FLOOR_TO_LEVEL = {v: k for k, v in LEVEL_TO_FLOOR.items()}


def vis_len(s: str) -> int:
    return len(ANSI_RE.sub("", s))


def pad_vis(s: str, width: int) -> str:
    n = vis_len(s)
    if n >= width:
        # Truncate preserving ANSI escapes cleanly.
        out = []
        shown = 0
        i = 0
        while i < len(s) and shown < width:
            if s[i] == "\033":
                m = ANSI_RE.match(s, i)
                if m:
                    out.append(m.group(0))
                    i = m.end()
                    continue
            out.append(s[i])
            shown += 1
            i += 1
        out.append(RESET)
        return "".join(out)
    return s + " " * (width - n)


def fmt_int(v: float) -> str:
    return f"{int(round(v)):,}"


def fmt_time(sec: float) -> str:
    sec = max(0, int(sec))
    m, s = divmod(sec, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def bar(frac: float, width: int, color: str, empty_ch: str = "░", fill_ch: str = "█") -> str:
    f = max(0.0, min(1.0, frac))
    filled = int(round(f * width))
    return f"{color}{fill_ch * filled}{C_DIM}{empty_ch * (width - filled)}{RESET}"


def box_panel(title: str, lines: list[str], width: int, height: int,
              accent: str = C_BORDER, title_color: str = C_TITLE) -> list[str]:
    inner_w = max(2, width - 2)
    inner_h = max(1, height - 2)
    t_vis = vis_len(title)
    dash_len = max(0, inner_w - t_vis - 3)
    top = f"{accent}╭─ {title_color}{BOLD}{title}{RESET}{accent} {'─' * dash_len}╮{RESET}"
    body = []
    for idx in range(inner_h):
        content = lines[idx] if idx < len(lines) else ""
        body.append(f"{accent}│{RESET}{pad_vis(content, inner_w)}{accent}│{RESET}")
    bot = f"{accent}╰{'─' * inner_w}╯{RESET}"
    return [top, *body, bot]


# ---------------------------------------------------------------------------
# Motorsport / Gamer Skill Rating & Plain-English Translation
# ---------------------------------------------------------------------------
def compute_license_rating(courses: list[dict[str, Any]]) -> tuple[int, str, str, str]:
    """Maps 7-course performance into an intuitive 0-1000 Drift License Rating."""
    if not courses:
        return 0, "WARMING UP", C_SUB, "Starting the 13B-REW rotary engine..."
    n = len(courses)
    mean_pps = sum(c.get("pts_s", 0.0) for c in courses) / n
    mean_flrs = sum(c.get("flrs", 1) for c in courses) / n
    tot_imp = sum(c.get("imp", 0) for c in courses)
    mean_circ = sum(c.get("circ", 0.0) for c in courses) / n
    mean_jitr = sum(c.get("jitr", 0.25) for c in courses) / n

    # Speed/score power (0..540) + tower climbing (0..220) + clean driving (0..160) + smoothness (0..80)
    score_pts = min(540.0, (mean_pps / 480.0) * 540.0)
    floor_pts = min(220.0, ((mean_flrs - 1.0) / 3.0) * 220.0)
    clean_pts = max(0.0, 160.0 - tot_imp * 22.0 - mean_circ * 10.0)
    smooth_pts = max(0.0, min(80.0, (0.35 - mean_jitr) / 0.22 * 80.0))
    rating = int(round(max(0.0, min(1000.0, score_pts + floor_pts + clean_pts + smooth_pts))))

    if rating >= 850:
        return rating, "DRIFT KING", C_MAGENTA, "Shredding the 7-story tower cleanly at pro speed!"
    if rating >= 700:
        return rating, "D1 PRO", C_AMBER, "Chaining multi-floor high-speed slides with silky wheel control"
    if rating >= 500:
        return rating, "PRO-AM", C_GREEN, "Sweeping 50+ km/h drifts and climbing multiple floors cleanly"
    if rating >= 300:
        return rating, "TOUGE", C_CYAN, "Connecting long slides across bays and attacking the ramps"
    if rating >= 150:
        return rating, "STREET", C_WHITE, "Holding steady drift angles and avoiding walls & circles"
    return rating, "ROOKIE", C_SUB, "Learning throttle control, countersteer, and garage layout"


def translate_steering_feel(jitr: float) -> tuple[str, str]:
    if jitr <= 0.14:
        return "SILKY PRO", C_GREEN
    if jitr <= 0.24:
        return "CRISP", C_CYAN
    if jitr <= 0.35:
        return "BUSY", C_AMBER
    return "CHOPPY", C_RED


def translate_driving_style(sig: float) -> tuple[str, str]:
    if sig >= 0.45:
        return "EXPLORING WILD LINES", C_CYAN
    if sig >= 0.28:
        return "TESTING NEW ANGLES", C_AMBER
    if sig >= 0.16:
        return "LOCKING IN CONSISTENCY", C_GREEN
    return "DIALED IN (RACE SPEC)", C_MAGENTA


def translate_learning_pace(kl: float, clip: float, kl_stop: int) -> tuple[str, str]:
    if kl_stop:
        return "SAFETY CUT (PROTECTING SKILL)", C_AMBER
    if kl > 0.025 or clip > 0.28:
        return "PUSHING HARD (FAST SHIFTS)", C_ORANGE
    if kl < 0.002 and clip < 0.01:
        return "FINE-TUNING DETAILS", C_CYAN
    return "SMOOTH & STEADY PROGRESS", C_GREEN


# ---------------------------------------------------------------------------
# Braille Sub-Pixel Canvas (for 2D Floor Map & Learning Curve Sparkline)
# ---------------------------------------------------------------------------
# Unicode Braille cell is 2 columns x 4 rows of dots: bit positions per (dx, dy)
BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)


class BrailleCanvas:
    def __init__(self, char_w: int, char_h: int) -> None:
        self.cw = max(4, char_w)
        self.ch = max(2, char_h)
        self.pw = self.cw * 2
        self.ph = self.ch * 4
        self.bits = [[0] * self.cw for _ in range(self.ch)]
        self.colors: list[list[str]] = [[""] * self.cw for _ in range(self.ch)]
        self.overlays: dict[tuple[int, int], tuple[str, str]] = {}

    def set_px(self, x: int, y: int, color: str = "") -> None:
        if 0 <= x < self.pw and 0 <= y < self.ph:
            cx, dx = divmod(x, 2)
            cy, dy = divmod(y, 4)
            self.bits[cy][cx] |= BRAILLE_BITS[dy][dx]
            if color:
                self.colors[cy][cx] = color

    def line(self, x0: int, y0: int, x1: int, y1: int, color: str = "") -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            t = i / steps
            self.set_px(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)), color)

    def put_char(self, cx: int, cy: int, ch: str, color: str = "") -> None:
        if 0 <= cx < self.cw and 0 <= cy < self.ch:
            self.overlays[(cx, cy)] = (ch, color)

    def render(self, default_color: str = C_CYAN) -> list[str]:
        rows: list[str] = []
        for cy in range(self.ch):
            parts: list[str] = []
            for cx in range(self.cw):
                if (cx, cy) in self.overlays:
                    ch, col = self.overlays[(cx, cy)]
                    parts.append(f"{col}{ch}{RESET}")
                else:
                    b = self.bits[cy][cx]
                    if b == 0:
                        parts.append(" ")
                    else:
                        col = self.colors[cy][cx] or default_color
                        parts.append(f"{col}{chr(0x2800 + b)}{RESET}")
            rows.append("".join(parts))
        return rows


# ---------------------------------------------------------------------------
# Telemetry State Container
# ---------------------------------------------------------------------------
class PitWallState:
    def __init__(self, mode_label: str) -> None:
        self.mode_label = mode_label
        self.meta: dict[str, Any] = {}
        self.floors_by_idx: dict[int, dict[str, Any]] = {}
        self.ramps: list[dict[str, Any]] = []
        self.half_x = 84.0
        self.half_y = 62.0

        self.upd = 0
        self.total_updates = 1
        self.wall_s = 0.0
        self.sps = 0.0
        self.ev = 0.0
        self.kl_k3 = 0.0
        self.kl_stop = 0
        self.clip_frac = 0.0
        self.v_loss = 0.0
        self.sig = [0.6, 0.55, 0.5]
        self.steer_rms = 0.20
        self.crashes = 0
        self.ramps_entered = 0
        self.fchg_batch = 0
        self.plr = [1.0 / 7.0] * 7
        self.phase = "ppo"

        self.courses: list[dict[str, Any]] = []
        self.best_mean_pps = 0.0
        self.prev_mean_pps = 0.0
        self.best_rating = 0
        self.pb_flash_until = 0.0
        self.score_history: list[float] = []
        self.rating_history: list[int] = []

        self.demo_trace: list[dict[str, Any]] = []
        self.trace_idx = 0
        self.paused = False
        self.focus_floor: int | None = None  # None = auto-follow car

        self.radio: deque[tuple[str, str, str]] = deque(maxlen=6)
        self.push_radio("00:00", C_CYAN, "Pit Wall online — 13B-REW warmed up, waiting for first lap data...")
        self.first_multifloor_announced = False
        self.first_roof_announced = False
        self.first_clean7_announced = False
        self.last_trace_floor = -1
        self.finished = False

    def push_radio(self, ts: str, color: str, msg: str) -> None:
        if self.radio and self.radio[-1][2] == msg:
            return
        self.radio.append((ts, color, msg))

    def ingest_record(self, rec: dict[str, Any]) -> None:
        rtype = rec.get("type")
        if rtype == "meta":
            self.meta = rec
            self.total_updates = max(1, int(rec.get("updates", 1)))
            self.half_x = float(rec.get("half_x", 84.0))
            self.half_y = float(rec.get("half_y", 62.0))
            self.ramps = list(rec.get("ramps", []))
            for fl in rec.get("floors", []):
                self.floors_by_idx[int(fl["idx"])] = fl
            self.push_radio(
                "00:00",
                C_GREEN,
                f"Loaded 7-story Tokyo Tower ({int(self.half_x*2)}m x {int(self.half_y*2)}m) • "
                f"{rec.get('envs', 70)} virtual RX-7s training across {rec.get('threads', 1)} CPU cores!",
            )
        elif rtype == "update":
            self.upd = int(rec.get("upd", self.upd))
            self.total_updates = max(1, int(rec.get("total", self.total_updates)))
            self.wall_s = float(rec.get("wall_s", self.wall_s))
            self.sps = float(rec.get("sps", self.sps))
            self.ev = float(rec.get("ev", self.ev))
            self.kl_k3 = float(rec.get("kl_k3", self.kl_k3))
            self.kl_stop = int(rec.get("kl_stop", 0))
            self.clip_frac = float(rec.get("clip_frac", self.clip_frac))
            self.v_loss = float(rec.get("v_loss", self.v_loss))
            if "sig" in rec:
                self.sig = list(rec["sig"])
            self.steer_rms = float(rec.get("steer_rms", self.steer_rms))
            self.crashes = int(rec.get("crashes", self.crashes))
            self.ramps_entered = int(rec.get("ramps", self.ramps_entered))
            self.fchg_batch = int(rec.get("fchg", self.fchg_batch))
            if "plr" in rec:
                self.plr = list(rec["plr"])
            if self.kl_stop:
                self.push_radio(
                    fmt_time(self.wall_s),
                    C_AMBER,
                    "Safety cut engaged: eased off update step to protect the AI's driving skill.",
                )
        elif rtype == "eval":
            self.phase = str(rec.get("phase", self.phase))
            self.wall_s = float(rec.get("wall_s", self.wall_s))
            if self.phase == "es_polish":
                self.upd = int(rec.get("step", self.upd))
                self.total_updates = max(1, int(rec.get("total", self.total_updates)))
            courses = list(rec.get("courses", []))
            if courses:
                self.courses = courses
                mean_pps = sum(c.get("pts_s", 0.0) for c in courses) / len(courses)
                mean_score = sum(c.get("score", 0.0) for c in courses) / len(courses)
                tot_imp = sum(c.get("imp", 0) for c in courses)
                max_flrs = max(c.get("flrs", 1) for c in courses)
                rf = next((c for c in courses if c.get("code") == "RF"), None)

                self.score_history.append(mean_score)
                rating, tier, _, _ = compute_license_rating(courses)
                self.rating_history.append(rating)
                ts = fmt_time(self.wall_s)

                if mean_pps > self.best_mean_pps + 5.0:
                    delta = mean_pps - self.best_mean_pps
                    self.prev_mean_pps = self.best_mean_pps
                    self.best_mean_pps = mean_pps
                    self.best_rating = max(self.best_rating, rating)
                    self.pb_flash_until = time.monotonic() + 6.0
                    self.push_radio(
                        ts,
                        C_AMBER,
                        f"★ NEW PERSONAL BEST! 7-floor avg {fmt_int(mean_score)} pts "
                        f"({mean_pps:.0f} pts/s, +{delta:.0f}) • Rank: {tier} ({rating}/1000)",
                    )
                if max_flrs >= 3 and not self.first_multifloor_announced:
                    self.first_multifloor_announced = True
                    self.push_radio(
                        ts,
                        C_CYAN,
                        f"⬆ TOWER CLIMB UNLOCKED! AI chained {max_flrs} floors in one run!",
                    )
                if rf and rf.get("flrs", 1) >= 2 and rf.get("imp", 1) == 0 and not self.first_roof_announced:
                    self.first_roof_announced = True
                    self.push_radio(
                        ts,
                        C_MAGENTA,
                        f"🏁 ROOF DECK CONQUERED! Clean downhill descent across {rf['flrs']} stories ({fmt_int(rf['score'])} pts)!",
                    )
                if tot_imp == 0 and mean_score >= 5000 and not self.first_clean7_announced:
                    self.first_clean7_announced = True
                    self.push_radio(
                        ts,
                        C_GREEN,
                        "✦ FLAWLESS 7-COURSE SWEEP! Zero wall crashes across every floor in the tower!",
                    )
            trace = rec.get("demo_trace")
            if trace:
                self.demo_trace = trace
                self.trace_idx = 0
                self.last_trace_floor = -1

    def ingest_demo_payload(self, payload: dict[str, Any]) -> None:
        self.half_x = float(payload.get("half_x", 84.0))
        self.half_y = float(payload.get("half_y", 62.0))
        self.ramps = list(payload.get("ramps", []))
        for fl in payload.get("floors", []):
            self.floors_by_idx[int(fl["idx"])] = fl
        self.courses = list(payload.get("courses", []))
        self.demo_trace = list(payload.get("trace", []))
        self.trace_idx = 0
        self.last_trace_floor = -1
        if self.courses:
            mean_score = sum(c.get("score", 0.0) for c in self.courses) / len(self.courses)
            mean_pps = sum(c.get("pts_s", 0.0) for c in self.courses) / len(self.courses)
            self.best_mean_pps = mean_pps
            self.score_history = [mean_score * (0.05 + 0.95 * (i / 15.0) ** 1.3) for i in range(16)]
            rating, tier, _, _ = compute_license_rating(self.courses)
            self.best_rating = rating
            self.ev = 0.93
            self.sig = [0.14, 0.12, 0.10]
            self.steer_rms = sum(c.get("jitr", 0.12) for c in self.courses) / len(self.courses)
            self.push_radio(
                "LIVE",
                C_GREEN,
                f"Live Demo loaded — {tier} ({rating}/1000) • 7-floor avg {fmt_int(mean_score)} pts!",
            )

    def current_frame(self) -> dict[str, Any]:
        if not self.demo_trace:
            return {
                "t": 0.0, "x": -33.0, "y": -19.0, "fl": 0, "rmp": -1, "yaw": 0.0,
                "kmh": 0.0, "rpm": 900.0, "g": 1, "bst": 0.0, "beta": 0.0,
                "st": 0.0, "th": 0.0, "br": 0.0, "hb": 0,
                "u": [0.0, 0.0, 0.0, 0.0], "ax": 0.0, "ay": 0.0,
                "cmb": 0.0, "tot": 0.0, "m": 1.0, "dr": 0, "cl": 0, "ci": 0, "fc": 0, "vm": 1,
            }
        return self.demo_trace[self.trace_idx % len(self.demo_trace)]

    def advance_replay(self) -> None:
        if not self.demo_trace or self.paused:
            return
        self.trace_idx = (self.trace_idx + 1) % len(self.demo_trace)
        fr = self.demo_trace[self.trace_idx]
        fl = int(fr.get("fl", 0))
        if self.last_trace_floor >= 0 and fl != self.last_trace_floor:
            src_code = self.floors_by_idx.get(self.last_trace_floor, {}).get("code", f"F{self.last_trace_floor}")
            dst_code = self.floors_by_idx.get(fl, {}).get("code", f"F{fl}")
            arrow = "⬆" if fl > self.last_trace_floor else "⬇"
            self.push_radio(
                f"t={fr['t']:04.1f}s",
                C_CYAN,
                f"{arrow} LIVE RUN: {src_code} → {dst_code}! Chain x{fr['m']:.1f} (+{fmt_int(fr['cmb'])} pts)",
            )
        self.last_trace_floor = fl


# ---------------------------------------------------------------------------
# Widget Renderers
# ---------------------------------------------------------------------------
def render_cockpit(st: PitWallState, w: int, h: int) -> list[str]:
    fr = st.current_frame()
    iw = max(24, w - 2)
    lines: list[str] = []

    rpm = float(fr.get("rpm", 900.0))
    gear = int(fr.get("g", 1))
    kmh = float(fr.get("kmh", 0.0))
    boost_psi = float(fr.get("bst", 0.0)) * 10.0  # FD3S twin-turbo 10-8-10 psi sequence
    beta = float(fr.get("beta", 0.0))
    abs_beta = abs(beta)
    combo = float(fr.get("cmb", 0.0))
    mult = float(fr.get("m", 1.0))
    fc = int(fr.get("fc", 0))
    dr = int(fr.get("dr", 0))
    cl = int(fr.get("cl", 0))
    ci = int(fr.get("ci", 0))
    u = fr.get("u", [0.0, 0.0, 0.0, 0.0])
    ax_g = float(fr.get("ax", 0.0))
    ay_g = float(fr.get("ay", 0.0))

    # 1. Rotary Tachometer & Gear
    rpm_col = C_RED if rpm >= 7800 else (C_AMBER if rpm >= 6000 else C_GREEN)
    gear_str = "R" if gear < 0 else str(gear)
    lines.append(f" {C_SUB}13B-REW ROTARY{RESET}   {C_WHITE}{BOLD}GEAR [{C_AMBER}{gear_str}{C_WHITE}]{RESET}")
    tw = max(10, iw - 12)
    lines.append(f" {bar(rpm / 9000.0, tw, rpm_col)} {rpm_col}{BOLD}{int(rpm):4d}{RESET}{C_DIM}RPM{RESET}")

    # 2. Speed & Sequential Twin-Turbo Boost (FD3S 4,500 RPM secondary turbo handoff!)
    turbo_tag = f"{C_CYAN}TWIN{RESET}" if rpm >= 4500 else f"{C_SUB}PRIM{RESET}"
    lines.append(f" {C_WHITE}{BOLD}{kmh:5.1f} KM/H{RESET}   {C_SUB}TURBO:{RESET} {turbo_tag}")
    bw = max(10, iw - 12)
    bst_col = C_CYAN if boost_psi >= 6.5 else C_SUB
    lines.append(f" {bar(boost_psi / 10.0, bw, bst_col)} {bst_col}{boost_psi:4.1f}{RESET}{C_DIM}PSI{RESET}")
    lines.append("")

    # 3. Swept Drift Slip-Angle Gauge & Live Status Banner
    if ci:
        tag = f"{C_RED}{BOLD}⚠ CIRCLING!{RESET}"
    elif cl:
        tag = f"{C_AMBER}{BOLD}★ PILLAR CLIP!{RESET}"
    elif dr:
        tag = f"{C_GREEN}{BOLD}DRIFTING{RESET}"
    else:
        tag = f"{C_SUB}GRIPPING{RESET}"
    lines.append(f" {C_SUB}SLIP{RESET} {C_AMBER}{BOLD}{abs_beta:4.1f}°{RESET}  {tag}")

    # Centered slip bar: tail left / right
    gw = max(15, iw - 2)
    half_g = gw // 2
    norm_b = max(-1.0, min(1.0, beta / 65.0))
    fill_n = int(round(abs(norm_b) * half_g))
    if norm_b < 0:  # left drift (tail right)
        left_s = f"{C_DIM}{'░' * half_g}"
        right_s = f"{C_AMBER if not ci else C_RED}{'█' * fill_n}{C_DIM}{'░' * (half_g - fill_n)}"
    else:
        left_s = f"{C_DIM}{'░' * (half_g - fill_n)}{C_AMBER if not ci else C_RED}{'█' * fill_n}"
        right_s = f"{C_DIM}{'░' * half_g}"
    lines.append(f" {left_s}{C_WHITE}│{right_s}{RESET}")

    fl_tag = f" {C_CYAN}+{fc}F{RESET}" if fc > 0 else ""
    lines.append(f" {C_WHITE}COMBO {C_AMBER}{BOLD}+{fmt_int(combo)}{RESET}  {C_GREEN}{BOLD}X{mult:.1f}{RESET}{fl_tag}")
    lines.append("")

    # 4. 4-Corner Tire Grip Heatmap + MoTeC G-G Friction Circle side-by-side
    def tire_col(val: float) -> tuple[str, str]:
        if val >= 0.98:
            return C_RED, "!"
        if val >= 0.80:
            return C_ORANGE, "*"
        if val >= 0.50:
            return C_AMBER, " "
        return C_GREEN, " "

    g_mag = math.hypot(ax_g, ay_g)
    tb_w = max(5, iw - 20)
    left_col_w = tb_w + 5  # " FL " (4) + bar(tb_w) + icon(1)
    lines.append(f"{pad_vis(f' {C_SUB}4-TIRE GRIP{RESET}', left_col_w)} {C_SUB}G-FORCE {g_mag:.1f}G{RESET}")

    gx = max(0, min(6, int(round(3.0 + (ay_g / 1.4) * 3.0))))
    gy = max(0, min(4, int(round(2.0 - (ax_g / 1.4) * 2.0))))
    gg_rows = []
    for r_i in range(5):
        row_chars = []
        for c_i in range(7):
            if r_i == gy and c_i == gx:
                row_chars.append(f"{C_AMBER}{BOLD}●{RESET}")
            elif r_i == 2 and c_i == 3:
                row_chars.append(f"{C_DIM}+{RESET}")
            elif r_i == 2 or c_i == 3:
                row_chars.append(f"{C_DIM}·{RESET}")
            else:
                row_chars.append(" ")
        gg_rows.append(f"{C_BORDER}│{''.join(row_chars)}{C_BORDER}│{RESET}")

    tire_labels = [("FL", u[0]), ("FR", u[1]), ("RL", u[2]), ("RR", u[3])]
    for idx, (lbl, val) in enumerate(tire_labels):
        tc, icon = tire_col(val)
        ltxt = f" {C_SUB}{lbl}{RESET} {bar(val, tb_w, tc)}{tc}{icon}{RESET}"
        lines.append(f"{pad_vis(ltxt, left_col_w)} {gg_rows[idx]}")
    legend = f" {C_GREEN}Grn{C_DIM}=Grip {C_RED}Red!{C_DIM}=Smoke{RESET}"
    lines.append(f"{pad_vis(legend, left_col_w)} {gg_rows[4]}")
    lines.append("")

    # 5. Scrolling F1 / iRacing Pedal & Countersteer Oscilloscope
    trace_w = max(12, iw - 6)
    n_tr = len(st.demo_trace)
    window: list[dict[str, Any]] = []
    if n_tr > 0:
        for back in range(trace_w - 1, -1, -1):
            window.append(st.demo_trace[(st.trace_idx - back) % n_tr])
    blocks = "▁▂▃▄▅▆▇█"
    gas_s = []
    brk_s = []
    str_s = []
    for f in window:
        th = max(0.0, min(1.0, float(f.get("th", 0.0))))
        br = max(0.0, min(1.0, float(f.get("br", 0.0))))
        sv = max(-1.0, min(1.0, float(f.get("st", 0.0))))
        hb = int(f.get("hb", 0))
        gas_s.append(blocks[min(7, int(th * 7.99))])
        brk_s.append(blocks[min(7, int(br * 7.99))])
        if hb:
            str_s.append(f"{C_AMBER}H{C_CYAN}")
        elif sv < -0.35:
            str_s.append("◢")
        elif sv > 0.35:
            str_s.append("◣")
        elif sv < -0.12:
            str_s.append("╱")
        elif sv > 0.12:
            str_s.append("╲")
        else:
            str_s.append("─")

    lines.append(f" {C_SUB}LIVE PEDALS & COUNTERSTEER{RESET}")
    lines.append(f" {C_GREEN}GAS {''.join(gas_s)}{RESET}")
    lines.append(f" {C_RED}BRK {''.join(brk_s)}{RESET}")
    lines.append(f" {C_CYAN}STR {''.join(str_s)}{RESET}")
    feel_txt, feel_col = translate_steering_feel(st.steer_rms)
    hb_txt = f"{C_AMBER}{BOLD}PULLING{RESET}" if fr.get("hb", 0) else f"{C_DIM}OFF{RESET}"
    lines.append(f" {C_SUB}WHEEL:{RESET} {feel_col}{BOLD}{feel_txt}{RESET}  {C_SUB}E-BRAKE:{RESET} {hb_txt}")

    return box_panel("LIVE RX-7 FD3S COCKPIT", lines, w, h, C_BORDER, C_RED)


def render_tower_and_map(st: PitWallState, w: int, h: int) -> list[str]:
    fr = st.current_frame()
    car_fl = int(fr.get("fl", 0))
    view_fl = car_fl if st.focus_floor is None else st.focus_floor
    vmask = int(fr.get("vm", 1 << car_fl))
    on_ramp = int(fr.get("rmp", -1)) >= 0
    iw = max(24, w - 2)
    ih = max(8, h - 2)

    # Left sub-column: 7-story elevator bar (19 cols), Right sub-column: Braille 2D floor map
    elev_w = 19 if iw >= 42 else 12
    map_w = max(14, iw - elev_w - 2)
    map_h = max(6, ih - 2)

    # Build 2D Braille minimap of `view_fl`
    canvas = BrailleCanvas(map_w, map_h)
    hx = st.half_x
    hy = st.half_y

    def to_px(x: float, y: float) -> tuple[int, int]:
        px = int(round(((x + hx) / (2.0 * hx)) * (canvas.pw - 3))) + 1
        py = int(round(((hy - y) / (2.0 * hy)) * (canvas.ph - 3))) + 1
        return max(0, min(canvas.pw - 1, px)), max(0, min(canvas.ph - 1, py))

    # Draw outer walls
    canvas.line(0, 0, canvas.pw - 1, 0, C_DIM)
    canvas.line(0, canvas.ph - 1, canvas.pw - 1, canvas.ph - 1, C_DIM)
    canvas.line(0, 0, 0, canvas.ph - 1, C_DIM)
    canvas.line(canvas.pw - 1, 0, canvas.pw - 1, canvas.ph - 1, C_DIM)

    # Draw East / West connecting ramp chutes on this floor
    for r in st.ramps:
        if r["lo"] == view_fl or r["hi"] == view_fl:
            is_up = r["lo"] == view_fl
            rcol = C_GREEN if is_up else C_CYAN
            x0, y0 = to_px(r["min_x"], r["high_y"])
            x1, y1 = to_px(r["max_x"], r["low_y"])
            ya, yb = min(y0, y1), max(y0, y1)
            xa, xb = min(x0, x1), max(x0, x1)
            canvas.line(xa, ya, xa, yb, rcol)
            canvas.line(xb, ya, xb, yb, rcol)
            # Mark open entrance portal
            open_y = r["low_y"] if is_up else r["high_y"]
            mx, my = to_px(0.5 * (r["min_x"] + r["max_x"]), open_y)
            canvas.put_char(mx // 2, my // 4, "▲" if is_up else "▼", rcol)

    # Draw pillars on this floor
    fl_info = st.floors_by_idx.get(view_fl, {})
    for px_w, py_w in fl_info.get("pillars", []):
        px, py = to_px(px_w, py_w)
        canvas.set_px(px, py, C_SUB)

    # Draw fading 30-frame drift ribbon on this floor
    n_tr = len(st.demo_trace)
    if n_tr > 0:
        prev_pt: tuple[int, int] | None = None
        for back in range(36, -1, -1):
            f = st.demo_trace[(st.trace_idx - back) % n_tr]
            if int(f.get("fl", -1)) != view_fl:
                prev_pt = None
                continue
            pt = to_px(float(f["x"]), float(f["y"]))
            if int(f.get("ci", 0)):
                col = C_RED
            elif int(f.get("cl", 0)):
                col = C_MAGENTA
            elif int(f.get("dr", 0)):
                col = C_AMBER if back < 18 else C_ORANGE
            else:
                col = C_CYAN if back < 18 else C_DIM
            if prev_pt is not None and abs(pt[0] - prev_pt[0]) + abs(pt[1] - prev_pt[1]) < 24:
                canvas.line(prev_pt[0], prev_pt[1], pt[0], pt[1], col)
            else:
                canvas.set_px(pt[0], pt[1], col)
            prev_pt = pt

        # Draw RX-7 car marker if on viewed floor
        if car_fl == view_fl:
            cx, cy = to_px(float(fr["x"]), float(fr["y"]))
            yaw = float(fr.get("yaw", 0.0))
            dirs = ["▸", "◥", "▲", "◤", "◂", "◣", "▼", "◢"]
            di = int(round((yaw % (2.0 * math.pi)) / (math.pi / 4.0))) % 8
            canvas.put_char(cx // 2, cy // 4, dirs[di], f"{C_RED}{BOLD}")

    map_rows = canvas.render(C_SUB)
    fl_code = fl_info.get("code", f"F{view_fl}")
    fl_name = fl_info.get("name", "")
    follow_str = "AUTO-FOLLOW" if st.focus_floor is None else f"LOCKED {fl_code}"

    # Build elevator column lines
    elev_lines: list[str] = [f" {C_SUB}{BOLD}7-STORY TOWER{RESET}"]
    for fidx, code, name in FLOOR_ORDER_TOP_DOWN:
        is_here = fidx == car_fl
        is_vis = (vmask & (1 << fidx)) != 0
        ptr = f"{C_RED}{BOLD}▶{RESET}" if is_here else " "
        badge = f"{C_AMBER}★{RESET}" if is_here else (f"{C_GREEN}✓{RESET}" if is_vis else f"{C_DIM}·{RESET}")
        col = f"{C_WHITE}{BOLD}" if is_here else (C_GREEN if is_vis else C_DIM)
        short = name[:10] if elev_w >= 19 else ""
        elev_lines.append(f"{ptr}{col}{code}{RESET} {badge} {col}{short}{RESET}")
    elev_lines.append("")
    if on_ramp:
        elev_lines.append(f" {C_CYAN}{BOLD}⬆ ON RAMP!{RESET}")
    else:
        elev_lines.append(f" {C_DIM}▲Up ▼Dn ▪Pillar{RESET}")
    elev_lines.append(f" {C_AMBER}●{C_DIM}Drift {C_RED}▸{C_DIM}RX-7{RESET}")

    out: list[str] = []
    hdr_map = f"{C_WHITE}{BOLD}{fl_code} {fl_name}{RESET} {C_DIM}({follow_str}){RESET}"
    out.append(f"{pad_vis(elev_lines[0], elev_w)} {C_BORDER}│{RESET} {hdr_map}")
    for r in range(map_h):
        el = elev_lines[r + 1] if (r + 1) < len(elev_lines) else ""
        mr = map_rows[r] if r < len(map_rows) else ""
        out.append(f"{pad_vis(el, elev_w)} {C_BORDER}│{RESET} {mr}")
    # Footer status inside map panel
    t_str = f"t={fr.get('t', 0.0):04.1f}s"
    pause_tag = f" {C_AMBER}[PAUSED]{RESET}" if st.paused else ""
    out.append(
        f" {C_SUB}LAP {t_str}{pause_tag} • "
        f"({fr.get('x', 0.0):+5.1f},{fr.get('y', 0.0):+5.1f}) • "
        f"{C_AMBER}Gold=Drift {C_MAGENTA}Pink=Clip{RESET}"
    )
    return box_panel("7-STORY TOWER & LIVE FLOOR MAP", out, w, h, C_BORDER, C_CYAN)


def render_learning_curve(st: PitWallState, w: int, h: int) -> list[str]:
    iw = max(20, w - 2)
    ih = max(4, h - 2)
    chart_h = max(2, ih - 2)
    chart_w = max(10, iw - 8)

    hist = st.score_history
    if not hist:
        lines = ["", f" {C_DIM}Waiting for first 60s benchmark run across all 7 floors...{RESET}"]
        return box_panel("AI SKILL PROGRESSION (AVG 60s SCORE)", lines, w, h, C_BORDER, C_GREEN)

    hi_val = max(max(hist), 1000.0)
    canvas = BrailleCanvas(chart_w, chart_h)
    n = len(hist)
    prev: tuple[int, int] | None = None
    for i, val in enumerate(hist):
        x = int(round((i / max(1, n - 1)) * (canvas.pw - 1))) if n > 1 else canvas.pw // 2
        y = (canvas.ph - 1) - int(round((max(0.0, val) / hi_val) * (canvas.ph - 1)))
        col = C_GREEN if i >= n - 3 else C_CYAN
        if prev is not None:
            canvas.line(prev[0], prev[1], x, y, col)
        else:
            canvas.set_px(x, y, col)
        prev = (x, y)

    rows = canvas.render(C_GREEN)
    out: list[str] = []
    for idx, row in enumerate(rows):
        if idx == 0:
            lbl = f"{hi_val / 1000.0:4.0f}k" if hi_val >= 10000 else f"{hi_val:5.0f}"
        elif idx == len(rows) - 1:
            lbl = "    0"
        elif idx == len(rows) // 2:
            mid = 0.5 * hi_val
            lbl = f"{mid / 1000.0:4.0f}k" if hi_val >= 10000 else f"{mid:5.0f}"
        else:
            lbl = "     "
        out.append(f" {C_DIM}{lbl}┤{RESET}{row}")
    out.append(f" {C_DIM}     └{'─' * chart_w}{RESET}")
    now_lbl = f"Now: {fmt_int(hist[-1])}"
    left_lbl = "Start"
    mid_lbl = "Progress" if chart_w >= 26 else ""
    avail = max(1, iw - 2)
    if mid_lbl:
        gap1 = max(1, (avail - len(left_lbl) - len(mid_lbl) - len(now_lbl)) // 2)
        gap2 = max(1, avail - len(left_lbl) - len(mid_lbl) - len(now_lbl) - gap1)
        out.append(f" {C_SUB}{left_lbl}{' ' * gap1}{mid_lbl}{' ' * gap2}{C_GREEN}{BOLD}{now_lbl}{RESET}")
    else:
        gap = max(1, avail - len(left_lbl) - len(now_lbl))
        out.append(f" {C_SUB}{left_lbl}{' ' * gap}{C_GREEN}{BOLD}{now_lbl}{RESET}")
    return box_panel("AI SKILL PROGRESSION (AVG 60s SCORE)", out, w, h, C_BORDER, C_GREEN)


def render_scoreboard(st: PitWallState, w: int, h: int) -> list[str]:
    iw = max(24, w - 2)
    lines: list[str] = []
    wide = iw >= 42
    if wide:
        lines.append(f" {C_SUB}{'FLR':3s} {'COURSE':12s} {'SCORE':>7s} {'KM/H':>4s} {'FLR':>3s} {'STATUS':>6s}{RESET}")
    else:
        lines.append(f" {C_SUB}{'FLR':3s} {'COURSE':10s} {'SCORE':>7s} {'FL':>2s} {'ST':>4s}{RESET}")

    by_floor = {LEVEL_TO_FLOOR.get(int(c.get("idx", i)), i): c for i, c in enumerate(st.courses)}
    for fidx, code, name in FLOOR_ORDER_TOP_DOWN:
        c = by_floor.get(fidx)
        sel = st.focus_floor == fidx
        pfx = f"{BG_HI}" if sel else ""
        if c is None:
            lines.append(f" {C_DIM}{code:3s} {name[:12]:12s} {'--':>7s}{RESET}")
            continue
        sc = float(c.get("score", 0.0))
        kmh = float(c.get("kmh", 0.0))
        flrs = int(c.get("flrs", 1))
        imp = int(c.get("imp", 0))
        circ = float(c.get("circ", 0.0))
        sc_col = C_AMBER if sc >= 25000 else (C_GREEN if sc >= 8000 else C_WHITE)
        if imp > 0:
            st_str = f"{C_RED}{imp}HIT{RESET}"
        elif circ > 5.0:
            st_str = f"{C_ORANGE}CIRC{RESET}"
        else:
            st_str = f"{C_GREEN}CLEAN{RESET}"
        if wide:
            lines.append(
                f"{pfx} {C_CYAN}{code:3s}{RESET}{pfx} {C_WHITE}{name[:12]:12s}{RESET}{pfx} "
                f"{sc_col}{BOLD}{fmt_int(sc):>7s}{RESET}{pfx} {C_SUB}{kmh:4.0f}{RESET}{pfx} "
                f"{C_CYAN}{flrs}/7{RESET}{pfx} {st_str}{RESET}"
            )
        else:
            lines.append(
                f"{pfx} {C_CYAN}{code:3s}{RESET}{pfx} {C_WHITE}{name[:10]:10s}{RESET}{pfx} "
                f"{sc_col}{fmt_int(sc):>7s}{RESET}{pfx} {C_CYAN}{flrs}{RESET}{pfx} {st_str}{RESET}"
            )

    lines.append(f" {C_DIM}{'─' * (iw - 2)}{RESET}")
    if st.courses:
        n = len(st.courses)
        avg_sc = sum(c.get("score", 0.0) for c in st.courses) / n
        avg_pps = sum(c.get("pts_s", 0.0) for c in st.courses) / n
        avg_circ = sum(c.get("circ", 0.0) for c in st.courses) / n
        avg_kmh = sum(c.get("kmh", 0.0) for c in st.courses) / n
        best_flrs = max(c.get("flrs", 1) for c in st.courses)
        best_mult = max(c.get("mult", 1.0) for c in st.courses)
        best_sc = max(c.get("score", 0.0) for c in st.courses)
        tot_imp = sum(c.get("imp", 0) for c in st.courses)
        imp_col = C_GREEN if tot_imp == 0 else C_RED
        lines.append(
            f" {C_WHITE}{BOLD}AVG {C_AMBER}{fmt_int(avg_sc)}{RESET} {C_SUB}({avg_pps:.0f}/s){RESET}  "
            f"{imp_col}{tot_imp} CRASH{RESET}  {C_SUB}CIRC {avg_circ:.0f}%{RESET}"
        )
        lines.append("")
        lines.append(f" {C_SUB}{BOLD}SESSION HIGHLIGHTS{RESET}")
        lines.append(f" {C_SUB}BEST RUN   {C_AMBER}{BOLD}{fmt_int(best_sc)} pts{RESET}  {C_GREEN}X{best_mult:.1f}{RESET}")
        lines.append(f" {C_SUB}TOP CLIMB  {C_CYAN}{BOLD}{best_flrs}/7 STORIES{RESET}  {C_SUB}AVG {avg_kmh:.0f} KM/H{RESET}")
        circ_txt = f"{C_GREEN}ZERO CIRCLING!{RESET}" if avg_circ < 2.0 else f"{C_ORANGE}PENALTY {avg_circ:.0f}%{RESET}"
        lines.append(f" {C_SUB}ANTI-DONUT {circ_txt}")
        if st.mode_label == "DEMO":
            dur_s = float(st.demo_trace[-1].get("t", 60.0)) if st.demo_trace else 60.0
            lines.append(f" {C_SUB}REPLAY     {C_WHITE}{dur_s:.0f}s @ 15 Hz • 30 Hz gamepad{RESET}")
        else:
            sim_hours = (st.upd * st.meta.get("envs", 70) * st.meta.get("horizon", 320) / 30.0) / 3600.0
            lines.append(f" {C_SUB}TRACK TIME {C_WHITE}{sim_hours:,.1f} hrs simulated{RESET}")
    else:
        lines.append(f" {C_DIM}Running first 7-floor evaluation...{RESET}")
    return box_panel("7-FLOOR SCOREBOARD (60s)", lines, w, h, C_BORDER, C_AMBER)


def render_brain_status(st: PitWallState, w: int, h: int) -> list[str]:
    iw = max(24, w - 2)
    bw = max(8, iw - 24)
    conf = max(0.0, min(1.0, st.ev))
    conf_col = C_GREEN if conf >= 0.70 else (C_AMBER if conf >= 0.40 else C_RED)
    style_txt, style_col = translate_driving_style(st.sig[0] if st.sig else 0.5)
    pace_txt, pace_col = translate_learning_pace(st.kl_k3, st.clip_frac, st.kl_stop)
    feel_txt, feel_col = translate_steering_feel(st.steer_rms)

    # Identify top 2 floors the adaptive trainer (PLR) is focusing on right now
    plr_pairs = sorted(enumerate(st.plr), key=lambda p: p[1], reverse=True)
    top_names = []
    for lv_idx, _ in plr_pairs[:2]:
        fl_idx = LEVEL_TO_FLOOR.get(lv_idx, lv_idx)
        code = st.floors_by_idx.get(fl_idx, {}).get("code", f"F{fl_idx}")
        top_names.append(code.strip())
    focus_str = ", ".join(top_names) if top_names else "All 7"

    if st.mode_label == "DEMO":
        tot_imp = sum(int(c.get("imp", 0)) for c in st.courses)
        drill_val = (
            f"{C_GREEN}ALL 7 FLOORS (CLEAN SWEEP){RESET}"
            if tot_imp == 0 and st.courses
            else f"{C_CYAN}ALL 7 FLOORS (LIVE REPLAY){RESET}"
        )
    else:
        drill_val = f"{C_CYAN}{focus_str}{RESET} {C_DIM}({st.fchg_batch} climbs/batch){RESET}"

    lines = [
        f" {C_SUB}READS THE CAR{RESET}  {bar(conf, bw, conf_col)} {conf_col}{BOLD}{int(conf * 100):3d}%{RESET}",
        f" {C_SUB}DRIVING STYLE{RESET}  {style_col}{BOLD}{style_txt}{RESET}",
        f" {C_SUB}LEARNING PACE{RESET}  {pace_col}{pace_txt}{RESET}",
        f" {C_SUB}WHEEL CONTROL{RESET}  {feel_col}{BOLD}{feel_txt}{RESET} {C_DIM}(jitter {st.steer_rms:.2f}){RESET}",
        f" {C_SUB}DRILLING NOW {RESET}  {drill_val}",
    ]
    return box_panel("AI DRIVER BRAIN (PLAIN ENGLISH)", lines, w, h, C_BORDER, C_MAGENTA)


def render_radio(st: PitWallState, w: int, h: int) -> list[str]:
    ih = max(1, h - 2)
    items = list(st.radio)[-ih:]
    lines = [f" {C_DIM}[{ts}]{RESET} {col}{msg}{RESET}" for ts, col, msg in items]
    return box_panel("PIT-WALL RACE ENGINEER RADIO", lines, w, h, C_BORDER, C_ORANGE)


def render_frame(st: PitWallState, term_w: int, term_h: int) -> str:
    w = max(84, term_w)
    h = max(28, term_h)

    rating, tier, tier_col, tagline = compute_license_rating(st.courses)
    pb_badge = f" {C_AMBER}{BOLD}★ NEW PB!{RESET}" if time.monotonic() < st.pb_flash_until else ""
    if st.mode_label == "DEMO":
        n_tr = max(1, len(st.demo_trace))
        fr = st.current_frame()
        t_cur = float(fr.get("t", 0.0))
        t_tot = float(st.demo_trace[-1].get("t", 60.0)) if st.demo_trace else 60.0
        pct = min(1.0, (st.trace_idx + 1) / n_tr)
        prog_lbl = f"LIVE DEMO {t_cur:04.1f}/{t_tot:04.1f}s"
        clock_str = "30 Hz gamepad"
    else:
        pct = st.upd / max(1, st.total_updates)
        phase_lbl = "ES POLISH" if st.phase == "es_polish" else "TRAINING"
        prog_lbl = f"{phase_lbl} {st.upd}/{st.total_updates}"
        clock_str = fmt_time(st.wall_s)
    prog_w = max(10, min(28, w // 6))

    # Header (3 rows)
    hdr_title = f"RX-7 FD3S // TOKYO 7-STORY DRIFT AI PIT WALL  [{tier} ★ {rating}/1000]"
    sps_str = f"{st.sps / 1000.0:.0f}k sim ticks/s" if st.sps > 0 else "240 Hz physics"
    hdr_line = (
        f" {tier_col}{BOLD}{prog_lbl}{RESET} "
        f"{bar(pct, prog_w, tier_col)} {int(pct * 100):3d}%  •  "
        f"{C_CYAN}{sps_str}{RESET}  •  {C_SUB}{clock_str}{RESET}  •  "
        f"{C_WHITE}{tagline}{RESET}{pb_badge}"
    )
    header = box_panel(hdr_title, [hdr_line], w, 3, C_RED, C_TITLE)

    # Footer (1 row)
    footer = (
        f"{BG_BAR}{C_SUB} Keys: {C_WHITE}[1-7]{C_SUB} Inspect Floor  "
        f"{C_WHITE}[A]{C_SUB} Auto-Follow  {C_WHITE}[Space]{C_SUB} Pause Replay  "
        f"{C_WHITE}[R]{C_SUB} Restart Replay  {C_WHITE}[Q]{C_SUB} Quit "
        f"{' ' * max(0, w - 82)}{RESET}"
    )

    body_h = h - 4
    radio_h = 5 if body_h >= 26 else 4
    main_h = max(18, body_h - radio_h)

    # 3-column layout: Left Cockpit (34%), Center Tower+Map & Curve (36%), Right Scoreboard & Brain (30%)
    left_w = max(30, min(40, int(w * 0.30)))
    right_w = max(32, min(48, int(w * 0.33)))
    mid_w = max(28, w - left_w - right_w)

    cockpit_rows = render_cockpit(st, left_w, main_h)

    curve_h = max(6, min(9, main_h // 3))
    map_h = main_h - curve_h
    map_rows = render_tower_and_map(st, mid_w, map_h)
    curve_rows = render_learning_curve(st, mid_w, curve_h)
    mid_rows = map_rows + curve_rows

    brain_h = 7
    board_h = max(11, main_h - brain_h)
    board_rows = render_scoreboard(st, right_w, board_h)
    brain_rows = render_brain_status(st, right_w, main_h - board_h)
    right_rows = board_rows + brain_rows

    combined_main = [
        f"{cockpit_rows[i]}{mid_rows[i]}{right_rows[i]}" for i in range(main_h)
    ]
    radio_rows = render_radio(st, w, radio_h)

    all_rows = header + combined_main + radio_rows + [pad_vis(footer, w)]
    return "\n".join(all_rows[:h])


# ---------------------------------------------------------------------------
# JSONL Streaming Tail + Interactive Terminal Runner
# ---------------------------------------------------------------------------
class JsonlTailer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.buf = ""

    def poll(self, st: PitWallState) -> int:
        if not self.path.exists():
            return 0
        count = 0
        with self.path.open("r", encoding="utf-8", errors="replace") as f:
            f.seek(self.offset)
            chunk = f.read()
            self.offset = f.tell()
        if not chunk:
            return 0
        self.buf += chunk
        while "\n" in self.buf:
            line, self.buf = self.buf.split("\n", 1)
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            st.ingest_record(rec)
            count += 1
        return count


def handle_key(ch: str, st: PitWallState) -> bool:
    if ch in ("q", "Q", "\x03"):
        return False
    if ch == " ":
        st.paused = not st.paused
    elif ch in ("a", "A"):
        st.focus_floor = None
    elif ch in ("r", "R"):
        st.trace_idx = 0
    elif ch in "1234567":
        # Keys 1..7 map directly to B2F(0) .. RF(6)
        st.focus_floor = int(ch) - 1
    return True


def run_interactive(st: PitWallState, tailer: JsonlTailer | None,
                    child: subprocess.Popen[bytes] | None) -> int:
    fd = sys.stdin.fileno()
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    old_term = termios.tcgetattr(fd) if is_tty else None
    running = True

    def on_sig(_sig: int, _frame: Any) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)

    try:
        if is_tty:
            tty.setcbreak(fd)
            sys.stdout.write("\033[?1049h\033[?25l\033[2J")
            sys.stdout.flush()

        last_step = time.monotonic()
        while running:
            if tailer is not None:
                tailer.poll(st)
            if child is not None and child.poll() is not None and not st.finished:
                st.finished = True
                st.push_radio(
                    fmt_time(st.wall_s),
                    C_GREEN if child.returncode == 0 else C_RED,
                    "Training complete! Press [Q] to exit or [1-7] to inspect floors."
                    if child.returncode == 0
                    else f"Trainer exited with code {child.returncode}.",
                )

            now = time.monotonic()
            if now - last_step >= 0.14:
                st.advance_replay()
                last_step = now

            sz = shutil.get_terminal_size((144, 42))
            frame = render_frame(st, sz.columns, sz.lines)
            if is_tty:
                sys.stdout.write("\033[H" + frame)
                sys.stdout.flush()
            else:
                sys.stdout.write(frame + "\n")
                sys.stdout.flush()
                break

            if is_tty:
                rlist, _, _ = select.select([sys.stdin], [], [], 0.08)
                if rlist:
                    ch = os.read(fd, 1).decode("utf-8", errors="ignore")
                    if not handle_key(ch, st):
                        break
            else:
                time.sleep(0.1)
    finally:
        if is_tty:
            sys.stdout.write("\033[?25h\033[?1049l")
            sys.stdout.flush()
            if old_term is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                child.kill()
    return 0


def default_binary(name: str) -> Path:
    root = Path(__file__).resolve().parents[1]
    for candidate in (
        root / "build" / "release" / name,
        root / "build" / "portable" / name,
        root / "build" / "debug" / name,
    ):
        if candidate.is_file():
            return candidate
    return root / "build" / "release" / name


def main() -> int:
    parser = argparse.ArgumentParser(
        description="RX-7 FD3S // Tokyo 7-Story Drift AI Pit-Wall TUI (zero dependencies)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Launch drift_ai_train live with pit-wall TUI")
    mode.add_argument("--watch-log", type=Path, help="Attach to an existing or running JSONL telemetry log")
    mode.add_argument("--demo", action="store_true", help="Run live 15 Hz cockpit & tower telemetry demo")
    mode.add_argument("--snapshot", type=Path, help="Render a single non-interactive TUI frame from a JSONL log")
    parser.add_argument("--course", type=int, default=0, help="Starting course index (0..6) for --demo")
    parser.add_argument("--seconds", type=float, default=60.0, help="Duration for --demo")
    parser.add_argument("--width", type=int, default=146, help="Columns for --snapshot")
    parser.add_argument("--height", type=int, default=42, help="Rows for --snapshot")
    parser.add_argument("--plain", action="store_true", help="Strip ANSI colors in --snapshot output")
    parser.add_argument("--frame-index", type=int, default=-1, help="Replay frame index for --snapshot")
    parser.add_argument("--train-bin", type=Path, default=None, help="Path to drift_ai_train binary")
    parser.add_argument("--bench-bin", type=Path, default=None, help="Path to drift_ai_bench binary")
    args, extra_train_args = parser.parse_known_args()

    if args.snapshot is not None:
        raw_text = args.snapshot.read_text(encoding="utf-8", errors="ignore").strip()
        if raw_text.startswith("{") and "\n" not in raw_text and '"trace"' in raw_text:
            st = PitWallState("DEMO")
            st.ingest_demo_payload(json.loads(raw_text))
        else:
            st = PitWallState("TRAIN")
            tailer = JsonlTailer(args.snapshot)
            tailer.poll(st)
        if st.demo_trace:
            if args.frame_index >= 0:
                st.trace_idx = args.frame_index % len(st.demo_trace)
            else:
                # Freeze on a peak mid-drift action frame (preferring high-combo multi-floor drift).
                best_i = len(st.demo_trace) // 2
                best_score = -1.0
                for idx, f in enumerate(st.demo_trace):
                    sc = (
                        (2000.0 if int(f.get("dr", 0)) else 0.0)
                        + (1500.0 if int(f.get("cl", 0)) else 0.0)
                        + 400.0 * int(f.get("fc", 0))
                        + 30.0 * float(f.get("kmh", 0.0))
                        + min(2500.0, 0.1 * float(f.get("cmb", 0.0)))
                    )
                    if sc > best_score:
                        best_score = sc
                        best_i = idx
                st.trace_idx = best_i
        frame = render_frame(st, args.width, args.height)
        if args.plain:
            frame = ANSI_RE.sub("", frame)
        print(frame)
        return 0

    if args.demo:
        bench = args.bench_bin or default_binary("drift_ai_bench")
        if not bench.is_file():
            sys.stderr.write(f"drift_ai_bench not found at {bench}. Build with `cmake --build --preset release`.\n")
            return 2
        proc = subprocess.run(
            [str(bench), "--seconds", str(args.seconds), "--trace-json", str(args.course)],
            check=True,
            capture_output=True,
            text=True,
        )
        st = PitWallState("DEMO")
        st.ingest_demo_payload(json.loads(proc.stdout))
        return run_interactive(st, None, None)

    if args.watch_log is not None:
        st = PitWallState("TRAIN")
        return run_interactive(st, JsonlTailer(args.watch_log), None)

    # --train: spawn headless drift_ai_train writing JSONL to a temp or user-specified file
    trainer = args.train_bin or default_binary("drift_ai_train")
    if not trainer.is_file():
        sys.stderr.write(f"drift_ai_train not found at {trainer}. Build with `cmake --build --preset release`.\n")
        return 2
    log_path: Path | None = None
    for i, tok in enumerate(extra_train_args):
        if tok == "--log-jsonl" and i + 1 < len(extra_train_args):
            log_path = Path(extra_train_args[i + 1])
    tmp_dir: tempfile.TemporaryDirectory[str] | None = None
    cmd = [str(trainer), *extra_train_args]
    if log_path is None:
        tmp_dir = tempfile.TemporaryDirectory(prefix="rx7-tui-")
        log_path = Path(tmp_dir.name) / "telemetry.jsonl"
        cmd.extend(["--log-jsonl", str(log_path)])

    st = PitWallState("TRAIN")
    child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        return run_interactive(st, JsonlTailer(log_path), child)
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
