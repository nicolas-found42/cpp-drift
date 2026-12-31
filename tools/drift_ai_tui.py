#!/usr/bin/env python3
"""Mazda RX-7 Drift AI — Racing HUD Terminal Dashboard (zero dependencies).

Display-only terminal UI for replaying or live-training the RX-7 drift AI across
the 7-story Tokyo parking garage. Renders at 30 fps with half-block truecolor
pixels (clean 256-color fallback), synchronized output, and cell-level diffing.

Modes:
  python3 tools/drift_ai_tui.py --demo [--course 0..6] [--seconds 60]
  python3 tools/drift_ai_tui.py --train [extra drift_ai_train args...]
  python3 tools/drift_ai_tui.py --watch-log path/to/training.jsonl
  python3 tools/drift_ai_tui.py --snapshot path/to/trace_or_log.json[l]
"""

from __future__ import annotations

import argparse
import base64
import ctypes
import fcntl
import json
import math
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time
import tty
import zlib
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Color System (Opaque Night-Garage Palette, >= 4.5:1 text contrast)
# ---------------------------------------------------------------------------
RGB = tuple[int, int, int]

BG_BASE: RGB = (10, 12, 17)         # #0A0C11 opaque near-black canvas
BG_PANEL: RGB = (16, 20, 28)        # #10141C elevated panel shade
BG_PANEL_HI: RGB = (22, 30, 44)     # #161E2C highlighted active floor / header strip
BG_VISITED: RGB = (18, 25, 34)      # #121922 softly lit visited floor
BG_GLOW: RGB = (18, 30, 45)         # #121E2D subtle sky-blue glow around active area
BG_FOOTER: RGB = (13, 16, 23)       # #0D1017 bottom control strip

C_ACCENT: RGB = (86, 196, 255)      # #56C4FF sky blue: car, active floor, main titles
C_ACCENT_SOFT: RGB = (46, 118, 164) # soft accent rim / secondary glow
C_WHITE: RGB = (240, 244, 250)      # #F0F4FA values
C_GRAY: RGB = (150, 166, 188)       # #96A6BC labels (7.3:1 on BG_PANEL)
C_MUTED: RGB = (120, 136, 158)      # #78889E secondary labels (5.0:1 on BG_PANEL)
C_DIVIDER: RGB = (46, 56, 76)       # quiet structural hairline
C_TOWER_LINE: RGB = (62, 76, 100)   # legible 7-story cutaway silhouette
C_BAR_EMPTY: RGB = (74, 90, 116)    # clear unfilled track on bars
C_GREEN: RGB = (74, 222, 128)       # #4ADE80 good: drifting, gas, clean, rising score
C_GREEN_DIM: RGB = (36, 120, 76)    # soft fill / muted good
C_AMBER: RGB = (251, 191, 36)       # #FBBF24 caution: handbrake, high RPM, warning
C_RED: RGB = (248, 113, 113)        # #F87171 problem: brake, redline, crash, bonus lost
C_RX7_RED: RGB = (226, 72, 64)      # Vintage Red swatch matching drone RX-7 paint

# Map surface colors
MAP_VOID: RGB = (9, 11, 16)
MAP_ASPHALT: RGB = (19, 23, 32)
MAP_AISLE: RGB = (22, 27, 37)
MAP_GRID: RGB = (27, 33, 45)        # faint decorative floor markings (never obstacles)
MAP_WALL: RGB = (96, 112, 134)      # crisp solid outer walls
MAP_WALL_SHADE: RGB = (48, 58, 74)
MAP_PILLAR: RGB = (146, 160, 182)   # solid structural columns
MAP_PILLAR_HI: RGB = (192, 206, 226)
MAP_SHADOW: RGB = (9, 11, 16)
MAP_RAMP_UP_LO: RGB = (19, 44, 40)
MAP_RAMP_UP_HI: RGB = (28, 72, 60)
MAP_RAMP_DN_LO: RGB = (19, 35, 54)
MAP_RAMP_DN_HI: RGB = (28, 56, 86)
MAP_SKID_CORE: RGB = (9, 12, 15)
MAP_DRIVE_TRAIL: RGB = (88, 104, 126)
MAP_SMOKE: RGB = (214, 224, 236)
MAP_CAR_BODY: RGB = (86, 196, 255)  # hero accent sky-blue RX-7 body
MAP_CAR_SPEC: RGB = (158, 228, 255) # bright specular hood/roof highlight
MAP_CAR_GLASS: RGB = (22, 34, 52)   # dark fastback cockpit greenhouse
MAP_CAR_HEAD: RGB = (255, 252, 232) # warm-white pop-up headlights
MAP_CAR_TAIL: RGB = (248, 92, 92)   # rear taillight bar

ANSI_RE = re.compile(r"\033\[[0-9;?]*[A-Za-z]")
RESET = "\033[0m"
SYNC_START = "\033[?2026h"
SYNC_END = "\033[?2026l"

# Tower floors top-to-bottom: (tower_idx, code, full sentence-case name)
FLOOR_ORDER_TOP_DOWN: list[tuple[int, str, str]] = [
    (6, "RF", "Roof Deck"),
    (5, "4F", "P3 Slalom"),
    (4, "3F", "P2 Night Shift"),
    (3, "2F", "Figure Eight"),
    (2, "1F", "Gymkhana"),
    (1, "B1F", "B2 Practice"),
    (0, "B2F", "B2 Garage"),
]
FLOOR_NAMES: dict[int, str] = {idx: name for idx, _, name in FLOOR_ORDER_TOP_DOWN}
FLOOR_CODES: dict[int, str] = {idx: code for idx, code, _ in FLOOR_ORDER_TOP_DOWN}

# C++ Level enum index -> tower floor index (0..6)
LEVEL_TO_FLOOR = {0: 0, 1: 6, 2: 1, 3: 2, 4: 3, 5: 4, 6: 5}

# 3-row flush-baseline multi-row block digits for hero speed (3 cols x 6 half-rows each)
BIG_DIGITS: dict[str, tuple[str, str, str]] = {
    "0": ("█▀█", "█ █", "█▄█"),
    "1": ("▄█ ", " █ ", "▄█▄"),
    "2": ("▀▀█", "█▀▀", "█▄▄"),
    "3": ("▀▀█", "▀▀█", "▄▄█"),
    "4": ("█ █", "▀▀█", "  █"),
    "5": ("█▀▀", "▀▀█", "▄▄█"),
    "6": ("█▀▀", "█▀█", "█▄█"),
    "7": ("▀▀█", "  █", "  █"),
    "8": ("█▀█", "█▀█", "█▄█"),
    "9": ("█▀█", "▀▀█", "▄▄█"),
    "-": ("   ", "▀▀▀", "   "),
    " ": ("   ", "   ", "   "),
}

MIN_COLS = 120
MIN_ROWS = 36


# ---------------------------------------------------------------------------
# Color Math & 256-Color Fallback
# ---------------------------------------------------------------------------
def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def blend_rgb(a: RGB, b: RGB, t: float) -> RGB:
    if t <= 0.0:
        return a
    if t >= 1.0:
        return b
    return (
        int(a[0] + (b[0] - a[0]) * t),
        int(a[1] + (b[1] - a[1]) * t),
        int(a[2] + (b[2] - a[2]) * t),
    )


def add_rgb(a: RGB, dr: int, dg: int, db: int) -> RGB:
    return (
        min(255, max(0, a[0] + dr)),
        min(255, max(0, a[1] + dg)),
        min(255, max(0, a[2] + db)),
    )


def wrap_angle(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


def lerp_angle(a: float, b: float, t: float) -> float:
    return a + wrap_angle(b - a) * t


def cubic_bspline_2d(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    u: float,
) -> tuple[float, float]:
    """C2-smooth uniform cubic B-spline inside convex hull (eliminates 0.1 m trace quantization kinks)."""
    u2 = u * u
    u3 = u2 * u
    w0 = ((1.0 - u) ** 3) / 6.0
    w1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
    w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
    w3 = u3 / 6.0
    return (
        w0 * p0[0] + w1 * p1[0] + w2 * p2[0] + w3 * p3[0],
        w0 * p0[1] + w1 * p1[1] + w2 * p2[1] + w3 * p3[1],
    )


def cubic_bspline_deriv_2d(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    u: float,
    inv_dt: float,
) -> tuple[float, float]:
    """Exact C1 analytical velocity derivative of the uniform cubic B-spline (zero 15 Hz jumps!)."""
    u2 = u * u
    dw0 = -0.5 * ((1.0 - u) ** 2)
    dw1 = 1.5 * u2 - 2.0 * u
    dw2 = -1.5 * u2 + u + 0.5
    dw3 = 0.5 * u2
    return (
        (dw0 * p0[0] + dw1 * p1[0] + dw2 * p2[0] + dw3 * p3[0]) * inv_dt,
        (dw0 * p0[1] + dw1 * p1[1] + dw2 * p2[1] + dw3 * p3[1]) * inv_dt,
    )


def cubic_bspline_scalar(v0: float, v1: float, v2: float, v3: float, u: float) -> float:
    u2 = u * u
    u3 = u2 * u
    w0 = ((1.0 - u) ** 3) / 6.0
    w1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
    w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
    w3 = u3 / 6.0
    return w0 * v0 + w1 * v1 + w2 * v2 + w3 * v3


def cubic_bspline_angle(a0: float, a1: float, a2: float, a3: float, u: float) -> float:
    """C2-smooth shortest-path angular B-spline."""
    d0 = a1 + wrap_angle(a0 - a1)
    d2 = a1 + wrap_angle(a2 - a1)
    d3 = d2 + wrap_angle(a3 - d2)
    u2 = u * u
    u3 = u2 * u
    w0 = ((1.0 - u) ** 3) / 6.0
    w1 = (3.0 * u3 - 6.0 * u2 + 4.0) / 6.0
    w2 = (-3.0 * u3 + 3.0 * u2 + 3.0 * u + 1.0) / 6.0
    w3 = u3 / 6.0
    return w0 * d0 + w1 * a1 + w2 * d2 + w3 * d3


# ---------------------------------------------------------------------------
# Terminal Real-Pixel Graphics Detection & Kitty / iTerm2 / Sixel Transfer
# ---------------------------------------------------------------------------
KITTY_DELETE_ALL = "\033_Ga=d,d=A,q=2\033\\"

_LIBC: ctypes.CDLL | None = None


def _get_libc() -> ctypes.CDLL | None:
    global _LIBC
    if _LIBC is None:
        try:
            _LIBC = ctypes.CDLL(None)
            _LIBC.shm_unlink.argtypes = [ctypes.c_char_p]
            _LIBC.shm_unlink.restype = ctypes.c_int
        except Exception:
            _LIBC = None
    return _LIBC


def _shm_unlink_safe(name: str) -> None:
    if not name:
        return
    try:
        import _posixshmem  # type: ignore[import-not-found]
        _posixshmem.shm_unlink(name)
        return
    except OSError:
        return
    except Exception:
        pass
    libc = _get_libc()
    if libc is not None:
        try:
            libc.shm_unlink(name.encode("ascii"))
        except Exception:
            pass


def _read_tty_reply(fd: int, timeout_s: float = 0.14) -> bytes:
    end = time.monotonic() + timeout_s
    buf = bytearray()
    while time.monotonic() < end:
        rem = max(0.005, end - time.monotonic())
        r, _, _ = select.select([fd], [], [], min(rem, 0.03))
        if not r:
            if buf:
                break
            continue
        try:
            chunk = os.read(fd, 4096)
        except OSError:
            break
        if not chunk:
            break
        buf.extend(chunk)
        if b"c" in chunk or b"\033\\" in buf:
            # Allow any trailing bytes briefly
            end = min(end, time.monotonic() + 0.025)
    return bytes(buf)


def query_terminal_pixel_geometry(fd: int, cols: int, rows: int) -> tuple[int, int]:
    """Return physical (cell_px_w, cell_px_h) including Retina scaling."""
    try:
        raw = fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\x00" * 8)
        ws_row, ws_col, ws_xpix, ws_ypix = struct.unpack("HHHH", raw)
        if ws_col > 0 and ws_row > 0 and ws_xpix >= ws_col * 4 and ws_ypix >= ws_row * 6:
            return (max(6, int(round(ws_xpix / ws_col))), max(10, int(round(ws_ypix / ws_row))))
    except Exception:
        pass
    # Fallback: CSI 16 t (report cell size in pixels -> ESC[6;height;widtht)
    try:
        os.write(fd, b"\033[16t")
        rep = _read_tty_reply(fd, 0.12).decode("latin1", errors="ignore")
        m = re.search(r"\033\[6;(\d+);(\d+)t", rep)
        if m:
            ch, cw = int(m.group(1)), int(m.group(2))
            if cw >= 4 and ch >= 6:
                return (cw, ch)
    except Exception:
        pass
    return (16, 36)


def detect_terminal_graphics(fd: int, forced: str = "auto") -> tuple[str, str]:
    """Probe real terminal image protocol: kitty_shm > kitty_direct > iterm2 > sixel > halfblock.

    Returns (protocol_id, human_label). Must be called while fd is in cbreak/raw mode.
    """
    forced_norm = forced.lower().replace("-", "_")
    labels = {
        "kitty_shm": "Kitty shm",
        "kitty_direct": "Kitty direct",
        "iterm2": "iTerm2",
        "sixel": "Sixel",
        "halfblock": "Half-block",
    }
    if forced_norm == "sixel":
        return ("halfblock", labels["halfblock"])
    if forced_norm in labels and forced_norm != "auto":
        return (forced_norm, labels[forced_norm])

    if not (os.isatty(fd) and sys.stdout.isatty()):
        return ("halfblock", labels["halfblock"])

    # 1. Empirical Kitty Graphics Protocol probe (direct + POSIX shared memory)
    kitty_direct_ok = False
    kitty_shm_ok = False
    try:
        # Flush stale stdin
        while select.select([fd], [], [], 0.0)[0]:
            os.read(fd, 4096)
        payload = base64.b64encode(b"\x00\x00\x00").decode("ascii")
        os.write(fd, f"\033_Gi=31,s=1,v=1,a=q,t=d,f=24;{payload}\033\\\033[c".encode("ascii"))
        rep = _read_tty_reply(fd, 0.18).decode("latin1", errors="ignore")
        if re.search(r"\033_Gi=31;OK", rep):
            kitty_direct_ok = True
            # Now test POSIX shm_open transfer (t=s) via stdlib multiprocessing.shared_memory
            shm_raw = f"rx7probe{os.getpid()}"
            shm_obj = None
            try:
                from multiprocessing import shared_memory
                shm_obj = shared_memory.SharedMemory(name=shm_raw, create=True, size=12)
                shm_obj.buf[:12] = b"\x00" * 12
                b64_shm = base64.b64encode(f"/{shm_raw}".encode("ascii")).decode("ascii")
                sys.stdout.write(f"\033_Gi=32,s=3,v=1,a=q,t=s,f=32;{b64_shm}\033\\")
                sys.stdout.flush()
                rep2 = _read_tty_reply(fd, 0.18).decode("latin1", errors="ignore")
                if re.search(r"\033_Gi=32;OK", rep2):
                    kitty_shm_ok = True
            except Exception:
                pass
            finally:
                if shm_obj is not None:
                    try:
                        shm_obj.close()
                    except Exception:
                        pass
                    try:
                        shm_obj.unlink()
                    except FileNotFoundError:
                        pass
                    except Exception:
                        pass
        if kitty_shm_ok:
            return ("kitty_shm", labels["kitty_shm"])
        if kitty_direct_ok:
            return ("kitty_direct", labels["kitty_direct"])
        # Check DA1 for Sixel (;4; or ;4c)
        da1_has_sixel = bool(re.search(r"\033\[\?[\d;]*\b4\b[\d;]*c", rep))
    except Exception:
        da1_has_sixel = False

    # 2. iTerm2 inline image protocol (OSC 1337)
    tp = os.environ.get("TERM_PROGRAM", "").lower()
    lct = os.environ.get("LC_TERMINAL", "").lower()
    if "iterm" in tp or "iterm" in lct or "wezterm" in tp:
        return ("iterm2", labels["iterm2"])

    # 3. Sixel is not yet encoded in DroneVideoEngine; fall back cleanly to half-block.
    _ = da1_has_sixel
    return ("halfblock", labels["halfblock"])


def _encode_png_rgb24(w: int, h: int, rgb: bytes) -> bytes:
    """Minimal zero-dependency PNG encoder (used only for iTerm2 OSC 1337 fallback)."""
    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    stride = w * 3
    raw = bytearray((stride + 1) * h)
    for y in range(h):
        dst = y * (stride + 1)
        raw[dst] = 0
        raw[dst + 1:dst + 1 + stride] = rgb[y * stride:(y + 1) * stride]
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw), 1)) + chunk(b"IEND", b"")


class DroneVideoEngine:
    """Persistent offscreen Metal drone renderer feeding real Retina pixels into the terminal."""

    def __init__(self, binary: Path, protocol: str) -> None:
        self.binary = binary
        self.protocol = protocol  # kitty_shm | kitty_direct | iterm2 | sixel
        self.proc: subprocess.Popen[str] | None = None
        self.pid_tag = os.getpid()
        self.seq = 0
        self.recent_shms: deque[str] = deque(maxlen=4)
        self.tmp_dir: tempfile.TemporaryDirectory[str] | None = None
        self.tmp_rgb_path: Path | None = None
        self.active_image_placed = False
        self.last_gpu_ms = 0.0
        self.last_px_w = 0
        self.last_px_h = 0
        self.render_scale = 1.0
        self.last_render_key: tuple[Any, ...] | None = None

    def start(self) -> bool:
        if not self.binary.is_file():
            return False
        try:
            self.proc = subprocess.Popen(
                [str(self.binary), "--serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1,
            )
            if self.protocol != "kitty_shm":
                self.tmp_dir = tempfile.TemporaryDirectory(prefix="rx7-drone-")
                self.tmp_rgb_path = Path(self.tmp_dir.name) / "frame.rgb"
            return True
        except Exception:
            self.proc = None
            return False

    def reset_effects(self) -> None:
        self.last_render_key = None
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            return
        try:
            self.proc.stdin.write("RESET\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
        except Exception:
            pass

    def clear_terminal_image(self) -> str:
        if not self.active_image_placed:
            return ""
        self.active_image_placed = False
        self.last_render_key = None
        if self.protocol in ("kitty_shm", "kitty_direct"):
            return KITTY_DELETE_ALL
        return ""

    def warm_step(
        self,
        *,
        floor_idx: int,
        x: float,
        y: float,
        yaw: float,
        steer_stick: float,
        wheel_spin: float,
        brake: float,
        drifting: int,
        handbrake: int,
        speed_ms: float,
        beta_deg: float,
        ax_g: float,
        ay_g: float,
        util: tuple[float, float, float, float],
        cam_x: float,
        cam_y: float,
        time_s: float,
        dt: float,
        reduced_motion: bool,
    ) -> None:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            return
        cmd = (
            f"F {floor_idx} {x:.4f} {y:.4f} 0.0000 {yaw:.5f} 0.0000 0.0000 "
            f"{steer_stick:.4f} {wheel_spin:.4f} {brake:.4f} {drifting} {handbrake} "
            f"{speed_ms:.4f} {beta_deg:.4f} {ax_g:.4f} {ay_g:.4f} "
            f"{util[0]:.4f} {util[1]:.4f} {util[2]:.4f} {util[3]:.4f} "
            f"{cam_x:.4f} {cam_y:.4f} 0.0000 0.0000 "
            f"{time_s:.4f} {dt:.5f} 27.000 64 48 1.000 "
            f"{1 if reduced_motion else 0} 0 file:/dev/null\n"
        )
        try:
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            self.proc.stdout.readline()
        except Exception:
            pass

    def render_escape(
        self,
        *,
        floor_idx: int,
        x: float,
        y: float,
        yaw: float,
        steer_stick: float,
        wheel_spin: float,
        brake: float,
        drifting: int,
        handbrake: int,
        speed_ms: float,
        beta_deg: float,
        ax_g: float,
        ay_g: float,
        util: tuple[float, float, float, float],
        cam_x: float,
        cam_y: float,
        cam_vx: float,
        cam_vy: float,
        time_s: float,
        dt: float,
        span_m: float,
        cell_x: int,
        cell_y: int,
        cell_w: int,
        cell_h: int,
        px_w: int,
        px_h: int,
        smoke_q: float,
        reduced_motion: bool,
        show_car: bool,
        ai_vision: bool = False,
        visited_mask: int = 0,
        ai_cam: tuple[float, float, float, float, float] | None = None,
    ) -> str | None:
        if self.proc is None or self.proc.stdin is None or self.proc.stdout is None:
            return None
        if self.proc.poll() is not None:
            return None

        # Even pixel dimensions inside safe bounds
        rw = max(128, (int(round(px_w * self.render_scale)) // 2) * 2)
        rh = max(96, (int(round(px_h * self.render_scale)) // 2) * 2)
        paint_idx = 0 if show_car else -1

        self.seq += 1
        shm_name = ""
        if self.protocol == "kitty_shm":
            shm_name = f"/rx7d_{self.pid_tag}_{self.seq % 100000}"
            # Zero-copy native Metal RGBA8 -> POSIX shm -> Ghostty RGBA8 GPU texture (zero RGB unpack!)
            target_str = f"shm32:{shm_name}"
            self.recent_shms.append(shm_name)
        else:
            assert self.tmp_rgb_path is not None
            target_str = f"file:{self.tmp_rgb_path}"

        cam_extra = (
            f" {ai_cam[0]:.3f} {ai_cam[1]:.3f} {ai_cam[2]:.3f} {ai_cam[3]:.3f} {ai_cam[4]:.3f}"
            if ai_cam is not None
            else ""
        )
        cmd = (
            f"F {floor_idx} {x:.4f} {y:.4f} 0.0000 {yaw:.5f} 0.0000 0.0000 "
            f"{steer_stick:.4f} {wheel_spin:.4f} {brake:.4f} {drifting} {handbrake} "
            f"{speed_ms:.4f} {beta_deg:.4f} {ax_g:.4f} {ay_g:.4f} "
            f"{util[0]:.4f} {util[1]:.4f} {util[2]:.4f} {util[3]:.4f} "
            f"{cam_x:.4f} {cam_y:.4f} {cam_vx:.4f} {cam_vy:.4f} "
            f"{time_s:.4f} {dt:.5f} {span_m:.3f} {rw} {rh} {smoke_q:.3f} "
            f"{1 if reduced_motion else 0} {paint_idx} {target_str} "
            f"{1 if ai_vision else 0} {visited_mask}{cam_extra}\n"
        )
        try:
            self.proc.stdin.write(cmd)
            self.proc.stdin.flush()
            resp = self.proc.stdout.readline().strip()
        except Exception:
            if shm_name:
                _shm_unlink_safe(shm_name)
            return None
        if not resp.startswith("OK"):
            if shm_name:
                _shm_unlink_safe(shm_name)
            return None
        try:
            self.last_gpu_ms = float(resp.split()[1])
        except Exception:
            pass
        self.last_px_w = rw
        self.last_px_h = rh
        self.active_image_placed = True

        # Cursor position (1-based ANSI row;col)
        pos_seq = f"\033[{cell_y + 1};{cell_x + 1}H"

        if self.protocol == "kitty_shm":
            b64_name = base64.b64encode(shm_name.encode("ascii")).decode("ascii")
            # Atomic in-place native RGBA32 texture swap (i=1,p=1) -> zero blank frame, zero CPU unpack!
            return (
                f"{pos_seq}\033_Ga=T,f=32,s={rw},v={rh},t=s,i=1,p=1,"
                f"c={cell_w},r={cell_h},C=1,q=2;{b64_name}\033\\"
            )

        assert self.tmp_rgb_path is not None
        rgb = self.tmp_rgb_path.read_bytes()

        if self.protocol == "kitty_direct":
            b64 = base64.b64encode(rgb).decode("ascii")
            chunks: list[str] = [pos_seq]
            step = 4096
            n = len(b64)
            for off in range(0, n, step):
                part = b64[off:off + step]
                more = 1 if (off + step) < n else 0
                if off == 0:
                    chunks.append(
                        f"\033_Ga=T,f=24,s={rw},v={rh},t=d,i=1,p=1,"
                        f"c={cell_w},r={cell_h},C=1,q=2,m={more};{part}\033\\"
                    )
                else:
                    chunks.append(f"\033_Gm={more};{part}\033\\")
            return "".join(chunks)

        if self.protocol == "iterm2":
            png = _encode_png_rgb24(rw, rh, rgb)
            b64 = base64.b64encode(png).decode("ascii")
            return (
                f"{pos_seq}\033]1337;File=inline=1;width={cell_w};height={cell_h};"
                f"preserveAspectRatio=0;size={len(png)}:{b64}\a"
            )

        return None

    def close(self) -> None:
        if self.proc is not None:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
            except Exception:
                pass
            try:
                self.proc.wait(timeout=1.5)
            except Exception:
                self.proc.kill()
            self.proc = None
        for name in list(self.recent_shms):
            _shm_unlink_safe(name)
        self.recent_shms.clear()
        if self.tmp_dir is not None:
            self.tmp_dir.cleanup()
            self.tmp_dir = None
            self.tmp_rgb_path = None


def fmt_int(v: float) -> str:
    return f"{int(round(v)):,}"


def fmt_clock(sec: float) -> str:
    s = max(0, int(round(sec)))
    m, rem = divmod(s, 60)
    return f"{m}:{rem:02d}"


def fmt_hms(sec: float) -> str:
    s = max(0, int(sec))
    m, rem = divmod(s, 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{rem:02d}" if h else f"{m}:{rem:02d}"


def detect_truecolor() -> bool:
    ct = os.environ.get("COLORTERM", "").lower()
    if "truecolor" in ct or "24bit" in ct:
        return True
    term_prog = os.environ.get("TERM_PROGRAM", "").lower()
    if any(k in term_prog for k in ("ghostty", "iterm", "wezterm", "kitty", "vscode", "alacritty")):
        return True
    term = os.environ.get("TERM", "").lower()
    if any(k in term for k in ("ghostty", "kitty", "direct", "wezterm")):
        return True
    return False


_CUBE_STEPS = (0, 95, 135, 175, 215, 255)
_RGB256_CACHE: dict[RGB, int] = {}


def rgb_to_256(c: RGB) -> int:
    hit = _RGB256_CACHE.get(c)
    if hit is not None:
        return hit
    r, g, b = c
    # Nearest 6x6x6 color cube entry
    ri = min(range(6), key=lambda i: abs(_CUBE_STEPS[i] - r))
    gi = min(range(6), key=lambda i: abs(_CUBE_STEPS[i] - g))
    bi = min(range(6), key=lambda i: abs(_CUBE_STEPS[i] - b))
    cr, cg, cb = _CUBE_STEPS[ri], _CUBE_STEPS[gi], _CUBE_STEPS[bi]
    cube_idx = 16 + 36 * ri + 6 * gi + bi
    cube_err = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
    # Nearest 24-level grayscale ramp entry (232..255 => 8, 18, ..., 238)
    gray_avg = (r + g + b) / 3.0
    gi24 = max(0, min(23, int(round((gray_avg - 8.0) / 10.0))))
    gv = 8 + gi24 * 10
    gray_idx = 232 + gi24
    gray_err = (r - gv) ** 2 + (g - gv) ** 2 + (b - gv) ** 2
    idx = gray_idx if gray_err < cube_err else cube_idx
    if len(_RGB256_CACHE) < 16384:
        _RGB256_CACHE[c] = idx
    return idx


def sgr_fg(c: RGB, truecolor: bool) -> str:
    if truecolor:
        return f"\033[38;2;{c[0]};{c[1]};{c[2]}m"
    return f"\033[38;5;{rgb_to_256(c)}m"


def sgr_bg(c: RGB, truecolor: bool) -> str:
    if truecolor:
        return f"\033[48;2;{c[0]};{c[1]};{c[2]}m"
    return f"\033[48;5;{rgb_to_256(c)}m"


# ---------------------------------------------------------------------------
# Opaque Cell-Buffered Screen + Cell-Diff Synchronized Renderer
# ---------------------------------------------------------------------------
class ScreenBuffer:
    """2D cell buffer with opaque RGB fg/bg in every cell and diff emission."""

    __slots__ = ("w", "h", "ch", "fg", "bg", "bold")

    def __init__(self, w: int, h: int, fill_bg: RGB = BG_BASE) -> None:
        self.w = max(1, w)
        self.h = max(1, h)
        n = self.w * self.h
        self.ch: list[str] = [" "] * n
        self.fg: list[RGB] = [C_WHITE] * n
        self.bg: list[RGB] = [fill_bg] * n
        self.bold: list[bool] = [False] * n

    def fill_rect(self, x: int, y: int, rw: int, rh: int, bg_col: RGB,
                  fg_col: RGB = C_WHITE, ch: str = " ") -> None:
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(self.w, x + rw)
        y1 = min(self.h, y + rh)
        if x0 >= x1 or y0 >= y1:
            return
        w = self.w
        ch_arr, fg_arr, bg_arr, b_arr = self.ch, self.fg, self.bg, self.bold
        for row in range(y0, y1):
            base = row * w
            for col in range(x0, x1):
                i = base + col
                ch_arr[i] = ch
                fg_arr[i] = fg_col
                bg_arr[i] = bg_col
                b_arr[i] = False

    def put(self, x: int, y: int, ch: str, fg_col: RGB,
            bg_col: RGB | None = None, bold: bool = False) -> None:
        if 0 <= x < self.w and 0 <= y < self.h:
            i = y * self.w + x
            self.ch[i] = ch
            self.fg[i] = fg_col
            if bg_col is not None:
                self.bg[i] = bg_col
            self.bold[i] = bold

    def text(self, x: int, y: int, s: str, fg_col: RGB,
             bg_col: RGB | None = None, bold: bool = False, max_w: int | None = None) -> int:
        if y < 0 or y >= self.h:
            return x
        limit = self.w if max_w is None else min(self.w, x + max_w)
        if x >= limit:
            return x
        w = self.w
        ch_arr, fg_arr, bg_arr, b_arr = self.ch, self.fg, self.bg, self.bold
        cx = x
        for c in s:
            if cx >= limit:
                break
            if cx >= 0:
                i = y * w + cx
                ch_arr[i] = c
                fg_arr[i] = fg_col
                if bg_col is not None:
                    bg_arr[i] = bg_col
                b_arr[i] = bold
            cx += 1
        return cx

    def hbar(self, x: int, y: int, width: int, frac: float,
             col_start: RGB, col_end: RGB, empty_fg: RGB, bg_col: RGB) -> None:
        """Smooth 1/8-block horizontal gradient bar."""
        if width <= 0 or y < 0 or y >= self.h:
            return
        sub = "▏▎▍▌▋▊▉█"
        f = clamp(frac, 0.0, 1.0)
        eights = int(round(f * width * 8))
        whole, rem = divmod(eights, 8)
        for i in range(width):
            t = i / max(1, width - 1)
            c = blend_rgb(col_start, col_end, t)
            if i < whole:
                self.put(x + i, y, "█", c, bg_col)
            elif i == whole and rem > 0:
                self.put(x + i, y, sub[rem - 1], c, bg_col)
            else:
                self.put(x + i, y, "░", empty_fg, bg_col)

    def to_full_ansi(self, truecolor: bool = True, plain: bool = False) -> str:
        """Render entire buffer as newline-separated string (used by --snapshot)."""
        w, h = self.w, self.h
        ch_arr, fg_arr, bg_arr, b_arr = self.ch, self.fg, self.bg, self.bold
        lines: list[str] = []
        if plain:
            for row in range(h):
                base = row * w
                lines.append("".join(ch_arr[base:base + w]))
            return "\n".join(lines)
        for row in range(h):
            base = row * w
            parts: list[str] = []
            cur_fg: RGB | None = None
            cur_bg: RGB | None = None
            cur_b = False
            for col in range(w):
                i = base + col
                c = ch_arr[i]
                f = fg_arr[i]
                b = bg_arr[i]
                bd = b_arr[i]
                if bd != cur_b:
                    parts.append("\033[1m" if bd else "\033[22m")
                    cur_b = bd
                if b != cur_bg:
                    parts.append(sgr_bg(b, truecolor))
                    cur_bg = b
                if c != " " and f != cur_fg:
                    parts.append(sgr_fg(f, truecolor))
                    cur_fg = f
                parts.append(c)
            parts.append(RESET)
            lines.append("".join(parts))
        return "\n".join(lines)

    def to_diff_ansi(self, prev: ScreenBuffer | None, truecolor: bool = True,
                     sync: bool = True) -> str:
        """Emit minimal cursor-addressed ANSI diff (optionally wrapped in synchronized output)."""
        w, h = self.w, self.h
        full = prev is None or prev.w != w or prev.h != h
        ch_arr, fg_arr, bg_arr, b_arr = self.ch, self.fg, self.bg, self.bold
        out: list[str] = [SYNC_START] if sync else []
        cur_fg: RGB | None = None
        cur_bg: RGB | None = None
        cur_b: bool | None = None
        cursor_x = -1
        cursor_y = -1

        p_ch = prev.ch if not full and prev is not None else None
        p_fg = prev.fg if not full and prev is not None else None
        p_bg = prev.bg if not full and prev is not None else None
        p_b = prev.bold if not full and prev is not None else None

        for row in range(h):
            base = row * w
            for col in range(w):
                i = base + col
                c = ch_arr[i]
                f = fg_arr[i]
                b = bg_arr[i]
                bd = b_arr[i]
                if not full and p_ch is not None and p_fg is not None and p_bg is not None and p_b is not None:
                    if c == p_ch[i] and b == p_bg[i] and bd == p_b[i] and (c == " " or f == p_fg[i]):
                        continue
                if row != cursor_y or col != cursor_x:
                    out.append(f"\033[{row + 1};{col + 1}H")
                if bd != cur_b:
                    out.append("\033[1m" if bd else "\033[22m")
                    cur_b = bd
                if b != cur_bg:
                    out.append(sgr_bg(b, truecolor))
                    cur_bg = b
                if c != " " and f != cur_fg:
                    out.append(sgr_fg(f, truecolor))
                    cur_fg = f
                out.append(c)
                cursor_x = col + 1
                cursor_y = row

        out.append(RESET)
        if sync:
            out.append(SYNC_END)
        return "".join(out)


# ---------------------------------------------------------------------------
# Half-Block Pixel Canvas (w cells x h*2 square-ish pixels)
# ---------------------------------------------------------------------------
class PixelCanvas:
    """Truecolor half-block pixel surface blit directly into a ScreenBuffer."""

    __slots__ = ("cw", "ch", "pw", "ph", "px", "overlays")

    def __init__(self, cw: int, ch: int, fill: RGB = MAP_VOID) -> None:
        self.cw = max(1, cw)
        self.ch = max(1, ch)
        self.pw = self.cw
        self.ph = self.ch * 2
        self.px: list[RGB] = [fill] * (self.pw * self.ph)
        # Overlay characters placed at cell coordinates: (cx, cy) -> (char, fg, bg_or_None, bold)
        self.overlays: dict[tuple[int, int], tuple[str, RGB, RGB | None, bool]] = {}

    def set_px(self, x: int, y: int, col: RGB) -> None:
        if 0 <= x < self.pw and 0 <= y < self.ph:
            self.px[y * self.pw + x] = col

    def blend_px(self, x: int, y: int, col: RGB, alpha: float) -> None:
        if alpha <= 0.0:
            return
        if 0 <= x < self.pw and 0 <= y < self.ph:
            i = y * self.pw + x
            if alpha >= 1.0:
                self.px[i] = col
            else:
                self.px[i] = blend_rgb(self.px[i], col, alpha)

    def add_px(self, x: int, y: int, dr: int, dg: int, db: int) -> None:
        if 0 <= x < self.pw and 0 <= y < self.ph:
            i = y * self.pw + x
            self.px[i] = add_rgb(self.px[i], dr, dg, db)

    def line(self, x0: int, y0: int, x1: int, y1: int, col: RGB, alpha: float = 1.0) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            t = i / steps
            self.blend_px(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)), col, alpha)

    def put_text(self, cx: int, cy: int, text: str, fg_col: RGB,
                 bg_col: RGB | None = None, bold: bool = False) -> None:
        if cy < 0 or cy >= self.ch:
            return
        for i, c in enumerate(text):
            tx = cx + i
            if 0 <= tx < self.cw:
                self.overlays[(tx, cy)] = (c, fg_col, bg_col, bold)

    def blit(self, buf: ScreenBuffer, ox: int, oy: int) -> None:
        pw = self.pw
        px = self.px
        overlays = self.overlays
        for cy in range(self.ch):
            row_top = (cy * 2) * pw
            row_bot = row_top + pw
            by = oy + cy
            if by < 0 or by >= buf.h:
                continue
            for cx in range(self.cw):
                bx = ox + cx
                if bx < 0 or bx >= buf.w:
                    continue
                ov = overlays.get((cx, cy))
                top = px[row_top + cx]
                bot = px[row_bot + cx]
                if ov is not None:
                    ch, fg_c, bg_c, bd = ov
                    if bg_c is None:
                        bg_c = (
                            (top[0] + bot[0]) >> 1,
                            (top[1] + bot[1]) >> 1,
                            (top[2] + bot[2]) >> 1,
                        )
                    buf.put(bx, by, ch, fg_c, bg_c, bd)
                elif top == bot:
                    buf.put(bx, by, " ", top, top, False)
                else:
                    buf.put(bx, by, "▀", top, bot, False)


# ---------------------------------------------------------------------------
# Braille 2x4 Sub-Pixel Canvas (2*w x 4*h crisp vector resolution for gauges/charts)
# ---------------------------------------------------------------------------
_BRAILLE_BITS: tuple[tuple[int, int, int, int], tuple[int, int, int, int]] = (
    (0x01, 0x02, 0x04, 0x40),  # left sub-column (dx = 0)
    (0x08, 0x10, 0x20, 0x80),  # right sub-column (dx = 1)
)


class BrailleCanvas:
    """High-resolution 2x4 sub-pixel Unicode Braille surface with shaded cell backgrounds."""

    __slots__ = ("cw", "ch", "pw", "ph", "bits", "fg", "prio", "bg", "overlays")

    def __init__(self, cw: int, ch: int, bg_col: RGB = BG_PANEL) -> None:
        self.cw = max(1, cw)
        self.ch = max(1, ch)
        self.pw = self.cw * 2
        self.ph = self.ch * 4
        n = self.cw * self.ch
        self.bits: list[int] = [0] * n
        self.fg: list[RGB] = [C_WHITE] * n
        self.prio: list[float] = [-1.0] * n
        self.bg: list[RGB] = [bg_col] * n
        self.overlays: dict[tuple[int, int], tuple[str, RGB, RGB | None, bool]] = {}

    def dot(self, x: int, y: int, col: RGB, prio: float = 1.0) -> None:
        if 0 <= x < self.pw and 0 <= y < self.ph:
            cx = x >> 1
            cy = y >> 2
            idx = cy * self.cw + cx
            self.bits[idx] |= _BRAILLE_BITS[x & 1][y & 3]
            if prio >= self.prio[idx]:
                self.fg[idx] = col
                self.prio[idx] = prio

    def line(self, x0: int, y0: int, x1: int, y1: int, col: RGB, prio: float = 1.0) -> None:
        steps = max(abs(x1 - x0), abs(y1 - y0), 1)
        for i in range(steps + 1):
            t = i / steps
            self.dot(int(round(x0 + (x1 - x0) * t)), int(round(y0 + (y1 - y0) * t)), col, prio)

    def blend_cell_bg(self, cx: int, cy: int, col: RGB, alpha: float) -> None:
        if 0 <= cx < self.cw and 0 <= cy < self.ch and alpha > 0.0:
            idx = cy * self.cw + cx
            self.bg[idx] = blend_rgb(self.bg[idx], col, alpha)

    def put_text(self, cx: int, cy: int, text: str, fg_col: RGB,
                 bg_col: RGB | None = None, bold: bool = False) -> None:
        if cy < 0 or cy >= self.ch:
            return
        for i, c in enumerate(text):
            tx = cx + i
            if 0 <= tx < self.cw:
                self.overlays[(tx, cy)] = (c, fg_col, bg_col, bold)

    def blit(self, buf: ScreenBuffer, ox: int, oy: int) -> None:
        cw = self.cw
        bits, fg, bg, overlays = self.bits, self.fg, self.bg, self.overlays
        for cy in range(self.ch):
            by = oy + cy
            if by < 0 or by >= buf.h:
                continue
            row = cy * cw
            for cx in range(cw):
                bx = ox + cx
                if bx < 0 or bx >= buf.w:
                    continue
                idx = row + cx
                ov = overlays.get((cx, cy))
                if ov is not None:
                    ch, fg_c, bg_c, bd = ov
                    buf.put(bx, by, ch, fg_c, bg[idx] if bg_c is None else bg_c, bd)
                else:
                    b = bits[idx]
                    if b:
                        buf.put(bx, by, chr(0x2800 | b), fg[idx], bg[idx], False)
                    else:
                        buf.put(bx, by, " ", bg[idx], bg[idx], False)


# ---------------------------------------------------------------------------
# Telemetry, Interpolation & Visual Effects State (Display-Only)
# ---------------------------------------------------------------------------
@dataclass
class DisplayFrame:
    """Interpolated display values + exact discrete replay values."""
    t: float
    x: float
    y: float
    vx: float
    vy: float
    yaw: float
    kmh: float
    rpm: float
    beta: float
    st: float
    th: float
    br: float
    bst: float
    ax: float
    ay: float
    u: tuple[float, float, float, float]
    # Exact discrete values straight from active replay frame (never interpolated)
    fl: int
    rmp: int
    gear: int
    hb: int
    cmb: float
    tot: float
    mult: float
    dr: int
    cl: int
    ci: int
    zz: int
    fc: int
    vm: int
    frame_idx: int
    # Extended chassis, drivetrain, tire load, and line-quality telemetry
    fl_s: float = 0.0
    wsp: float = 0.0
    sat: float = 0.0
    dlk: float = 0.0
    mu: float = 1.0
    wl: tuple[float, float, float, float] = (25.0, 25.0, 25.0, 25.0)
    sa: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    df: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    zzh: float = 0.0
    sth: float = 0.0
    igr: float = 0.0
    flp: int = 0
    # Active player camera viewpoint & right-stick controls
    rsx: float = 0.0
    rsy: float = 0.0
    cam_ex: float = -41.0
    cam_ey: float = -19.0
    cam_ez: float = 2.5
    cam_lx: float = -33.0
    cam_ly: float = -19.0
    cam_lz: float = 0.2
    cam_fov: float = 1.38
    cam_yaw_deg: float = 0.0
    cam_zoom: float = 0.0
    cam_mode: str = "WIDE"
    has_cam: bool = False


@dataclass
class SmokePuff:
    fl: int
    x: float
    y: float
    vx: float
    vy: float
    age: float
    life: float
    r0: float
    r1: float
    alpha0: float


@dataclass
class SkidSample:
    fl: int
    rlx: float
    rly: float
    rrx: float
    rry: float
    cx: float
    cy: float
    dr: bool
    born_t: float
    seq: int


class HudState:
    def __init__(self, mode: str) -> None:
        self.mode = mode  # "REPLAY" or "LIVE"
        self.meta: dict[str, Any] = {}
        self.floors_by_idx: dict[int, dict[str, Any]] = {}
        self.ramps: list[dict[str, Any]] = []
        self.half_x = 50.0
        self.half_y = 44.0

        # Live training metrics (only real in LIVE mode; never fabricated in REPLAY)
        self.upd = 0
        self.total_updates = 1
        self.wall_s = 0.0
        self.sps = 0.0
        self.ev: float | None = None
        self.kl_k3 = 0.0
        self.kl_stop = 0
        self.clip_frac = 0.0
        self.v_loss = 0.0
        self.sig: list[float] | None = None
        self.steer_rms = 0.0
        self.crashes = 0
        self.ramps_entered = 0
        self.fchg_batch = 0
        self.zz_flips_batch = 0
        self.zz_frac_batch = 0.0
        self.circ_frac_batch = 0.0
        self.drift_frac_batch = 0.0
        self.mean_kmh_batch = 0.0
        self.mean_beta_batch = 0.0
        self.actor_params = 0
        self.critic_params = 0
        self.obs_dim = 0
        self.envs_count = 0
        self.threads_count = 0
        self.setup: dict[str, str] = {
            "camera": "WIDE",
            "diff": "2-WAY LSD",
            "engine": "STREET 325PS",
            "trans": "AUTO",
        }
        self.plr = [1.0 / 7.0] * 7
        self.phase = "ppo"
        self.best_step = 0
        self.stopped_early = False

        self.courses: list[dict[str, Any]] = []
        self.eval_history: list[tuple[int, float]] = []  # real (update_step, mean_60s_score)

        # Replay trace & 60 fps playback state
        self.trace: list[dict[str, Any]] = []
        self.exact_t: list[float] = []
        self.smooth_xy: list[tuple[float, float]] = []
        self.smooth_yaw: list[float] = []
        self.play_t = 0.0
        self.paused = False
        self.reduced_motion = False
        self.ai_vision = (mode == "LIVE")  # ON by default when watching training; toggle with V
        self.view = "main"  # "main", "brain", "details", "help"
        self.focus_floor: int | None = None  # None = follow car
        self.finished = False

        # Smooth chase camera state (straight down ~27 m span for drone pixels, smooth lag + look-ahead)
        self.cam_x = -33.0
        self.cam_y = -19.0
        self.cam_vx = 0.0
        self.cam_vy = 0.0
        self.wheel_spin = 0.0
        self.cam_initialized = False
        self.video_protocol = "halfblock"
        self.video_label = "Half-block"
        self.video_px_w = 0
        self.video_px_h = 0
        self.measured_fps = 60.0
        self.last_video_rect: tuple[int, int, int, int] | None = None
        self.restart_epoch = 0

        # Floor-change transition (< 0.5 s)
        self.floor_trans_elapsed = 9.0
        self.floor_trans_dur = 0.40
        self.floor_trans_from = 0
        self.floor_trans_to = 0

        # Bonus banked / lost feedback
        self.bank_anim_rem = 0.0
        self.bank_anim_amt = 0.0
        self.lost_anim_rem = 0.0
        self.lost_anim_amt = 0.0

        # Headline event hold (stays readable for >= 2.5 s)
        self.event_headline = ""
        self.event_col: RGB = C_ACCENT
        self.event_hold_rem = 0.0

        # Visual effects (skids + smoke — strictly physics-driven & frozen when paused)
        self.skids: deque[SkidSample] = deque(maxlen=260)
        self.smoke: list[SmokePuff] = []
        self.smoke_quality = 1.0
        self.chevron_t = 0.0
        self.last_discrete_idx = -1
        self.last_floor = -1
        self.last_cmb = 0.0
        self.last_tot = 0.0
        self.visited_this_run: set[int] = set()
        self.floor_marks_t: list[tuple[float, int]] = []  # (time_s, new_floor_idx) in trace

        # Raw event log (shown in Details view only)
        self.event_log: deque[tuple[str, RGB, str]] = deque(maxlen=14)
        self._push_log("0:00", C_ACCENT, "Dashboard ready.")

    def _push_log(self, ts: str, col: RGB, msg: str) -> None:
        if self.event_log and self.event_log[-1][2] == msg:
            return
        self.event_log.append((ts, col, msg))

    def _set_event(self, msg: str, col: RGB, hold_s: float = 2.6, ts: str | None = None) -> None:
        self.event_headline = msg
        self.event_col = col
        self.event_hold_rem = hold_s
        self._push_log(ts or fmt_clock(self.play_t), col, msg)

    def _precompute_trace_floor_marks(self) -> None:
        self.floor_marks_t.clear()
        self.exact_t.clear()
        self.smooth_xy.clear()
        self.smooth_yaw.clear()
        if not self.trace:
            return
        n = len(self.trace)
        raw_t = [float(f.get("t", 0.0)) for f in self.trace]
        # Reconstruct exact unrounded sample timestamps when JSON times are uniform (e.g. 15 Hz rounded to %.2f,
        # whose 0.07/0.06/0.07 pattern otherwise causes a 16.7% 5 Hz speed surge!)
        if n >= 4:
            dt_est = (raw_t[-1] - raw_t[0]) / float(n - 1)
            if dt_est > 1e-4 and all(abs(raw_t[i] - (raw_t[0] + i * dt_est)) <= 0.008 for i in range(n)):
                self.exact_t = [raw_t[0] + i * dt_est for i in range(n)]
            else:
                self.exact_t = raw_t
        else:
            self.exact_t = raw_t

        prev_fl = int(self.trace[0].get("fl", 0))
        for i, f in enumerate(self.trace):
            fl = int(f.get("fl", prev_fl))
            if fl != prev_fl:
                self.floor_marks_t.append((self.exact_t[i], fl))
                prev_fl = fl

        # Build zero-phase de-quantized display control points (removes 0.1 m / 0.01 rad JSON
        # rounding noise without shifting raw samples by more than half a quantization step!)
        xs = [float(f["x"]) for f in self.trace]
        ys = [float(f["y"]) for f in self.trace]
        yaws = [float(f["yaw"]) for f in self.trace]
        fls = [int(f["fl"]) for f in self.trace]

        # Identify contiguous same-floor segments
        seg_start = 0
        out_x = list(xs)
        out_y = list(ys)
        out_yaw = list(yaws)
        while seg_start < n:
            seg_end = seg_start + 1
            while seg_end < n:
                if fls[seg_end] != fls[seg_start]:
                    break
                if math.hypot(xs[seg_end] - xs[seg_end - 1], ys[seg_end] - ys[seg_end - 1]) > 8.0:
                    break
                seg_end += 1
            m = seg_end - seg_start
            if m >= 5:
                # Unwrap yaw smoothly across this contiguous segment
                uyaw = [yaws[seg_start]]
                for k in range(1, m):
                    uyaw.append(uyaw[-1] + wrap_angle(yaws[seg_start + k] - uyaw[-1]))
                sx = xs[seg_start:seg_end]
                sy = ys[seg_start:seg_end]
                # 2-pass zero-phase [0.25, 0.5, 0.25] binomial smoothing on interior points
                for _ in range(2):
                    nx = list(sx)
                    ny = list(sy)
                    nyaw = list(uyaw)
                    for k in range(1, m - 1):
                        nx[k] = 0.25 * sx[k - 1] + 0.50 * sx[k] + 0.25 * sx[k + 1]
                        ny[k] = 0.25 * sy[k - 1] + 0.50 * sy[k] + 0.25 * sy[k + 1]
                        nyaw[k] = 0.25 * uyaw[k - 1] + 0.50 * uyaw[k] + 0.25 * uyaw[k + 1]
                    sx, sy, uyaw = nx, ny, nyaw
                # Clamp shift strictly to <= 0.06 m of raw quantized sample so path never cuts corners/walls
                for k in range(m):
                    rx, ry = xs[seg_start + k], ys[seg_start + k]
                    dx, dy = sx[k] - rx, sy[k] - ry
                    d = math.hypot(dx, dy)
                    if d > 0.06:
                        scale = 0.06 / d
                        sx[k] = rx + dx * scale
                        sy[k] = ry + dy * scale
                    out_x[seg_start + k] = sx[k]
                    out_y[seg_start + k] = sy[k]
                    out_yaw[seg_start + k] = uyaw[k]
            seg_start = seg_end

        self.smooth_xy = list(zip(out_x, out_y))
        self.smooth_yaw = out_yaw

    def ingest_demo_payload(self, payload: dict[str, Any]) -> None:
        self.half_x = float(payload.get("half_x", 50.0))
        self.half_y = float(payload.get("half_y", 44.0))
        self.actor_params = int(payload.get("actor_params", self.actor_params))
        self.obs_dim = int(payload.get("obs_dim", self.obs_dim))
        if isinstance(payload.get("setup"), dict):
            self.setup.update({str(k): str(v) for k, v in payload["setup"].items()})
        self.ramps = list(payload.get("ramps", []))
        for fl in payload.get("floors", []):
            self.floors_by_idx[int(fl["idx"])] = fl
        self.courses = list(payload.get("courses", []))
        self.trace = list(payload.get("trace", []))
        self._precompute_trace_floor_marks()
        if self.courses:
            self.steer_rms = sum(float(c.get("jitr", 0.0)) for c in self.courses) / len(self.courses)
        self.restart_replay()
        self._push_log(
            "0:00",
            C_GREEN,
            f"Loaded {int(round(float(self.trace[-1].get('t', 60.0)))) if self.trace else 60}s replay ({len(self.trace)} samples at 15 Hz).",
        )

    def ingest_record(self, rec: dict[str, Any]) -> None:
        rtype = rec.get("type")
        if rtype == "meta":
            self.meta = rec
            self.total_updates = max(1, int(rec.get("updates", 1)))
            self.half_x = float(rec.get("half_x", 50.0))
            self.half_y = float(rec.get("half_y", 44.0))
            self.actor_params = int(rec.get("actor_params", self.actor_params))
            self.critic_params = int(rec.get("critic_params", self.critic_params))
            self.obs_dim = int(rec.get("obs_dim", self.obs_dim))
            self.envs_count = int(rec.get("envs", self.envs_count))
            self.threads_count = int(rec.get("threads", self.threads_count))
            if isinstance(rec.get("setup"), dict):
                self.setup.update({str(k): str(v) for k, v in rec["setup"].items()})
            self.ramps = list(rec.get("ramps", []))
            for fl in rec.get("floors", []):
                self.floors_by_idx[int(fl["idx"])] = fl
            self._push_log(
                "0:00",
                C_ACCENT,
                f"Training started: {rec.get('envs', 70)} parallel cars on {rec.get('threads', 1)} cores.",
            )
        elif rtype == "update":
            self.upd = int(rec.get("upd", self.upd))
            self.total_updates = max(1, int(rec.get("total", self.total_updates)))
            self.wall_s = float(rec.get("wall_s", self.wall_s))
            self.sps = float(rec.get("sps", self.sps))
            self.ev = float(rec.get("ev", 0.0))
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
            self.zz_flips_batch = int(rec.get("zz_flips", self.zz_flips_batch))
            self.zz_frac_batch = float(rec.get("zz_frac", self.zz_frac_batch))
            self.circ_frac_batch = float(rec.get("circ_frac", self.circ_frac_batch))
            self.drift_frac_batch = float(rec.get("drift_frac", self.drift_frac_batch))
            self.mean_kmh_batch = float(rec.get("mean_kmh", self.mean_kmh_batch))
            self.mean_beta_batch = float(rec.get("mean_beta", self.mean_beta_batch))
            if "plr" in rec:
                self.plr = list(rec["plr"])
            if self.kl_stop:
                self._set_event("Step size trimmed to keep driving stable", C_AMBER, 2.5, fmt_hms(self.wall_s))
        elif rtype == "eval":
            self.phase = str(rec.get("phase", self.phase))
            self.wall_s = float(rec.get("wall_s", self.wall_s))
            step = int(rec.get("step", self.upd))
            if self.phase == "final":
                self.best_step = int(rec.get("best_step", 0))
                self.stopped_early = bool(rec.get("stopped_early", False))
            if self.phase in ("es_polish", "final"):
                self.upd = step
                self.total_updates = max(1, int(rec.get("total", self.total_updates)))
            courses = list(rec.get("courses", []))
            if courses:
                prev_best = max((v for _, v in self.eval_history), default=0.0)
                self.courses = courses
                mean_score = sum(float(c.get("score", 0.0)) for c in courses) / len(courses)
                self.eval_history.append((max(1, step), mean_score))
                if mean_score > prev_best + 50.0 and len(self.eval_history) > 1:
                    self._set_event(
                        f"New best average score: {fmt_int(mean_score)} pts",
                        C_GREEN,
                        3.0,
                        fmt_hms(self.wall_s),
                    )
                else:
                    self._push_log(
                        fmt_hms(self.wall_s),
                        C_GRAY,
                        f"Checkpoint {step}: average {fmt_int(mean_score)} pts across 7 floors.",
                    )
            trace = rec.get("demo_trace")
            if trace:
                self.trace = list(trace)
                self._precompute_trace_floor_marks()
                self.restart_replay()

    def restart_replay(self) -> None:
        self.play_t = 0.0
        self.restart_epoch += 1
        self.skids.clear()
        self.smoke.clear()
        self.cam_initialized = False
        self.cam_vx = 0.0
        self.cam_vy = 0.0
        self.wheel_spin = 0.0
        self.floor_trans_elapsed = 9.0
        self.bank_anim_rem = 0.0
        self.lost_anim_rem = 0.0
        self.event_hold_rem = 0.0
        self.last_discrete_idx = -1
        self.last_floor = -1
        self.last_cmb = 0.0
        self.last_tot = 0.0
        self.visited_this_run.clear()
        if self.trace:
            f0 = self.trace[0]
            fl0 = int(f0.get("fl", 0))
            self.last_floor = fl0
            self.visited_this_run.add(fl0)
            self.cam_x = float(f0.get("x", -33.0))
            self.cam_y = float(f0.get("y", -19.0))
            self.cam_initialized = True

    def seek_to_time(self, target_t: float, warm_seconds: float = 3.2) -> None:
        """Deterministically fast-forward replay effects to target_t (used for snapshots/video)."""
        if not self.trace:
            return
        was_paused = self.paused
        self.paused = False
        max_t = float(self.trace[-1].get("t", 0.0))
        t_clamped = clamp(target_t, 0.0, max_t)
        self.restart_replay()
        # Collect visited floors up to t_clamped
        for f in self.trace:
            if float(f.get("t", 0.0)) <= t_clamped + 1e-6:
                self.visited_this_run.add(int(f.get("fl", 0)))
        start_t = max(0.0, t_clamped - warm_seconds)
        self.play_t = start_t
        # Snap camera cleanly at start_t
        df0 = self.sample_display_frame()
        self.cam_x, self.cam_y = df0.x, df0.y
        self.cam_initialized = True
        self.last_floor = df0.fl
        self.last_discrete_idx = df0.frame_idx
        self.last_cmb = df0.cmb
        self.last_tot = df0.tot
        dt = 1.0 / 30.0
        while self.play_t + 1e-5 < t_clamped:
            step = min(dt, t_clamped - self.play_t)
            self.step_animation(step)
        self.paused = was_paused

    def _find_bracket(self, t: float) -> tuple[int, int, float]:
        n = len(self.trace)
        if n <= 1:
            return 0, 0, 0.0
        ts = self.exact_t if len(self.exact_t) == n else [float(f.get("t", 0.0)) for f in self.trace]
        t_end = ts[-1]
        if t <= ts[0]:
            return 0, 1, 0.0
        if t >= t_end:
            return n - 1, n - 1, 0.0
        # Binary search for frame index where ts[lo] <= t < ts[lo+1]
        lo, hi = 0, n - 1
        while lo + 1 < hi:
            mid = (lo + hi) >> 1
            if ts[mid] <= t:
                lo = mid
            else:
                hi = mid
        t0 = ts[lo]
        t1 = ts[hi]
        span = t1 - t0
        u = clamp((t - t0) / span, 0.0, 1.0) if span > 1e-6 else 0.0
        return lo, hi, u

    def sample_display_frame(self) -> DisplayFrame:
        if not self.trace:
            return DisplayFrame(
                t=0.0, x=-33.0, y=-19.0, vx=0.0, vy=0.0, yaw=0.0,
                kmh=0.0, rpm=950.0, beta=0.0, st=0.0, th=0.0, br=0.0, bst=0.0,
                ax=0.0, ay=0.0, u=(0.0, 0.0, 0.0, 0.0),
                fl=0, rmp=-1, gear=1, hb=0, cmb=0.0, tot=0.0, mult=1.0,
                dr=0, cl=0, ci=0, zz=0, fc=0, vm=1, frame_idx=0,
            )
        i0, i1, u = self._find_bracket(self.play_t)
        f0 = self.trace[i0]
        f1 = self.trace[i1]
        x0, y0 = float(f0["x"]), float(f0["y"])
        x1, y1 = float(f1["x"]), float(f1["y"])
        fl0, fl1 = int(f0["fl"]), int(f1["fl"])
        has_et = len(self.exact_t) == len(self.trace)
        t0 = self.exact_t[i0] if has_et else float(f0["t"])
        t1 = self.exact_t[i1] if has_et else float(f1["t"])

        # Never interpolate across restart, floor change, or large position jump
        discontinuous = (
            i0 == i1
            or fl0 != fl1
            or t1 <= t0
            or math.hypot(x1 - x0, y1 - y0) > 8.0
        )
        uu = 0.0 if discontinuous else u
        dt_span = max(1e-3, t1 - t0) if not discontinuous else 1.0
        vx = (x1 - x0) / dt_span if not discontinuous else 0.0
        vy = (y1 - y0) / dt_span if not discontinuous else 0.0
        if discontinuous and i0 > 0:
            fp = self.trace[i0 - 1]
            if int(fp["fl"]) == fl0 and float(f0["t"]) > float(fp["t"]):
                dtp = float(f0["t"]) - float(fp["t"])
                vx = (x0 - float(fp["x"])) / dtp
                vy = (y0 - float(fp["y"])) / dtp

        # Smooth C2 cubic B-spline interpolation on de-quantized control points + exact C1 velocity derivative
        n = len(self.trace)
        has_sm = len(self.smooth_xy) == n
        same_prev = i0 > 0 and int(self.trace[i0 - 1]["fl"]) == fl0
        same_next = i1 + 1 < n and int(self.trace[i1 + 1]["fl"]) == fl1
        use_spline = False
        if not discontinuous and same_prev and same_next:
            fm1 = self.trace[i0 - 1]
            fp2 = self.trace[i1 + 1]
            jump_adj = (
                math.hypot(x0 - float(fm1["x"]), y0 - float(fm1["y"])) > 8.0
                or math.hypot(float(fp2["x"]) - x1, float(fp2["y"]) - y1) > 8.0
            )
            if not jump_adj:
                p0 = self.smooth_xy[i0 - 1] if has_sm else (float(fm1["x"]), float(fm1["y"]))
                p1 = self.smooth_xy[i0] if has_sm else (x0, y0)
                p2 = self.smooth_xy[i1] if has_sm else (x1, y1)
                p3 = self.smooth_xy[i1 + 1] if has_sm else (float(fp2["x"]), float(fp2["y"]))
                sx, sy = cubic_bspline_2d(p0, p1, p2, p3, uu)
                svx, svy = cubic_bspline_deriv_2d(p0, p1, p2, p3, uu, 1.0 / dt_span)
                if has_sm:
                    syaw = cubic_bspline_angle(
                        self.smooth_yaw[i0 - 1], self.smooth_yaw[i0],
                        self.smooth_yaw[i1], self.smooth_yaw[i1 + 1], uu
                    )
                else:
                    syaw = cubic_bspline_angle(
                        float(fm1["yaw"]), float(f0["yaw"]), float(f1["yaw"]), float(fp2["yaw"]), uu
                    )
                # Guard: keep spline strictly inside garage walls and clear of nearby pillars
                lin_x, lin_y = lerp(x0, x1, uu), lerp(y0, y1, uu)
                near_wall = abs(sx) > (self.half_x - 1.2) or abs(sy) > (self.half_y - 1.2)
                near_pillar = False
                for px_p, py_p in self.floors_by_idx.get(fl0, {}).get("pillars", ()):
                    if abs(sx - px_p) < 1.35 and abs(sy - py_p) < 1.35:
                        near_pillar = True
                        break
                if near_wall or near_pillar:
                    ix_pos, iy_pos = lin_x, lin_y
                else:
                    ix_pos, iy_pos = sx, sy
                vx, vy = svx, svy
                iyaw = syaw
                use_spline = True

        if not use_spline:
            ix_pos, iy_pos = lerp(x0, x1, uu), lerp(y0, y1, uu)
            iyaw = lerp_angle(float(f0["yaw"]), float(f1["yaw"]), uu)

        def sm_field(key: str) -> float:
            if use_spline:
                return cubic_bspline_scalar(
                    float(self.trace[i0 - 1][key]), float(f0[key]),
                    float(f1[key]), float(self.trace[i1 + 1][key]), uu
                )
            return lerp(float(f0[key]), float(f1[key]), uu)

        u0 = f0.get("u", [0.0, 0.0, 0.0, 0.0])
        u1 = f1.get("u", u0)
        wl0 = f0.get("wl", [25.0, 25.0, 25.0, 25.0])
        wl1 = f1.get("wl", wl0)
        sa0 = f0.get("sa", [0.0, 0.0, 0.0, 0.0])
        sa1 = f1.get("sa", sa0)
        df0 = f0.get("df", [0.0, 0.0, 0.0, 0.0])
        df1 = f1.get("df", df0)
        ce0 = f0.get("ce")
        ck0 = f0.get("ck")
        has_cam = isinstance(ce0, list) and len(ce0) >= 3 and isinstance(ck0, list) and len(ck0) >= 3
        if has_cam:
            ce1 = f1.get("ce", ce0) if isinstance(f1.get("ce"), list) else ce0
            ck1 = f1.get("ck", ck0) if isinstance(f1.get("ck"), list) else ck0
            cam_ex = lerp(float(ce0[0]), float(ce1[0]), uu)
            cam_ey = lerp(float(ce0[1]), float(ce1[1]), uu)
            cam_ez = lerp(float(ce0[2]), float(ce1[2]), uu)
            cam_lx = lerp(float(ck0[0]), float(ck1[0]), uu)
            cam_ly = lerp(float(ck0[1]), float(ck1[1]), uu)
            cam_lz = lerp(float(ck0[2]), float(ck1[2]), uu)
        else:
            cam_ex = ix_pos - math.cos(iyaw) * 8.5
            cam_ey = iy_pos - math.sin(iyaw) * 8.5
            cam_ez = 2.5
            cam_lx = ix_pos
            cam_ly = iy_pos
            cam_lz = 0.2
        return DisplayFrame(
            t=lerp(t0, t1, uu),
            x=ix_pos,
            y=iy_pos,
            vx=vx,
            vy=vy,
            yaw=iyaw,
            kmh=sm_field("kmh"),
            rpm=lerp(float(f0["rpm"]), float(f1["rpm"]), uu),
            beta=sm_field("beta"),
            st=sm_field("st"),
            th=lerp(float(f0["th"]), float(f1["th"]), uu),
            br=lerp(float(f0["br"]), float(f1["br"]), uu),
            bst=lerp(float(f0["bst"]), float(f1["bst"]), uu),
            ax=sm_field("ax"),
            ay=sm_field("ay"),
            u=(
                lerp(float(u0[0]), float(u1[0]), uu),
                lerp(float(u0[1]), float(u1[1]), uu),
                lerp(float(u0[2]), float(u1[2]), uu),
                lerp(float(u0[3]), float(u1[3]), uu),
            ),
            # Exact discrete replay values (never smoothed)
            fl=fl0,
            rmp=int(f0.get("rmp", -1)),
            gear=int(f0.get("g", 1)),
            hb=int(f0.get("hb", 0)),
            cmb=float(f0.get("cmb", 0.0)),
            tot=float(f0.get("tot", 0.0)),
            mult=float(f0.get("m", 1.0)),
            dr=int(f0.get("dr", 0)),
            cl=int(f0.get("cl", 0)),
            ci=int(f0.get("ci", 0)),
            zz=int(f0.get("zz", 0)),
            fc=int(f0.get("fc", 0)),
            vm=int(f0.get("vm", 1 << fl0)),
            frame_idx=i0,
            fl_s=lerp(float(f0.get("fl_s", 0.0)), float(f1.get("fl_s", 0.0)), uu),
            wsp=lerp(float(f0.get("wsp", 0.0)), float(f1.get("wsp", 0.0)), uu),
            sat=lerp(float(f0.get("sat", 0.0)), float(f1.get("sat", 0.0)), uu),
            dlk=lerp(float(f0.get("dlk", 0.0)), float(f1.get("dlk", 0.0)), uu),
            mu=lerp(float(f0.get("mu", 1.0)), float(f1.get("mu", 1.0)), uu),
            wl=(
                lerp(float(wl0[0]), float(wl1[0]), uu),
                lerp(float(wl0[1]), float(wl1[1]), uu),
                lerp(float(wl0[2]), float(wl1[2]), uu),
                lerp(float(wl0[3]), float(wl1[3]), uu),
            ),
            sa=(
                lerp(float(sa0[0]), float(sa1[0]), uu),
                lerp(float(sa0[1]), float(sa1[1]), uu),
                lerp(float(sa0[2]), float(sa1[2]), uu),
                lerp(float(sa0[3]), float(sa1[3]), uu),
            ),
            df=(
                lerp(float(df0[0]), float(df1[0]), uu),
                lerp(float(df0[1]), float(df1[1]), uu),
                lerp(float(df0[2]), float(df1[2]), uu),
                lerp(float(df0[3]), float(df1[3]), uu),
            ),
            zzh=lerp(float(f0.get("zzh", 0.0)), float(f1.get("zzh", 0.0)), uu),
            sth=lerp(float(f0.get("sth", 0.0)), float(f1.get("sth", 0.0)), uu),
            igr=lerp(float(f0.get("igr", 0.0)), float(f1.get("igr", 0.0)), uu),
            flp=int(f0.get("flp", 0)),
            rsx=lerp(float(f0.get("rsx", 0.0)), float(f1.get("rsx", 0.0)), uu),
            rsy=lerp(float(f0.get("rsy", 0.0)), float(f1.get("rsy", 0.0)), uu),
            cam_ex=cam_ex,
            cam_ey=cam_ey,
            cam_ez=cam_ez,
            cam_lx=cam_lx,
            cam_ly=cam_ly,
            cam_lz=cam_lz,
            cam_fov=lerp(float(f0.get("cfov", 1.38)), float(f1.get("cfov", 1.38)), uu),
            cam_yaw_deg=lerp(float(f0.get("cyaw", 0.0)), float(f1.get("cyaw", 0.0)), uu),
            cam_zoom=lerp(float(f0.get("czm", 0.0)), float(f1.get("czm", 0.0)), uu),
            cam_mode=str(f0.get("cm", st_cam_default := self.setup.get("camera", "WIDE"))),
            has_cam=has_cam,
        )

    def _rear_wheels(self, x: float, y: float, yaw: float) -> tuple[float, float, float, float]:
        # Real FD3S rear axle (-1.21 m) and half-track (+/-0.73 m)
        c, s = math.cos(yaw), math.sin(yaw)
        ax, ay = -1.21, 0.73
        rlx = x + ax * c - ay * s
        rly = y + ax * s + ay * c
        rrx = x + ax * c + ay * s
        rry = y + ax * s - ay * c
        return rlx, rly, rrx, rry

    def step_animation(self, dt: float) -> None:
        if self.paused or not self.trace:
            return
        max_t = float(self.trace[-1].get("t", 0.0))
        if max_t <= 0.0:
            return
        next_t = self.play_t + dt
        if next_t > max_t + 0.35:
            # Clean loop restart (never interpolate across restart)
            self.restart_replay()
            return
        self.play_t = next_t

        if not self.reduced_motion:
            self.chevron_t += dt
        if self.floor_trans_elapsed < self.floor_trans_dur:
            self.floor_trans_elapsed = min(self.floor_trans_dur + 0.01, self.floor_trans_elapsed + dt)
        if self.bank_anim_rem > 0.0:
            self.bank_anim_rem = max(0.0, self.bank_anim_rem - dt)
        if self.lost_anim_rem > 0.0:
            self.lost_anim_rem = max(0.0, self.lost_anim_rem - dt)
        if self.event_hold_rem > 0.0:
            self.event_hold_rem = max(0.0, self.event_hold_rem - dt)

        df = self.sample_display_frame()
        self.visited_this_run.add(df.fl)

        # Detect discrete frame changes for floor transitions, bonus events, skids & smoke
        floor_changed = self.last_floor >= 0 and df.fl != self.last_floor
        if floor_changed:
            prev_fl = self.last_floor
            self.floor_trans_from = prev_fl
            self.floor_trans_to = df.fl
            self.floor_trans_elapsed = 0.0 if not self.reduced_motion else self.floor_trans_dur
            self.smoke = [p for p in self.smoke if p.fl == df.fl]
            # Snap chase camera cleanly onto new floor (never smooth across floor change)
            self.cam_x, self.cam_y = df.x, df.y
            self.cam_initialized = True
            dst_name = FLOOR_NAMES.get(df.fl, f"Floor {df.fl + 1}")
            verb = "Climbed to" if df.fl > prev_fl else "Descended to"
            bonus_delta = max(0.0, df.cmb - self.last_cmb)
            if bonus_delta >= 500.0:
                self._set_event(f"{verb} {dst_name} (+{fmt_int(bonus_delta)} floor bonus)", C_ACCENT, 2.8)
            else:
                self._set_event(f"{verb} {dst_name}", C_ACCENT, 2.5)
        elif df.frame_idx != self.last_discrete_idx:
            # Check for bonus banked or bonus lost on discrete frames
            if df.tot > self.last_tot + 0.5:
                banked = df.tot - self.last_tot
                self.bank_anim_amt = banked
                self.bank_anim_rem = 1.6
                self._set_event(f"Bonus banked: +{fmt_int(banked)}", C_GREEN, 2.6)
            elif self.last_cmb >= 50.0 and df.cmb <= 0.5 and df.tot <= self.last_tot + 0.5:
                self.lost_anim_amt = self.last_cmb
                self.lost_anim_rem = 1.8
                self._set_event(f"Drift bonus lost (-{fmt_int(self.last_cmb)})", C_RED, 2.8)

        # Advance rolling wheel rotation for the 3D RX-7 model
        self.wheel_spin += (df.kmh / 3.6) * dt / 0.315

        # Update chase camera with a 2nd-order critically damped spring (C1 continuous velocity, ZERO 15 Hz lurch!)
        spd = math.hypot(df.vx, df.vy)
        if spd > 1.2:
            lead = clamp(spd * 0.22, 0.0, 3.8)
            tx = df.x + (df.vx / spd) * lead
            ty = df.y + (df.vy / spd) * lead
        else:
            tx = df.x + math.cos(df.yaw) * 1.2
            ty = df.y + math.sin(df.yaw) * 1.2
        if not self.cam_initialized or floor_changed:
            self.cam_x, self.cam_y = tx, ty
            self.cam_vx = df.vx
            self.cam_vy = df.vy
            self.cam_initialized = True
        else:
            # Exact analytical critically-damped spring integration (smooth at any dt, zero overshoot)
            omega = 6.2
            e = math.exp(-omega * dt)
            ex = self.cam_x - tx
            ey = self.cam_y - ty
            kx = self.cam_vx + omega * ex
            ky = self.cam_vy + omega * ey
            self.cam_x = tx + (ex + kx * dt) * e
            self.cam_y = ty + (ey + ky * dt) * e
            self.cam_vx = (self.cam_vx - omega * kx * dt) * e
            self.cam_vy = (self.cam_vy - omega * ky * dt) * e

        # Record trail & twin rear skid marks (at 30 fps for silky smooth curves)
        rlx, rly, rrx, rry = self._rear_wheels(df.x, df.y, df.yaw)
        is_skidding = df.dr == 1 or (df.hb == 1 and df.kmh > 10.0)
        seq = len(self.skids) + 1
        if not self.skids or self.skids[-1].fl != df.fl or math.hypot(
            df.x - self.skids[-1].cx, df.y - self.skids[-1].cy
        ) >= 0.45:
            self.skids.append(
                SkidSample(df.fl, rlx, rly, rrx, rry, df.x, df.y, is_skidding, self.play_t, seq)
            )
        # Drop very old skids (> 7 s)
        while self.skids and (self.play_t - self.skids[0].born_t) > 7.5:
            self.skids.popleft()

        # Advance existing tire smoke puffs
        alive: list[SmokePuff] = []
        for p in self.smoke:
            p.age += dt
            if p.age < p.life:
                p.x += p.vx * dt
                p.y += p.vy * dt
                p.vx *= 0.94
                p.vy *= 0.94
                alive.append(p)
        self.smoke = alive

        # Emit deterministic physics-scaled tire smoke from rear wheels while drifting
        if is_skidding and self.smoke_quality > 0.05 and not self.reduced_motion:
            abs_beta = abs(df.beta)
            ang_f = clamp((abs_beta - 7.0) / 30.0, 0.15 if df.hb else 0.0, 1.0)
            spd_f = clamp(df.kmh / 52.0, 0.25, 1.15)
            intensity = clamp(ang_f * spd_f, 0.0, 1.0)
            max_puffs = int(round(44 * self.smoke_quality))
            if intensity > 0.08 and len(self.smoke) < max_puffs:
                # Deterministic puff emission from RL & RR rear tires
                step_tag = int(round(self.play_t * 30.0))
                stride = 1 if self.smoke_quality >= 0.75 else (2 if self.smoke_quality >= 0.4 else 3)
                if step_tag % stride == 0:
                    # Slight deterministic wake drift opposite car travel
                    wvx = -df.vx * 0.14
                    wvy = -df.vy * 0.14
                    for wi, (wx, wy) in enumerate(((rlx, rly), (rrx, rry))):
                        ph = step_tag * 1.37 + wi * 2.41
                        ox = math.cos(ph) * 0.22
                        oy = math.sin(ph) * 0.22
                        self.smoke.append(
                            SmokePuff(
                                fl=df.fl,
                                x=wx + ox,
                                y=wy + oy,
                                vx=wvx + math.cos(ph) * 0.55,
                                vy=wvy + math.sin(ph) * 0.55,
                                age=0.0,
                                life=0.80 + 0.50 * intensity,
                                r0=0.45 + 0.25 * intensity,
                                r1=1.75 + 1.35 * intensity,
                                alpha0=0.34 + 0.30 * intensity,
                            )
                        )

        self.last_discrete_idx = df.frame_idx
        self.last_floor = df.fl
        self.last_cmb = df.cmb
        self.last_tot = df.tot


# ---------------------------------------------------------------------------
# AI Perception & Plain-English Decision Explainer (100% strict camera-frustum vision)
# ---------------------------------------------------------------------------
@dataclass
class AiPerception:
    front_m: float
    left_m: float
    right_m: float
    path_m: float
    path_in_fov: bool
    fov_h_rad: float
    cam_rel_rad: float
    rays_fov: list[tuple[float, float]]  # (rel_angle_from_cam_rad, hit_dist_m)
    pillar_dist_m: float
    pillar_rel_rad: float
    pillar_txt: str
    ramp_dist_m: float
    ramp_rel_rad: float
    ramp_label: str
    ramp_bearing_txt: str
    cam_status_txt: str
    action_txt: str
    reason_txt: str
    decision_col: RGB


def _bearing_words(rel_rad: float) -> str:
    deg = math.degrees(wrap_angle(rel_rad))
    a = abs(deg)
    if a < 14.0:
        return "center screen"
    if a < 42.0:
        return "screen left" if deg > 0 else "screen right"
    return "far left" if deg > 0 else "far right"


def analyze_ai_perception(st: HudState, df: DisplayFrame) -> AiPerception:
    """Compute strict player-camera-frustum clearances, visible landmarks, and decision reason."""
    hx, hy = st.half_x, st.half_y
    ex, ey = df.cam_ex, df.cam_ey
    fx, fy = df.cam_lx - ex, df.cam_ly - ey
    flen = math.hypot(fx, fy)
    if flen > 1e-4:
        fx /= flen
        fy /= flen
    else:
        fx, fy = math.cos(df.yaw), math.sin(df.yaw)
    cam_yaw = math.atan2(fy, fx)
    cam_rel = wrap_angle(cam_yaw - df.yaw)
    rx_dir, ry_dir = fy, -fx  # screen right
    fovy = clamp(df.cam_fov, 0.85, 1.42)
    tan_hx = math.tan(0.5 * fovy) * (16.0 / 9.0)
    fov_h = 2.0 * math.atan(tan_hx)

    pillars = st.floors_by_idx.get(df.fl, {}).get("pillars", ())
    max_r = 45.0

    def cast_from_eye(dx: float, dy: float) -> tuple[float, tuple[float, float] | None]:
        best = max_r
        hit_p: tuple[float, float] | None = None
        if dx > 1e-6:
            best = min(best, max(0.0, (hx - ex) / dx))
        elif dx < -1e-6:
            best = min(best, max(0.0, (-hx - ex) / dx))
        if dy > 1e-6:
            best = min(best, max(0.0, (hy - ey) / dy))
        elif dy < -1e-6:
            best = min(best, max(0.0, (-hy - ey) / dy))
        p_rad = 0.55
        for px, py in pillars:
            rx, ry = px - ex, py - ey
            proj = rx * dx + ry * dy
            if proj <= 0.0 or proj >= best + p_rad:
                continue
            perp2 = rx * rx + ry * ry - proj * proj
            if perp2 < p_rad * p_rad:
                t_hit = proj - math.sqrt(max(0.0, p_rad * p_rad - perp2))
                if 0.0 < t_hit < best:
                    best = t_hit
                    hit_p = (px, py)
        return best, hit_p

    # 24 unoccluded rays strictly inside the camera's horizontal FOV [-fov_h/2 .. +fov_h/2]
    rays_fov: list[tuple[float, float]] = []
    vis_p_dist = 99.0
    vis_p_rel = 0.0
    vis_r_dist = 99.0
    vis_r_rel = 0.0
    vis_r_lbl = "None in view"
    vis_r_bear = ""
    floor_ramps = [r for r in st.ramps if r["lo"] == df.fl or r["hi"] == df.fl]

    n_rays = 24
    for i in range(n_rays):
        u = -1.0 + 2.0 * (i + 0.5) / n_rays
        ux = u * tan_hx
        rdx = fx + ux * rx_dir
        rdy = fy + ux * ry_dir
        rl = math.hypot(rdx, rdy)
        dx, dy = rdx / rl, rdy / rl
        rel_ang = wrap_angle(math.atan2(dy, dx) - cam_yaw)
        d_hit, hit_p = cast_from_eye(dx, dy)
        rays_fov.append((rel_ang, d_hit))
        if hit_p is not None:
            d_car = math.hypot(hit_p[0] - df.x, hit_p[1] - df.y)
            if d_car < vis_p_dist:
                vis_p_dist = d_car
                vis_p_rel = rel_ang
        for r in floor_ramps:
            is_up = (r["lo"] == df.fl)
            py = r["low_y"] if is_up else r["high_y"]
            edir = (1.0 if r["high_y"] > r["low_y"] else -1.0) if is_up else (1.0 if r["low_y"] > r["high_y"] else -1.0)
            if dy * edir <= 1e-6 or (ey - py) * edir > 0.5:
                continue
            tp = (py - ey) / dy
            if 0.25 < tp < d_hit - 0.05:
                hx_p = ex + tp * dx
                if r["min_x"] + 0.2 <= hx_p <= r["max_x"] - 0.2:
                    if tp < vis_r_dist:
                        vis_r_dist = tp
                        vis_r_rel = rel_ang
                        dest = r["hi"] if is_up else r["lo"]
                        side = "East" if r.get("east", True) else "West"
                        vis_r_lbl = f"{side} Ramp {'Up' if is_up else 'Down'} → {FLOOR_CODES.get(dest, '')}"
                        vis_r_bear = _bearing_words(rel_ang)

    # Subtract camera-to-car distance so displayed clearances read naturally from the car!
    cam_to_car = math.hypot(df.x - ex, df.y - ey)
    left_m = max(0.0, min(r[1] for r in rays_fov[:8]) - cam_to_car * 0.5)
    front_m = max(0.0, min(r[1] for r in rays_fov[8:16]) - cam_to_car)
    right_m = max(0.0, min(r[1] for r in rays_fov[16:]) - cam_to_car * 0.5)

    # Slide-path clearance ONLY when travel vector lies inside the camera FOV!
    vel_ang = df.yaw + math.radians(df.beta)
    vel_rel_cam = wrap_angle(vel_ang - cam_yaw)
    path_in_fov = abs(vel_rel_cam) <= (0.5 * fov_h)
    if path_in_fov:
        d_path, _ = cast_from_eye(math.cos(vel_ang), math.sin(vel_ang))
        path_m = max(0.0, d_path - cam_to_car)
    else:
        path_m = 0.0

    if vis_p_dist < 40.0:
        p_gap = max(0.0, vis_p_dist - 1.6)
        p_txt = f"Pillar {p_gap:.1f}m ({_bearing_words(vis_p_rel)})"
    else:
        p_txt = "No pillar in view"

    # Camera rotation & bounded zoom status
    if abs(df.cam_yaw_deg) >= 4.0:
        look_s = f"pan {'L' if df.cam_yaw_deg > 0 else 'R'} {abs(df.cam_yaw_deg):.0f}°"
    else:
        look_s = "centered"
    zoom_s = f"zoom {df.cam_zoom:+.1f}" if abs(df.cam_zoom) >= 0.1 else "zoom 0.0"
    cam_status_txt = f"{df.cam_mode} {int(round(math.degrees(fov_h)))}° FOV · {look_s} · {zoom_s}"

    # Exact plain-English Action description from real 30 Hz gamepad outputs
    st_pct = int(round(abs(df.st) * 100))
    th_pct = int(round(df.th * 100))
    br_pct = int(round(df.br * 100))
    countersteering = (df.dr == 1 and abs(df.st) >= 0.12 and (df.beta * df.st) < -1.2)
    if abs(df.st) < 0.08:
        steer_act = "Wheel straight"
    elif countersteering:
        steer_act = f"Counter-steering {'left' if df.st < 0 else 'right'} {st_pct}%"
    else:
        steer_act = f"Steering {'left' if df.st < 0 else 'right'} {st_pct}%"

    if df.hb:
        pedal_act = f"handbrake + {th_pct}% gas"
    elif br_pct >= 18:
        pedal_act = f"{br_pct}% brake" + (f" + {th_pct}% gas" if th_pct >= 20 else "")
    elif th_pct >= 88:
        pedal_act = f"full gas ({th_pct}%)"
    elif th_pct >= 15:
        pedal_act = f"{th_pct}% gas"
    else:
        pedal_act = "coasting"
    cam_act = ""
    if abs(df.cam_yaw_deg) >= 8.0:
        cam_act = f" · looking {'left' if df.cam_yaw_deg > 0 else 'right'} {abs(df.cam_yaw_deg):.0f}°"
    action_txt = f"{steer_act} + {pedal_act}{cam_act}"

    # Plain-English Causal Reason strictly grounded in visible camera perception + HUD
    abs_b = abs(df.beta)
    turn_dir = "left" if df.beta < 0 else "right"
    if df.zz:
        reason = "HUD shows ZIG-ZAG! — holding one smooth corner arc"
        col = C_RED
    elif df.ci:
        reason = "HUD shows CIRCLING! — opening drift line down aisle"
        col = C_RED
    elif df.rmp >= 0 and df.rmp < len(st.ramps):
        r = st.ramps[df.rmp]
        going_up = (df.fl == r["lo"])
        dest_name = FLOOR_NAMES.get(r["hi"] if going_up else r["lo"], "next floor")
        reason = f"{'climbing' if going_up else 'descending'} ramp cleanly to {dest_name}"
        col = C_ACCENT
    elif df.kmh < 4.0:
        reason = f"launching off the start line on {FLOOR_NAMES.get(df.fl, 'floor')}"
        col = C_WHITE
    elif br_pct >= 20 and front_m < 7.5:
        reason = f"braking for wall/pillar {front_m:.1f}m ahead in camera view"
        col = C_AMBER
    elif df.dr == 1 and countersteering:
        if vis_p_dist < 4.5:
            reason = f"holding {abs_b:.0f}° {turn_dir} drift past visible pillar ({max(0.0, vis_p_dist - 1.6):.1f}m)"
        elif vis_r_dist < 30.0:
            reason = f"spotting {vis_r_lbl} in camera view ({vis_r_dist:.0f}m)"
        else:
            reason = f"balancing {abs_b:.0f}° {turn_dir} drift from {df.cam_mode} view ({df.mult:.1f}x)"
        col = C_GREEN
    elif df.dr == 1:
        if vis_r_dist < 32.0:
            reason = f"angling {abs_b:.0f}° {turn_dir} slide toward visible {vis_r_lbl}"
        else:
            reason = f"deepening {turn_dir} slide ({abs_b:.0f}°) through visible aisle"
        col = C_GREEN
    elif vis_r_dist < 35.0:
        reason = f"spotted {vis_r_lbl} ({vis_r_dist:.0f}m, {vis_r_bear})"
        col = C_ACCENT
    elif df.cmb > 10.0 and df.dr == 0:
        reason = f"HUD shows LINK IT — linking next corner before +{fmt_int(df.cmb)} banks"
        col = C_AMBER
    else:
        reason = f"building speed ({int(round(df.kmh))} km/h) scanning ahead ({cam_status_txt})"
        col = C_WHITE

    return AiPerception(
        front_m=front_m,
        left_m=left_m,
        right_m=right_m,
        path_m=path_m,
        path_in_fov=path_in_fov,
        fov_h_rad=fov_h,
        cam_rel_rad=cam_rel,
        rays_fov=rays_fov,
        pillar_dist_m=vis_p_dist,
        pillar_rel_rad=vis_p_rel,
        pillar_txt=p_txt,
        ramp_dist_m=vis_r_dist,
        ramp_rel_rad=vis_r_rel,
        ramp_label=vis_r_lbl,
        ramp_bearing_txt=vis_r_bear,
        cam_status_txt=cam_status_txt,
        action_txt=action_txt,
        reason_txt=reason,
        decision_col=col,
    )


# ---------------------------------------------------------------------------
# Headline Status Line
# ---------------------------------------------------------------------------
def build_headline(st: HudState, df: DisplayFrame) -> tuple[str, RGB]:
    if st.paused:
        return "Paused — press Space to resume", C_AMBER
    if st.event_hold_rem > 0.0 and st.event_headline:
        return st.event_headline, st.event_col
    if df.zz:
        return f"Zig-zagging penalty active on {FLOOR_NAMES.get(df.fl, 'floor')} — hold your corner drift", C_RED
    if df.ci:
        return f"Circling penalty active on {FLOOR_NAMES.get(df.fl, 'floor')} — widen the line", C_RED
    if df.rmp >= 0 and df.rmp < len(st.ramps):
        r = st.ramps[df.rmp]
        going_up = df.fl == r["lo"]
        dest_fl = r["hi"] if going_up else r["lo"]
        verb = "Climbing to" if going_up else "Descending to"
        dest_name = FLOOR_NAMES.get(dest_fl, f"floor {dest_fl + 1}")
        return f"{verb} {dest_name} at {int(round(df.kmh))} km/h", C_ACCENT
    fl_name = FLOOR_NAMES.get(df.fl, f"floor {df.fl + 1}")
    if df.dr:
        return f"Drifting through {fl_name} at {int(round(df.kmh))} km/h", C_GREEN
    if df.kmh < 2.0:
        return f"Launching on {fl_name}", C_WHITE
    return f"Driving through {fl_name} at {int(round(df.kmh))} km/h", C_WHITE


# ---------------------------------------------------------------------------
# Panel 1: Left Racing Gauges ("The car")
# ---------------------------------------------------------------------------
def draw_big_speed(buf: ScreenBuffer, x: int, y: int, kmh: float, bg_col: RGB) -> None:
    s = f"{int(round(kmh)):>3d}"
    cx = x
    for ch in s:
        glyph = BIG_DIGITS.get(ch, BIG_DIGITS[" "])
        for row_i, seg in enumerate(glyph):
            buf.text(cx, y + row_i, seg, C_WHITE, bg_col, bold=True)
        cx += 4
    buf.text(cx + 1, y + 2, "km/h", C_GRAY, bg_col)


def draw_drift_arc(buf: ScreenBuffer, x: int, y: int, cw: int, ch: int,
                   beta_deg: float, drifting: bool, circling: bool, bg_col: RGB) -> None:
    """High-resolution Braille 2x4 semicircular drift-angle gauge with sweeping needle."""
    can = BrailleCanvas(cw, ch, bg_col)
    pw, ph = can.pw, can.ph
    piv_x = (pw - 1) * 0.5
    piv_y = float(ph - 1)
    # Match terminal cell visual aspect (~1:2.2 cell width:height -> 2x4 Braille dot is ~1:1.1 square)
    rx = min(piv_x - 3.0, (ph - 1.5) * 1.18)
    ry = min(ph - 1.4, rx / 1.18)
    max_ang = 65.0

    # 1. Crisp semicircular arc track (-65° .. +65°), 2 sub-pixels thick
    for step_i in range(-65, 66):
        rad_a = math.radians(step_i)
        sin_a, cos_a = math.sin(rad_a), math.cos(rad_a)
        a_abs = abs(step_i)
        if a_abs < 12:
            col = (74, 88, 112)
        elif circling:
            col = (165, 62, 62)
        elif a_abs < 52:
            col = (46, 134, 84)
        else:
            col = (164, 122, 42)
        for dr in (0.0, -0.85):
            px = int(round(piv_x + sin_a * (rx + dr)))
            py = int(round(piv_y - cos_a * (ry + dr)))
            can.dot(px, py, col, prio=1.0)

    # Tick notches at -60°, -30°, 0°, +30°, +60°
    for tick_deg in (-60, -30, 0, 30, 60):
        ta = math.radians(tick_deg)
        sa, ca = math.sin(ta), math.cos(ta)
        for dr in (-2.2, -1.4):
            px = int(round(piv_x + sa * (rx + dr)))
            py = int(round(piv_y - ca * (ry + dr)))
            can.dot(px, py, C_MUTED if tick_deg != 0 else C_GRAY, prio=1.5)

    # 2. Bright active sweep from 0° to current slip angle
    clamped_b = clamp(beta_deg, -max_ang, max_ang)
    sweep_col = C_RED if circling else (C_GREEN if drifting else C_ACCENT)
    if abs(clamped_b) >= 1.5:
        n_steps = max(8, int(abs(clamped_b) * 1.4))
        for k in range(n_steps + 1):
            a_rad = math.radians(clamped_b * (k / n_steps))
            sa, ca = math.sin(a_rad), math.cos(a_rad)
            for dr in (0.15, -0.75, -1.65):
                px = int(round(piv_x + sa * (rx + dr)))
                py = int(round(piv_y - ca * (ry + dr)))
                can.dot(px, py, sweep_col, prio=3.0)

    # 3. Razor-sharp sweeping needle + glowing pivot
    n_rad = math.radians(clamped_b)
    tip_x = int(round(piv_x + math.sin(n_rad) * (rx - 0.1)))
    tip_y = max(0, min(ph - 1, int(round(piv_y - math.cos(n_rad) * (ry - 0.1)))))
    can.line(int(round(piv_x)), ph - 1, tip_x, tip_y, C_WHITE, prio=5.0)
    # 2x2 pivot hub
    px0 = int(round(piv_x))
    for dx in (-1, 0, 1):
        for dy in (-1, 0):
            can.dot(px0 + dx, ph - 1 + dy, C_ACCENT, prio=6.0)

    # Clean flanking degree labels in the bottom corners outside the arc
    if cw >= 22:
        can.put_text(0, ch - 1, "-60°", C_MUTED, bg_col)
        can.put_text(cw - 4, ch - 1, "+60°", C_MUTED, bg_col)
    can.blit(buf, x, y)


def render_gauges_panel(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                        x: int, y: int, w: int, h: int) -> None:
    buf.fill_rect(x, y, w, h, BG_PANEL)
    ix = x + 2
    iw = max(18, w - 4)
    compact = h < 25
    cy = y + 1

    buf.text(ix, cy, "The car", C_ACCENT, BG_PANEL, bold=True, max_w=iw)
    cy += 1 if compact else 2

    # 1. Hero Speed (3 rows, flush baseline)
    draw_big_speed(buf, ix, cy, df.kmh, BG_PANEL)
    cy += 3 if compact else 4

    # 2. Segmented Gradient Tachometer (green -> amber -> red, redline highlight)
    rpm_frac = clamp(df.rpm / 9000.0, 0.0, 1.0)
    near_redline = df.rpm >= 7800.0
    rpm_col = C_RED if near_redline else (C_AMBER if df.rpm >= 6200.0 else C_WHITE)
    gear_txt = "R" if df.gear < 0 else str(df.gear)
    rpm_lbl = f"{int(round(df.rpm)):,} RPM"
    buf.text(ix, cy, rpm_lbl, rpm_col, BG_PANEL, bold=near_redline)
    g_lbl = f"Gear {gear_txt}"
    buf.text(ix + iw - len(g_lbl), cy, g_lbl, C_WHITE, BG_PANEL, bold=True)
    cy += 1

    seg_w = iw
    lit = int(round(rpm_frac * seg_w))
    red_start = int(round((7800.0 / 9000.0) * seg_w))
    for i in range(seg_w):
        t = i / max(1, seg_w - 1)
        if t < 0.65:
            sc = blend_rgb(C_GREEN, C_AMBER, t / 0.65)
        elif t < 0.86:
            sc = blend_rgb(C_AMBER, C_RED, (t - 0.65) / 0.21)
        else:
            sc = C_RED
        if i < lit:
            if near_redline and i >= lit - 2:
                sc = blend_rgb(sc, C_WHITE, 0.62)
            buf.put(ix + i, cy, "█", sc, BG_PANEL)
        else:
            empty_c = (78, 44, 50) if i >= red_start else C_BAR_EMPTY
            buf.put(ix + i, cy, "▪", empty_c, BG_PANEL)
    cy += 1
    if not compact:
        # Subtle tachometer scale markers (0  3  6  8k  9k)
        buf.text(ix, cy, "0", C_MUTED, BG_PANEL)
        buf.text(ix + int(round(seg_w * 0.33)), cy, "3", C_MUTED, BG_PANEL)
        buf.text(ix + int(round(seg_w * 0.67)), cy, "6", C_MUTED, BG_PANEL)
        buf.text(ix + seg_w - 2, cy, "9k", C_RED if near_redline else C_MUTED, BG_PANEL)
        cy += 1

    # 3. High-Res Braille Drift Angle Arc Gauge + Plain Status
    arc_h = 3 if compact else 4
    if cy + arc_h + 7 <= y + h:
        draw_drift_arc(buf, ix, cy, iw, arc_h, df.beta, df.dr == 1, (df.ci == 1 or df.zz == 1), BG_PANEL)
        cy += arc_h
    abs_b = abs(df.beta)
    if df.zz:
        st_lbl, st_col = "zig-zagging", C_RED
    elif df.ci:
        st_lbl, st_col = "circling", C_RED
    elif df.dr:
        st_lbl, st_col = "drifting", C_GREEN
    else:
        st_lbl, st_col = "tires gripping", C_GRAY
    buf.text(ix, cy, f"Drift angle {abs_b:4.1f}°", C_WHITE, BG_PANEL, bold=df.dr == 1, max_w=iw)
    cy += 1
    buf.text(ix, cy, f"({st_lbl})", st_col, BG_PANEL, max_w=iw)
    cy += 2

    # 4. Dynamic Drift Bonus (grows in emphasis, drops into score when banked, red when lost)
    if st.lost_anim_rem > 0.0:
        pill_bg = (48, 22, 26)
        buf.fill_rect(ix - 1, cy, iw + 2, 1, pill_bg)
        buf.text(ix, cy, f"✕ Bonus lost (-{fmt_int(st.lost_anim_amt)})", C_RED, pill_bg, bold=True, max_w=iw)
        cy += 1
        buf.text(ix, cy, f"Banked {fmt_int(df.tot)} pts", C_GRAY, BG_PANEL, max_w=iw)
        cy += 1
    elif st.bank_anim_rem > 0.0:
        pill_bg = (20, 44, 34)
        buf.fill_rect(ix - 1, cy, iw + 2, 1, pill_bg)
        buf.text(ix, cy, f"↓ +{fmt_int(st.bank_anim_amt)} banked", C_GREEN, pill_bg, bold=True, max_w=iw)
        cy += 1
        buf.text(ix, cy, f"Banked {fmt_int(df.tot)} pts", C_WHITE, BG_PANEL, bold=True, max_w=iw)
        cy += 1
    else:
        if df.cmb >= 10000:
            b_col, b_bold, b_bg = C_AMBER, True, (36, 30, 20)
        elif df.cmb >= 3000:
            b_col, b_bold, b_bg = C_GREEN, True, (18, 34, 28)
        elif df.cmb >= 500:
            b_col, b_bold, b_bg = C_GREEN, True, BG_PANEL
        elif df.cmb > 0:
            b_col, b_bold, b_bg = C_WHITE, False, BG_PANEL
        else:
            b_col, b_bold, b_bg = C_MUTED, False, BG_PANEL
        if b_bg != BG_PANEL:
            buf.fill_rect(ix - 1, cy, iw + 2, 1, b_bg)
        buf.text(ix, cy, f"Drift bonus +{fmt_int(df.cmb)}", b_col, b_bg, bold=b_bold, max_w=iw)
        cy += 1
        mult_s = f"{df.mult:.1f}x multiplier"
        if df.tot > 0.5:
            mult_s += f" · Banked {fmt_int(df.tot)}"
        buf.text(ix, cy, mult_s, C_GRAY, BG_PANEL, max_w=iw)
        cy += 1
    if not compact and cy + 6 <= y + h:
        cy += 1

    # 5. Smooth Controls (Gas, Brake, Steering slider, Handbrake)
    if cy + 4 <= y + h:
        lbl_w = 10
        pct_w = 5
        bar_w = max(8, iw - lbl_w - pct_w)

        buf.text(ix, cy, "Gas", C_GRAY, BG_PANEL)
        buf.hbar(ix + lbl_w, cy, bar_w, df.th, C_GREEN_DIM, C_GREEN, C_BAR_EMPTY, BG_PANEL)
        buf.text(ix + iw - 4, cy, f"{int(round(df.th * 100)):3d}%", C_WHITE, BG_PANEL)
        cy += 1

        buf.text(ix, cy, "Brake", C_GRAY, BG_PANEL)
        buf.hbar(ix + lbl_w, cy, bar_w, df.br, (130, 52, 52), C_RED, C_BAR_EMPTY, BG_PANEL)
        buf.text(ix + iw - 4, cy, f"{int(round(df.br * 100)):3d}%", C_WHITE, BG_PANEL)
        cy += 1

        # Smooth Left / Center / Right Steering Slider
        buf.text(ix, cy, "Steering", C_GRAY, BG_PANEL)
        sl_w = max(9, iw - lbl_w)
        mid = sl_w // 2
        # st < 0 is stick LEFT, st > 0 is stick RIGHT
        knob = int(round(mid + clamp(df.st, -1.0, 1.0) * (mid - 1)))
        knob = max(1, min(sl_w - 2, knob))
        for i in range(sl_w):
            sx = ix + lbl_w + i
            if i == 0:
                buf.put(sx, cy, "◀", C_MUTED, BG_PANEL)
            elif i == sl_w - 1:
                buf.put(sx, cy, "▶", C_MUTED, BG_PANEL)
            elif i == knob:
                buf.put(sx, cy, "●", C_ACCENT, BG_PANEL, bold=True)
            elif i == mid:
                buf.put(sx, cy, "│", C_GRAY, BG_PANEL)
            elif (knob < mid and knob < i < mid) or (knob > mid and mid < i < knob):
                buf.put(sx, cy, "━", C_ACCENT_SOFT, BG_PANEL)
            else:
                buf.put(sx, cy, "─", C_BAR_EMPTY, BG_PANEL)
        cy += 1

        if abs(df.st) < 0.05:
            st_dir = "Center"
        elif df.st < 0:
            st_dir = f"Left {int(round(abs(df.st) * 100))}%"
        else:
            st_dir = f"Right {int(round(abs(df.st) * 100))}%"
        buf.text(ix + lbl_w, cy, st_dir, C_MUTED, BG_PANEL, max_w=iw - lbl_w)
        cy += 1

    if cy < y + h:
        buf.text(ix, cy, "Handbrake", C_GRAY, BG_PANEL)
        if df.hb:
            buf.text(ix + 10, cy, "On", C_AMBER, BG_PANEL, bold=True)
        else:
            buf.text(ix + 10, cy, "Off", C_MUTED, BG_PANEL)


# ---------------------------------------------------------------------------
# Panel 2: Center Chase-Camera Map (The Star!)
# ---------------------------------------------------------------------------
def draw_rx7_car(can: PixelCanvas, df: DisplayFrame,
                 cam_x: float, cam_y: float, m_per_px: float) -> None:
    """Supersampled 2x2 rotated scale Mazda RX-7 FD3S with headlights & taillights."""
    pw, ph = can.pw, can.ph
    cx_p = pw * 0.5
    cy_p = ph * 0.5
    # Real FD3S footprint (4.28m x 1.76m), slight +8% silhouette legibility boost
    hl = 2.30
    hw = 0.98
    c = math.cos(df.yaw)
    s = math.sin(df.yaw)

    # Bounding pixel box around car
    reach_px = int(math.ceil((hl + hw + 1.0) / m_per_px)) + 1
    car_px = int(round(cx_p + (df.x - cam_x) / m_per_px))
    car_py = int(round(cy_p - (df.y - cam_y) / m_per_px))
    x0 = max(0, car_px - reach_px)
    x1 = min(pw - 1, car_px + reach_px)
    y0 = max(0, car_py - reach_px)
    y1 = min(ph - 1, car_py + reach_px)

    tail_col = (255, 110, 110) if df.br > 0.15 else MAP_CAR_TAIL
    braking_boost = 1.0 if df.br > 0.15 else 0.85

    for py in range(y0, y1 + 1):
        for px in range(x0, x1 + 1):
            acc_r = acc_g = acc_b = 0.0
            cov = 0.0
            for sy in (-0.25, 0.25):
                wy = cam_y + (cy_p - (py + sy)) * m_per_px
                dy = wy - df.y
                for sx in (-0.25, 0.25):
                    wx = cam_x + ((px + sx) - cx_p) * m_per_px
                    dx = wx - df.x
                    # Rotate into car-local frame (+lx = forward nose, +ly = car left)
                    lx = dx * c + dy * s
                    ly = -dx * s + dy * c
                    alx = abs(lx)
                    aly = abs(ly)
                    # Sleek tapered nose & rounded FD3S coupe corners
                    taper = 0.22 * max(0.0, (alx - 1.35) / 0.95)
                    if alx <= hl and aly <= (hw - taper):
                        # Classify car feature
                        if lx >= hl - 0.62 and aly >= 0.28:
                            col = MAP_CAR_HEAD
                        elif lx <= -hl + 0.48:
                            col = (
                                int(tail_col[0] * braking_boost),
                                int(tail_col[1] * braking_boost),
                                int(tail_col[2] * braking_boost),
                            )
                        elif -0.82 <= lx <= 0.42 and aly <= hw * 0.66:
                            col = MAP_CAR_GLASS
                        elif aly <= 0.34 and lx > 0.42:
                            col = MAP_CAR_SPEC
                        else:
                            col = MAP_CAR_BODY
                        acc_r += col[0]
                        acc_g += col[1]
                        acc_b += col[2]
                        cov += 0.25
            if cov > 0.0:
                cr = int(acc_r / (cov * 4.0))
                cg = int(acc_g / (cov * 4.0))
                cb = int(acc_b / (cov * 4.0))
                can.blend_px(px, py, (cr, cg, cb), min(1.0, cov * 1.15))


def draw_corner_minimap(can: PixelCanvas, st: HudState, df: DisplayFrame,
                        view_fl: int, cam_x: float, cam_y: float,
                        vw_m: float, vh_m: float) -> None:
    """Compact full-floor minimap inset in top-left corner of the chase map."""
    mm_w = 18 if can.cw >= 58 else 14
    mm_h_px = max(10, int(round(mm_w * (st.half_y / st.half_x))))
    if mm_h_px % 2 == 1:
        mm_h_px += 1
    if mm_w + 4 >= can.pw or mm_h_px + 4 >= can.ph:
        return

    ox, oy = 1, 1
    hx, hy = st.half_x, st.half_y

    # Opaque dark backing + 1px soft frame
    for py in range(oy, oy + mm_h_px + 2):
        for px in range(ox, ox + mm_w + 2):
            border = (
                px == ox or px == ox + mm_w + 1 or py == oy or py == oy + mm_h_px + 1
            )
            can.set_px(px, py, (44, 62, 84) if border else (13, 17, 24))

    def to_mm(wx: float, wy: float) -> tuple[int, int]:
        mx = ox + 1 + int(round(((wx + hx) / (2.0 * hx)) * (mm_w - 1)))
        my = oy + 1 + int(round(((hy - wy) / (2.0 * hy)) * (mm_h_px - 1)))
        return (
            max(ox + 1, min(ox + mm_w, mx)),
            max(oy + 1, min(oy + mm_h_px, my)),
        )

    # Ramps on this floor
    for r in st.ramps:
        if r["lo"] == view_fl or r["hi"] == view_fl:
            is_up = r["lo"] == view_fl
            rc = (42, 130, 92) if is_up else (46, 108, 152)
            x0, y0 = to_mm(r["min_x"], r["high_y"])
            x1, y1 = to_mm(r["max_x"], r["low_y"])
            for py in range(min(y0, y1), max(y0, y1) + 1):
                for px in range(min(x0, x1), max(x0, x1) + 1):
                    can.set_px(px, py, rc)

    for ax, ay, bx, by in st.floors_by_idx.get(view_fl, {}).get("links", ()):
        can.line(*to_mm(ax, ay), *to_mm(bx, by), C_AMBER)

    # Faint pillars
    fl_info = st.floors_by_idx.get(view_fl, {})
    for px_w, py_w in fl_info.get("pillars", []):
        mx, my = to_mm(px_w, py_w)
        can.set_px(mx, my, (62, 72, 88))

    # Faint historical path on this floor up to current time
    step = max(1, len(st.trace) // 180)
    for idx in range(0, min(len(st.trace), df.frame_idx + 1), step):
        tf = st.trace[idx]
        if int(tf.get("fl", -1)) != view_fl:
            continue
        mx, my = to_mm(float(tf["x"]), float(tf["y"]))
        can.blend_px(mx, my, C_GREEN if int(tf.get("dr", 0)) else (74, 86, 104), 0.55)

    # Chase-camera viewport box
    vx0, vy0 = to_mm(cam_x - vw_m * 0.5, cam_y + vh_m * 0.5)
    vx1, vy1 = to_mm(cam_x + vw_m * 0.5, cam_y - vh_m * 0.5)
    for px in range(min(vx0, vx1), max(vx0, vx1) + 1):
        can.blend_px(px, min(vy0, vy1), C_ACCENT_SOFT, 0.75)
        can.blend_px(px, max(vy0, vy1), C_ACCENT_SOFT, 0.75)
    for py in range(min(vy0, vy1), max(vy0, vy1) + 1):
        can.blend_px(min(vx0, vx1), py, C_ACCENT_SOFT, 0.75)
        can.blend_px(max(vx0, vx1), py, C_ACCENT_SOFT, 0.75)

    # Bright car dot on minimap
    if df.fl == view_fl:
        mx, my = to_mm(df.x, df.y)
        can.set_px(mx, my, C_ACCENT)


def draw_external_minimap(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                          view_fl: int, cam_x: float, cam_y: float,
                          vw_m: float, vh_m: float,
                          ox: int, oy: int, cw: int, ch: int) -> None:
    """Crisp full-floor minimap rendered OUTSIDE the real-pixel drone video image."""
    can = PixelCanvas(cw, ch, (14, 18, 26))
    pw, ph = can.pw, can.ph
    hx, hy = st.half_x, st.half_y

    # Subtle outer garage walls
    wall_c = (56, 70, 92)
    for px in range(pw):
        can.set_px(px, 0, wall_c)
        can.set_px(px, ph - 1, wall_c)
    for py in range(ph):
        can.set_px(0, py, wall_c)
        can.set_px(pw - 1, py, wall_c)

    def to_mm(wx: float, wy: float) -> tuple[int, int]:
        mx = 1 + int(round(((wx + hx) / (2.0 * hx)) * (pw - 3)))
        my = 1 + int(round(((hy - wy) / (2.0 * hy)) * (ph - 3)))
        return (max(1, min(pw - 2, mx)), max(1, min(ph - 2, my)))

    # Ramps on this floor (green = up, blue = down)
    for r in st.ramps:
        if r["lo"] == view_fl or r["hi"] == view_fl:
            is_up = r["lo"] == view_fl
            rc = (46, 146, 98) if is_up else (52, 122, 176)
            x0, y0 = to_mm(r["min_x"], r["high_y"])
            x1, y1 = to_mm(r["max_x"], r["low_y"])
            for py in range(min(y0, y1), max(y0, y1) + 1):
                for px in range(min(x0, x1), max(x0, x1) + 1):
                    can.set_px(px, py, rc)

    for ax, ay, bx, by in st.floors_by_idx.get(view_fl, {}).get("links", ()):
        can.line(*to_mm(ax, ay), *to_mm(bx, by), C_AMBER)

    # Subtle structural pillars (blended softly so they never smear into solid walls)
    for px_w, py_w in st.floors_by_idx.get(view_fl, {}).get("pillars", []):
        mx, my = to_mm(px_w, py_w)
        can.blend_px(mx, my, (78, 90, 110), 0.45)

    # Path driven on this floor so far
    step = max(1, len(st.trace) // 180)
    for idx in range(0, min(len(st.trace), df.frame_idx + 1), step):
        tf = st.trace[idx]
        if int(tf.get("fl", -1)) != view_fl:
            continue
        mx, my = to_mm(float(tf["x"]), float(tf["y"]))
        can.blend_px(mx, my, (124, 140, 162), 0.60)

    # True-aspect drone camera viewport outline
    vx0, vy0 = to_mm(cam_x - vw_m * 0.5, cam_y + vh_m * 0.5)
    vx1, vy1 = to_mm(cam_x + vw_m * 0.5, cam_y - vh_m * 0.5)
    xa, xb = min(vx0, vx1), max(vx0, vx1)
    ya, yb = min(vy0, vy1), max(vy0, vy1)
    for px in range(xa, xb + 1):
        can.blend_px(px, ya, C_ACCENT, 0.72)
        can.blend_px(px, yb, C_ACCENT, 0.72)
    for py in range(ya, yb + 1):
        can.blend_px(xa, py, C_ACCENT, 0.72)
        can.blend_px(xb, py, C_ACCENT, 0.72)

    # Bright car marker
    if df.fl == view_fl:
        mx, my = to_mm(df.x, df.y)
        can.set_px(mx, my, C_WHITE)

    can.blit(buf, ox, oy)


def render_map_panel(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                     x: int, y: int, w: int, h: int) -> None:
    # Subtle night-garage active glow header bar + seamless map panel
    in_trans = (not st.reduced_motion) and (st.floor_trans_elapsed < st.floor_trans_dur)
    hdr_bg = (22, 42, 64) if in_trans else BG_GLOW
    buf.fill_rect(x, y, w, h, BG_GLOW)
    buf.fill_rect(x, y, w, 1, hdr_bg)

    if st.mode == "LIVE" and not st.trace:
        st.last_video_rect = None
        buf.text(x + 2, y, "Live training arena", C_ACCENT, hdr_bg, bold=True, max_w=w - 4)
        buf.fill_rect(x + 1, y + 1, w - 2, h - 2, BG_PANEL)
        cy = y + max(2, h // 2 - 4)
        ix = x + 4
        iw = max(20, w - 8)
        n_env = st.envs_count or 98
        buf.text(ix, cy, f"Training {n_env} parallel RX-7 cars across all 7 floors…", C_WHITE, BG_PANEL, bold=True, max_w=iw)
        cy += 2
        buf.text(ix, cy, f"Update {st.upd}/{st.total_updates} · {st.sps/1000.0:.0f}k physics ticks/sec · Elapsed {fmt_hms(st.wall_s)}", C_ACCENT, BG_PANEL, max_w=iw)
        cy += 1
        if st.ev is not None:
            sig_s = f"±{int(round(st.sig[0] * 100))}%" if st.sig else "--"
            buf.text(ix, cy, f"Score accuracy {int(round(clamp(st.ev, 0.0, 1.0) * 100))}% · Exploration {sig_s} · Avg {st.mean_kmh_batch:.0f} km/h ({st.mean_beta_batch:.0f}° slide)", C_GRAY, BG_PANEL, max_w=iw)
            cy += 2
        buf.text(ix, cy, "Live drone replay + AI Vision rays will appear automatically at the first checkpoint.", C_MUTED, BG_PANEL, max_w=iw)
        buf.text(ix, cy + 1, "Press B anytime for the full AI Brain & Vision explainer.", C_GRAY, BG_PANEL, max_w=iw)
        return

    view_fl = df.fl if st.focus_floor is None else st.focus_floor
    inspecting_other = st.focus_floor is not None and st.focus_floor != df.fl

    fl_name = FLOOR_NAMES.get(view_fl, f"Floor {view_fl + 1}")
    fl_code = FLOOR_CODES.get(view_fl, "")

    if st.video_protocol != "halfblock":
        # Real-pixel overhead Metal drone footage mode (minimap & legend strictly OUTSIDE video!)
        if in_trans and not inspecting_other:
            arrow = "▲" if st.floor_trans_to > st.floor_trans_from else "▼"
            verb = "Climbed to" if st.floor_trans_to > st.floor_trans_from else "Descended to"
            buf.text(
                x + 2, y,
                f"{arrow} {verb} {fl_name} (floor {view_fl + 1} of 7)",
                C_WHITE, hdr_bg, bold=True, max_w=w - 4,
            )
        else:
            vis_tag = " · AI Vision ON" if st.ai_vision else ""
            mode_tag = (
                f"inspecting {fl_code} · press A to follow"
                if inspecting_other
                else f"floor {view_fl + 1} of 7 · drone view{vis_tag}"
            )
            buf.text(x + 2, y, f"{fl_name}", C_ACCENT, hdr_bg, bold=True, max_w=w - 4)
            tag_x = x + 2 + len(fl_name) + 2
            buf.text(tag_x, y, mode_tag, C_GRAY, hdr_bg, max_w=max(0, x + w - 2 - tag_x))

        strip_h = 5 if h >= 21 else 4
        vid_x = x + 1
        vid_y = y + 1
        vid_cw = max(16, w - 2)
        vid_ch = max(8, h - 1 - strip_h)
        # Keep video area uniformly filled with opaque near-black spaces so cell-diff never disturbs Kitty image
        buf.fill_rect(vid_x, vid_y, vid_cw, vid_ch, BG_BASE)
        st.last_video_rect = (vid_x, vid_y, vid_cw, vid_ch)

        # External Minimap & Legend / AI Vision Strip directly below (OUTSIDE) the drone video image
        sy = vid_y + vid_ch
        buf.fill_rect(x, sy, w, strip_h, BG_PANEL)
        mm_cw = 20 if w >= 60 else 15
        mm_ch = strip_h
        vw_m = 166.0 if inspecting_other else 27.0
        aspect = (
            float(st.video_px_h) / float(st.video_px_w)
            if (st.video_px_w > 0 and st.video_px_h > 0)
            else (vid_ch * 2.2 / max(1.0, float(vid_cw)))
        )
        vh_m = vw_m * aspect
        draw_external_minimap(
            buf, st, df, view_fl,
            0.0 if inspecting_other else st.cam_x,
            0.0 if inspecting_other else st.cam_y,
            vw_m, vh_m,
            x + 1, sy, mm_cw, mm_ch,
        )

        # Plain-English strip: AI Vision Sight & Decision readout (when V=ON) or clean drone legend (when V=OFF)
        lx = x + 2 + mm_cw + 1
        lw = max(10, x + w - 1 - lx)
        if st.ai_vision:
            perc = analyze_ai_perception(st, df)
            hdr_v = "What the AI sees & decides (V)" if lw >= 34 else "AI Vision (V)"
            buf.text(lx, sy, hdr_v, C_ACCENT, BG_PANEL, bold=True, max_w=lw)
            if lw >= len(hdr_v) + 10:
                buf.text(lx + lw - 8, sy, "North up", C_MUTED, BG_PANEL)
            if strip_h >= 2:
                p0 = buf.text(lx, sy + 1, "Sees: ", C_GRAY, BG_PANEL, bold=True)
                f_col = C_RED if perc.front_m < 3.5 else (C_AMBER if perc.front_m < 8.0 else C_WHITE)
                ramp_short = (
                    f" · Ramp {perc.ramp_dist_m:.0f}m ({perc.ramp_bearing_txt})"
                    if perc.ramp_dist_m < 90.0
                    else " · No ramp in FOV"
                )
                sees_txt = (
                    f"{df.cam_mode} {int(round(math.degrees(perc.fov_h_rad)))}° · Fwd {perc.front_m:.0f}m{ramp_short}"
                    if lw >= 46
                    else f"{df.cam_mode} Fwd {perc.front_m:.0f}m L{perc.left_m:.0f} R{perc.right_m:.0f}"
                )
                buf.text(p0, sy + 1, sees_txt, f_col, BG_PANEL, max_w=max(0, lx + lw - p0))
            if strip_h >= 3:
                p0 = buf.text(lx, sy + 2, "Does: ", C_GRAY, BG_PANEL, bold=True)
                buf.text(p0, sy + 2, perc.action_txt, C_WHITE, BG_PANEL, bold=True, max_w=max(0, lx + lw - p0))
            if strip_h >= 4:
                p0 = buf.text(lx, sy + 3, "Why:  ", C_GRAY, BG_PANEL, bold=True)
                buf.text(p0, sy + 3, perc.reason_txt, perc.decision_col, BG_PANEL, max_w=max(0, lx + lw - p0))
            if strip_h >= 5:
                p0 = buf.text(lx, sy + 4, "Cone: ", C_MUTED, BG_PANEL)
                p1 = buf.text(p0, sy + 4, "━ ", C_ACCENT, BG_PANEL)
                p2 = buf.text(p1, sy + 4, "FOV ", C_MUTED, BG_PANEL, max_w=max(0, lx + lw - p1))
                p3 = buf.text(p2, sy + 4, "━ ", C_RED, BG_PANEL)
                p4 = buf.text(p3, sy + 4, "Close ", C_MUTED, BG_PANEL, max_w=max(0, lx + lw - p3))
                p5 = buf.text(p4, sy + 4, "○ ", C_ACCENT, BG_PANEL)
                p6 = buf.text(p5, sy + 4, "Cam/Pillar ", C_MUTED, BG_PANEL, max_w=max(0, lx + lw - p5))
                if p6 + 10 <= lx + lw:
                    p7 = buf.text(p6, sy + 4, "━ ", C_GREEN, BG_PANEL)
                    buf.text(p7, sy + 4, "Ramp", C_MUTED, BG_PANEL, max_w=max(0, lx + lw - p7))
        else:
            buf.text(lx, sy, "Map legend", C_ACCENT, BG_PANEL, bold=True, max_w=lw)
            north_s = "North up"
            if lw >= len("Map legend") + len(north_s) + 2:
                buf.text(lx + lw - len(north_s), sy, north_s, C_MUTED, BG_PANEL)
            if strip_h >= 2:
                px_cursor = buf.text(lx, sy + 1, "■ ", C_RX7_RED, BG_PANEL, bold=True)
                line1 = (
                    "Red RX-7: car (headlights & brake glow)"
                    if lw >= 42
                    else "Red RX-7 (lights & steering)"
                )
                buf.text(px_cursor, sy + 1, line1, C_WHITE, BG_PANEL, max_w=max(0, lx + lw - px_cursor))
            if strip_h >= 3:
                px_cursor = buf.text(lx, sy + 2, "■ ", (96, 106, 122), BG_PANEL)
                line2 = (
                    "Dark rubber: tire tracks · Smoke: slip"
                    if lw >= 42
                    else "Rubber tracks · Tire smoke"
                )
                buf.text(px_cursor, sy + 2, line2, C_GRAY, BG_PANEL, max_w=max(0, lx + lw - px_cursor))
            if strip_h >= 4:
                px_cursor = buf.text(lx, sy + 3, "□ ", C_ACCENT, BG_PANEL, bold=True)
                line3 = (
                    "Minimap: blue box = view · dot = car"
                    if lw >= 40
                    else "Minimap: view box · car"
                )
                buf.text(px_cursor, sy + 3, line3, C_GRAY, BG_PANEL, max_w=max(0, lx + lw - px_cursor))
            if strip_h >= 5:
                p0 = buf.text(lx, sy + 4, "■ ", C_GREEN, BG_PANEL)
                p1 = buf.text(p0, sy + 4, "Up ramp   ", C_MUTED, BG_PANEL, max_w=max(0, lx + lw - p0))
                if p1 + 11 <= lx + lw:
                    p2 = buf.text(p1, sy + 4, "■ ", C_ACCENT, BG_PANEL)
                    buf.text(p2, sy + 4, "Down ramp", C_MUTED, BG_PANEL, max_w=max(0, lx + lw - p2))
        return

    st.last_video_rect = None
    mode_tag = (
        f"inspecting {fl_code} · press A to follow"
        if inspecting_other
        else f"floor {view_fl + 1} of 7 · chase cam"
    )
    buf.text(x + 2, y, f"{fl_name}", C_ACCENT, BG_GLOW, bold=True, max_w=w - 4)
    tag_x = x + 2 + len(fl_name) + 2
    buf.text(tag_x, y, mode_tag, C_GRAY, BG_GLOW, max_w=max(0, x + w - 2 - tag_x))

    # Reserve 1 row top header + 1 row bottom legend
    map_x = x + 1
    map_y = y + 1
    map_cw = max(16, w - 2)
    map_ch = max(8, h - 2)
    can = PixelCanvas(map_cw, map_ch, MAP_VOID)
    pw, ph = can.pw, can.ph

    hx, hy = st.half_x, st.half_y
    if inspecting_other:
        # Full-floor fit at exact aspect ratio when inspecting another floor
        m_per_px = max((2.0 * hx + 8.0) / pw, (2.0 * hy + 8.0) / ph)
        cam_x, cam_y = 0.0, 0.0
    else:
        # Chase camera: ~42-46 m across so the rotated RX-7, pillars, skids & smoke shine
        target_span_m = 46.0 if map_cw >= 64 else 42.0
        m_per_px = target_span_m / pw
        vw_m = pw * m_per_px
        vh_m = ph * m_per_px
        # Clamp camera softly so most of the viewport stays over the drivable garage
        max_cx = max(0.0, hx - vw_m * 0.34)
        max_cy = max(0.0, hy - vh_m * 0.34)
        cam_x = clamp(st.cam_x, -max_cx, max_cx)
        cam_y = clamp(st.cam_y, -max_cy, max_cy)

    vw_m = pw * m_per_px
    vh_m = ph * m_per_px
    cx_p = pw * 0.5
    cy_p = ph * 0.5

    def world_to_px(wx: float, wy: float) -> tuple[int, int]:
        return (
            int(round(cx_p + (wx - cam_x) / m_per_px)),
            int(round(cy_p - (wy - cam_y) / m_per_px)),
        )

    # Pre-filter ramps touching view_fl
    floor_ramps = [r for r in st.ramps if r["lo"] == view_fl or r["hi"] == view_fl]

    # 1. Floor asphalt, subtle grid/bay lines, shaded ramps + moving chevrons, outer walls
    wall_t = max(1.1, m_per_px * 1.15)
    grid_t = m_per_px * 0.55
    px_arr = can.px
    chev_phase = st.chevron_t * 6.0

    for py in range(ph):
        wy = cam_y + (cy_p - py) * m_per_px
        awy = abs(wy)
        row_off = py * pw
        out_y = awy > hy + wall_t
        if out_y:
            continue
        on_wall_y = awy >= hy - wall_t * 0.5
        in_bay_y = (hy - 7.5 <= awy <= hy - 1.5) or (awy <= 4.8)
        on_grid_y = abs((wy + hy) % 12.0 - 6.0) < grid_t

        for px in range(pw):
            wx = cam_x + (px - cx_p) * m_per_px
            awx = abs(wx)
            if awx > hx + wall_t:
                continue
            on_wall_x = awx >= hx - wall_t * 0.5
            if on_wall_x or on_wall_y:
                inner_edge = awx < hx and awy < hy
                px_arr[row_off + px] = MAP_WALL_SHADE if inner_edge and not (
                    awx >= hx - wall_t * 0.15 or awy >= hy - wall_t * 0.15
                ) else MAP_WALL
                continue

            # Check ramps on this floor
            in_ramp = False
            for r in floor_ramps:
                y_lo = min(r["low_y"], r["high_y"])
                y_hi = max(r["low_y"], r["high_y"])
                if r["min_x"] - wall_t * 0.8 <= wx <= r["max_x"] and y_lo <= wy <= y_hi:
                    is_up = r["lo"] == view_fl
                    # Solid divider wall on inner edge of the ramp corridor (leaving entrance open)
                    inner_x = r["min_x"] if r["east"] else r["max_x"]
                    open_y = r["low_y"] if is_up else r["high_y"]
                    near_open = abs(wy - open_y) < 3.5
                    if abs(wx - inner_x) <= wall_t * 0.65 and not near_open:
                        px_arr[row_off + px] = MAP_WALL
                        in_ramp = True
                        break
                    if r["min_x"] <= wx <= r["max_x"]:
                        span_y = max(1.0, r["high_y"] - r["low_y"])
                        t_slope = clamp((wy - r["low_y"]) / span_y, 0.0, 1.0)
                        base_c = (
                            blend_rgb(MAP_RAMP_UP_LO, MAP_RAMP_UP_HI, t_slope)
                            if is_up
                            else blend_rgb(MAP_RAMP_DN_LO, MAP_RAMP_DN_HI, 1.0 - t_slope)
                        )
                        # Animated moving chevrons pointing along climb/descent direction
                        cx_r = 0.5 * (r["min_x"] + r["max_x"])
                        across = abs(wx - cx_r)
                        dir_s = 1.0 if r["high_y"] > r["low_y"] else -1.0
                        travel_s = dir_s if is_up else -dir_s
                        along = (wy - r["low_y"]) * travel_s
                        # +across puts the tip ahead along travel_s (pointing UP on climbs, DOWN on descents)
                        v_coord = (along - chev_phase + across * 0.60) % 6.5
                        if across < 4.6 and v_coord < 1.15:
                            chev_c = C_GREEN if is_up else C_ACCENT
                            base_c = blend_rgb(base_c, chev_c, 0.48)
                        px_arr[row_off + px] = base_c
                        in_ramp = True
                        break
            if in_ramp:
                continue

            # Subtle driving aisle vs bay depth + faint floor markings
            col = MAP_AISLE if (8.0 <= awy <= 18.0 or (hy - 16.0) <= awy <= (hy - 8.0)) else MAP_ASPHALT
            if on_grid_y or abs((wx + hx) % 12.0 - 6.0) < grid_t:
                col = MAP_GRID
            elif in_bay_y and abs((wx + (hx - 10.0)) % 3.0) < grid_t * 0.85 and awx <= hx - 10.0:
                col = MAP_GRID
            elif abs(awy - 14.0) < grid_t * 0.7 and (int(math.floor(wx / 4.0)) & 1) == 0 and awx < hx - 10.0:
                col = MAP_GRID
            px_arr[row_off + px] = col

    # 2. Subtle headlight cone projecting ahead of the RX-7 (gives clear direction & night mood)
    if df.fl == view_fl and not inspecting_other:
        hc = math.cos(df.yaw)
        hs = math.sin(df.yaw)
        h_reach = int(math.ceil(13.0 / m_per_px))
        cpx, cpy = world_to_px(df.x, df.y)
        for py in range(max(0, cpy - h_reach), min(ph, cpy + h_reach + 1)):
            wy = cam_y + (cy_p - py) * m_per_px
            dy = wy - df.y
            for px in range(max(0, cpx - h_reach), min(pw, cpx + h_reach + 1)):
                wx = cam_x + (px - cx_p) * m_per_px
                dx = wx - df.x
                lx = dx * hc + dy * hs
                if 1.9 <= lx <= 12.5:
                    ly = abs(-dx * hs + dy * hc)
                    half_cone = 0.85 + (lx - 1.9) * 0.34
                    if ly <= half_cone:
                        att = (1.0 - (lx - 1.9) / 10.6) * (1.0 - (ly / half_cone) ** 2)
                        if att > 0.04:
                            can.add_px(px, py, int(22 * att), int(23 * att), int(18 * att))

    # 3. Trail & Twin Rear Skid Marks (strictly 2 trail colors: drifting vs not drifting, fading)
    skid_list = [s for s in st.skids if s.fl == view_fl]
    prev_s: SkidSample | None = None
    for sk in skid_list:
        age = max(0.0, st.play_t - sk.born_t)
        if sk.dr:
            fade = clamp(1.0 - age / 6.5, 0.0, 1.0)
            if fade <= 0.02:
                prev_s = sk
                continue
            # Recent drifting skids glow emerald-green, maturing into dark rubber as they age
            track_col = blend_rgb(MAP_SKID_CORE, C_GREEN, 0.72 * (fade ** 0.75))
            alpha = 0.30 + 0.60 * fade
            p_rl = world_to_px(sk.rlx, sk.rly)
            p_rr = world_to_px(sk.rrx, sk.rry)
            if prev_s is not None and prev_s.dr and (sk.seq - prev_s.seq) <= 2:
                o_rl = world_to_px(prev_s.rlx, prev_s.rly)
                o_rr = world_to_px(prev_s.rrx, prev_s.rry)
                if abs(p_rl[0] - o_rl[0]) + abs(p_rl[1] - o_rl[1]) < 14:
                    can.line(o_rl[0], o_rl[1], p_rl[0], p_rl[1], track_col, alpha)
                    can.line(o_rr[0], o_rr[1], p_rr[0], p_rr[1], track_col, alpha)
                    # Subtle dark rubber edge softens diagonal pixel stepping
                    mx = (o_rl[0] + p_rr[0]) // 2
                    my = (o_rl[1] + p_rr[1]) // 2
                    can.blend_px(mx, my, MAP_SKID_CORE, 0.20 * fade)
            else:
                can.blend_px(p_rl[0], p_rl[1], track_col, alpha)
                can.blend_px(p_rr[0], p_rr[1], track_col, alpha)
        else:
            fade = clamp(1.0 - age / 3.2, 0.0, 1.0)
            if fade > 0.04:
                p_c = world_to_px(sk.cx, sk.cy)
                if prev_s is not None and not prev_s.dr and (sk.seq - prev_s.seq) <= 2:
                    o_c = world_to_px(prev_s.cx, prev_s.cy)
                    if abs(p_c[0] - o_c[0]) + abs(p_c[1] - o_c[1]) < 14:
                        can.line(o_c[0], o_c[1], p_c[0], p_c[1], MAP_DRIVE_TRAIL, 0.55 * fade)
                else:
                    can.blend_px(p_c[0], p_c[1], MAP_DRIVE_TRAIL, 0.55 * fade)
        prev_s = sk

    for ax, ay, bx, by in st.floors_by_idx.get(view_fl, {}).get("links", ()):
        can.line(*world_to_px(ax, ay), *world_to_px(bx, by), C_AMBER)

    # 4. Solid Structural Pillars with Drop Shadow (popping off the floor in 2.5D)
    fl_info = st.floors_by_idx.get(view_fl, {})
    p_half = max(0.55, 0.48)
    for px_w, py_w in fl_info.get("pillars", []):
        if abs(px_w - cam_x) > vw_m * 0.55 + 2.0 or abs(py_w - cam_y) > vh_m * 0.55 + 2.0:
            continue
        # Shadow slightly bottom-right
        sx0, sy0 = world_to_px(px_w - p_half + 0.55, py_w + p_half - 0.55)
        sx1, sy1 = world_to_px(px_w + p_half + 0.55, py_w - p_half - 0.55)
        for py in range(min(sy0, sy1), max(sy0, sy1) + 1):
            for px in range(min(sx0, sx1), max(sx0, sx1) + 1):
                can.blend_px(px, py, MAP_SHADOW, 0.65)
        # Pillar block + crisp top-left highlight
        bx0, by0 = world_to_px(px_w - p_half, py_w + p_half)
        bx1, by1 = world_to_px(px_w + p_half, py_w - p_half)
        xa, xb = min(bx0, bx1), max(bx0, bx1)
        ya, yb = min(by0, by1), max(by0, by1)
        for py in range(ya, yb + 1):
            for px in range(xa, xb + 1):
                col = MAP_PILLAR_HI if (px == xa and py == ya and (xb > xa or yb > ya)) else MAP_PILLAR
                can.set_px(px, py, col)

    # 5. Expanding, Dissolving Tire Smoke (physics-scaled from rear tires)
    for puff in st.smoke:
        if puff.fl != view_fl:
            continue
        t_life = clamp(puff.age / puff.life, 0.0, 1.0)
        rad = lerp(puff.r0, puff.r1, math.sqrt(t_life))
        alpha_c = puff.alpha0 * ((1.0 - t_life) ** 1.45)
        if alpha_c <= 0.03:
            continue
        ppx, ppy = world_to_px(puff.x, puff.y)
        r_px = int(math.ceil(rad / m_per_px))
        if ppx + r_px < 0 or ppx - r_px >= pw or ppy + r_px < 0 or ppy - r_px >= ph:
            continue
        smoke_col = blend_rgb(MAP_SMOKE, (112, 126, 146), t_life * 0.65)
        for py in range(max(0, ppy - r_px), min(ph, ppy + r_px + 1)):
            wy = cam_y + (cy_p - py) * m_per_px
            dy = wy - puff.y
            for px in range(max(0, ppx - r_px), min(pw, ppx + r_px + 1)):
                wx = cam_x + (px - cx_p) * m_per_px
                dx = wx - puff.x
                d = math.hypot(dx, dy)
                if d < rad:
                    falloff = (1.0 - d / rad) ** 1.35
                    can.blend_px(px, py, smoke_col, alpha_c * falloff)

    # 6. Optional AI Vision camera-frustum rays on half-block map + Rotated Scale RX-7 Car
    if df.fl == view_fl:
        if st.ai_vision and not inspecting_other:
            perc = analyze_ai_perception(st, df)
            e_px, e_py = world_to_px(df.cam_ex, df.cam_ey)
            cam_yaw = math.atan2(df.cam_ly - df.cam_ey, df.cam_lx - df.cam_ex)
            for rel_a, hit_m in perc.rays_fov:
                wa = cam_yaw + rel_a
                draw_d = min(hit_m, 22.0)
                ex, ey = world_to_px(df.cam_ex + math.cos(wa) * draw_d, df.cam_ey + math.sin(wa) * draw_d)
                rc = C_RED if hit_m < 7.0 else (C_AMBER if hit_m < 14.0 else C_GREEN)
                ra = 0.65 if hit_m < 7.0 else (0.38 if hit_m < 14.0 else 0.20)
                can.line(e_px, e_py, ex, ey, rc, ra)
            # Draw left/right FOV boundary rays + camera eye dot
            half_fov = 0.5 * perc.fov_h_rad
            for edge_a in (cam_yaw - half_fov, cam_yaw + half_fov):
                fx, fy = world_to_px(df.cam_ex + math.cos(edge_a) * 18.0, df.cam_ey + math.sin(edge_a) * 18.0)
                can.line(e_px, e_py, fx, fy, C_ACCENT, 0.70)
            if perc.ramp_dist_m < 45.0:
                ra = cam_yaw + perc.ramp_rel_rad
                bd = min(perc.ramp_dist_m, 18.0)
                bx, by = world_to_px(df.cam_ex + math.cos(ra) * bd, df.cam_ey + math.sin(ra) * bd)
                can.line(e_px, e_py, bx, by, C_ACCENT, 0.78)
        draw_rx7_car(can, df, cam_x, cam_y, m_per_px)

    # 7. Crisp Ramp Labels overlaid beside visible ramp corridors (kept in view while on/near ramp)
    for r in floor_ramps:
        is_up = r["lo"] == view_fl
        dest = r["hi"] if is_up else r["lo"]
        lbl = f"UP → {FLOOR_CODES.get(dest, '')}" if is_up else f"DN → {FLOOR_CODES.get(dest, '')}"
        y_lo = min(r["low_y"], r["high_y"])
        y_hi = max(r["low_y"], r["high_y"])
        # Only label if part of this ramp overlaps the viewport
        if r["max_x"] < cam_x - vw_m * 0.55 or r["min_x"] > cam_x + vw_m * 0.55:
            continue
        if y_hi < cam_y - vh_m * 0.55 or y_lo > cam_y + vh_m * 0.55:
            continue
        anchor_y = clamp(
            r["low_y"] if is_up else r["high_y"],
            max(y_lo + 3.0, cam_y - vh_m * 0.34),
            min(y_hi - 3.0, cam_y + vh_m * 0.34),
        )
        lx_w = (r["min_x"] - 2.0) if r["east"] else (r["max_x"] + 2.0)
        px_l, py_l = world_to_px(lx_w, anchor_y)
        cx_l = px_l - (len(lbl) if r["east"] else 0)
        cy_l = py_l // 2
        if 1 <= cx_l and cx_l + len(lbl) < map_cw - 1 and 1 <= cy_l < map_ch - 1:
            can.put_text(
                cx_l,
                cy_l,
                lbl,
                C_GREEN if is_up else C_ACCENT,
                (14, 24, 30) if is_up else (14, 22, 34),
                bold=True,
            )

    # 8. Floor-Change Transition Sweep (< 0.5 s)
    if not st.reduced_motion and st.floor_trans_elapsed < st.floor_trans_dur and not inspecting_other:
        tf = clamp(st.floor_trans_elapsed / st.floor_trans_dur, 0.0, 1.0)
        climbing = st.floor_trans_to > st.floor_trans_from
        band_y = int(round((1.0 - tf) * (ph - 1))) if climbing else int(round(tf * (ph - 1)))
        for dy in range(-3, 4):
            ry = band_y + dy
            if 0 <= ry < ph:
                a = (1.0 - abs(dy) / 4.0) * (1.0 - tf) * 0.55
                for px in range(pw):
                    can.blend_px(px, ry, C_ACCENT, a)
        arrow = "▲" if climbing else "▼"
        banner = f" {arrow} {FLOOR_NAMES.get(st.floor_trans_to, '')} (floor {st.floor_trans_to + 1}/7) "
        bx = max(1, (map_cw - len(banner)) // 2)
        by = max(1, map_ch // 2 - 2)
        can.put_text(bx, by, banner, C_WHITE, (20, 48, 72), bold=True)

    # 9. Corner Full-Floor Minimap (in chase mode only)
    if not inspecting_other:
        draw_corner_minimap(can, st, df, view_fl, cam_x, cam_y, vw_m, vh_m)

    can.blit(buf, map_x, map_y)

    # 10. Exact Legend Matching Every Color on the Map (1 row at bottom of map panel)
    ly = y + h - 1
    lx = x + 2
    if w >= 60:
        items: list[tuple[str, RGB, str]] = [
            ("■", C_ACCENT, " Car  "),
            ("■", C_GREEN, " Drifting skids  "),
            ("■", MAP_DRIVE_TRAIL, " Driving  "),
            ("■", MAP_PILLAR, " Pillar  "),
            ("▒", C_GREEN, " Ramp"),
        ]
    else:
        items = [
            ("■", C_ACCENT, " Car "),
            ("■", C_GREEN, " Drift "),
            ("■", MAP_DRIVE_TRAIL, " Drive "),
            ("■", MAP_PILLAR, " Pillar "),
            ("▒", C_GREEN, " Ramp"),
        ]
    for sym, scol, txt in items:
        if lx + len(sym) + len(txt) <= x + w - 1:
            lx = buf.text(lx, ly, sym, scol, BG_GLOW, bold=(scol == C_ACCENT))
            lx = buf.text(lx, ly, txt, C_GRAY, BG_GLOW)


# ---------------------------------------------------------------------------
# Panel 3: Right 7-Story Cutaway Tower ("Tower & Floor Scores")
# ---------------------------------------------------------------------------
def render_tower_panel(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                       x: int, y: int, w: int, h: int) -> None:
    buf.fill_rect(x, y, w, h, BG_PANEL)
    ix = x + 2
    iw = max(24, w - 4)
    cy = y + 1

    buf.text(ix, cy, "7-story garage cutaway", C_ACCENT, BG_PANEL, bold=True, max_w=iw)
    cy += 1
    buf.text(ix, cy, "Score per 60-second run", C_MUTED, BG_PANEL, max_w=iw)
    cy += 2

    by_floor = {
        LEVEL_TO_FLOOR.get(int(c.get("idx", i)), i): c for i, c in enumerate(st.courses)
    }
    max_sc = max((float(c.get("score", 0.0)) for c in st.courses), default=1000.0)
    max_sc = max(max_sc, 1000.0)

    # Check if we have vertical space for inter-floor cutaway ramp shafts (13 rows = 7 floors + 6 shafts)
    use_shafts = h >= 22
    in_trans = (not st.reduced_motion) and (st.floor_trans_elapsed < st.floor_trans_dur)
    car_on_shaft = use_shafts and (
        df.rmp >= 0 or (in_trans and st.floor_trans_elapsed < st.floor_trans_dur * 0.65)
    )

    # Roof parapet cap above Roof Deck
    shaft_w = 5  # left cutaway architectural column [│ ▸ │]
    buf.text(ix, cy - 1, "┌───┐", C_TOWER_LINE, BG_PANEL)

    for pos_i, (fidx, _code, name) in enumerate(FLOOR_ORDER_TOP_DOWN):
        if cy >= y + h - 4:
            break
        is_car_floor = df.fl == fidx
        show_car_on_floor = is_car_floor and not car_on_shaft
        is_inspected = st.focus_floor == fidx
        is_visited = fidx in st.visited_this_run or ((df.vm & (1 << fidx)) != 0)
        is_arrival_glow = in_trans and st.floor_trans_to == fidx

        row_bg = (
            (22, 42, 64)
            if is_arrival_glow
            else (BG_PANEL_HI if (is_car_floor or is_inspected) else (BG_VISITED if is_visited else BG_PANEL))
        )
        buf.fill_rect(x + 1, cy, w - 2, 1, row_bg)

        # Left soft sky-blue edge glow on active floor
        if is_car_floor:
            buf.put(x + 1, cy, "▌", C_ACCENT, row_bg, bold=True)
        elif is_visited:
            buf.put(x + 1, cy, "▏", C_GREEN_DIM, row_bg)

        # Cutaway building shaft cell [│ ▸ │]
        wall_col = C_ACCENT if is_car_floor else (C_GRAY if is_visited else C_TOWER_LINE)
        buf.put(ix, cy, "│", wall_col, row_bg)
        if show_car_on_floor:
            buf.text(ix + 1, cy, " ▸ ", C_ACCENT, row_bg, bold=True)
        elif is_visited:
            buf.text(ix + 1, cy, " • ", C_GREEN, row_bg)
        else:
            buf.text(ix + 1, cy, "   ", C_MUTED, row_bg)
        buf.put(ix + 4, cy, "│", wall_col, row_bg)

        # Full floor name (14 chars — NEVER truncated!)
        name_x = ix + shaft_w + 1
        name_col = C_ACCENT if is_car_floor else (C_WHITE if is_visited else C_GRAY)
        buf.text(name_x, cy, f"{name:<14s}", name_col, row_bg, bold=is_car_floor)

        c = by_floor.get(fidx)
        rem_x = name_x + 15
        rem_w = max(0, x + w - 2 - rem_x)
        if c is None:
            buf.text(rem_x, cy, "--", C_MUTED, row_bg)
        else:
            sc = float(c.get("score", 0.0))
            imp = int(c.get("imp", 0))
            circ = float(c.get("circ", 0.0))
            zz = float(c.get("zz", 0.0))
            sc_str = f"{fmt_int(sc):>6s}"
            exc_str = ""
            exc_col = C_RED
            if imp > 0:
                exc_str = f" {imp}!"
                exc_col = C_RED
            elif zz > 5.0:
                exc_str = " zz"
                exc_col = C_RED
            elif circ > 5.0:
                exc_str = " circ"
                exc_col = C_AMBER

            bar_w = max(0, rem_w - len(sc_str) - len(exc_str) - 1)
            if bar_w >= 3:
                c0 = C_ACCENT_SOFT if not is_car_floor else C_ACCENT
                c1 = C_GREEN if imp == 0 else C_RED
                buf.hbar(rem_x, cy, bar_w, sc / max_sc, c0, c1, C_BAR_EMPTY, row_bg)
                sc_x = rem_x + bar_w + 1
            else:
                sc_x = rem_x
            sc_col = C_WHITE if (is_car_floor or sc >= 25000) else C_GRAY
            buf.text(sc_x, cy, sc_str, sc_col, row_bg, bold=is_car_floor)
            if exc_str:
                buf.text(sc_x + len(sc_str), cy, exc_str, exc_col, row_bg, bold=True)
        cy += 1

        # Inter-floor cutaway slab + alternating East/West ramp connector
        if use_shafts and pos_i < len(FLOOR_ORDER_TOP_DOWN) - 1 and cy < y + h - 4:
            lo_f = fidx - 1
            hi_f = fidx
            east_ramp = (lo_f % 2 == 0)
            on_this_ramp = (df.rmp == lo_f) or (
                in_trans and {st.floor_trans_from, st.floor_trans_to} == {lo_f, hi_f}
            )
            r_col = C_ACCENT if on_this_ramp else (C_GREEN_DIM if (lo_f in st.visited_this_run and hi_f in st.visited_this_run) else C_TOWER_LINE)
            if on_this_ramp:
                glyph = "│ ▸╱│" if east_ramp else "│╲▸ │"
                buf.text(ix, cy, glyph, C_ACCENT, BG_PANEL, bold=True)
            else:
                glyph = "├──╱┤" if east_ramp else "├╲──┤"
                buf.text(ix, cy, glyph, r_col, BG_PANEL)
            cy += 1

    # Foundation base under B2 Garage
    if cy < y + h - 3:
        buf.text(ix, cy, "└───┘", C_TOWER_LINE, BG_PANEL)
        cy += 1

    # Summary block (each stat shown once!)
    if cy < y + h:
        buf.text(ix, cy, "─" * iw, C_DIVIDER, BG_PANEL)
        cy += 1
    if st.courses and cy + 2 < y + h:
        avg_sc = sum(float(c.get("score", 0.0)) for c in st.courses) / len(st.courses)
        tot_imp = sum(int(c.get("imp", 0)) for c in st.courses)
        buf.text(ix, cy, "Average score per 60-second run", C_GRAY, BG_PANEL, max_w=iw)
        cy += 1
        avg_s = f"{fmt_int(avg_sc)} pts"
        buf.text(ix, cy, avg_s, C_WHITE, BG_PANEL, bold=True)
        n_vis = len(st.visited_this_run)
        fl_txt = (
            f"{n_vis} of 7 floors reached"
            if iw >= len(avg_s) + 23
            else f"{n_vis}/7 floors"
        )
        buf.text(ix + iw - len(fl_txt), cy, fl_txt, C_ACCENT, BG_PANEL)
        cy += 1
        if cy < y + h:
            if tot_imp == 0:
                buf.text(ix, cy, "✓ 0 crashes across all 7 runs", C_GREEN, BG_PANEL, max_w=iw)
            else:
                buf.text(ix, cy, f"✕ {tot_imp} crashes across 7 runs", C_RED, BG_PANEL, bold=True, max_w=iw)
    elif cy < y + h:
        buf.text(ix, cy, "Waiting for first 7-floor run…", C_MUTED, BG_PANEL, max_w=iw)


# ---------------------------------------------------------------------------
# Panel 4: Bottom Live Score Chart ("Score this run" / "Is it improving?")
# ---------------------------------------------------------------------------
def render_chart_panel(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                       x: int, y: int, w: int, h: int) -> None:
    buf.fill_rect(x, y, w, h, BG_PANEL)
    ix = x + 2
    iw = max(30, w - 4)
    is_live = st.mode == "LIVE"

    title = "Is it improving?" if is_live else "Score this run"
    buf.text(ix, y, title, C_ACCENT, BG_PANEL, bold=True)

    # Computed plain-English takeaway right on the top row
    if is_live:
        if len(st.eval_history) >= 2:
            first_v = st.eval_history[0][1]
            last_v = st.eval_history[-1][1]
            verb = "rose" if last_v >= first_v else "changed"
            takeaway = (
                f"Average score {verb} from {fmt_int(first_v)} to {fmt_int(last_v)} "
                f"over {len(st.eval_history)} evaluation runs."
            )
            t_col = C_GREEN if last_v >= first_v else C_AMBER
        elif len(st.eval_history) == 1:
            takeaway = f"First evaluation recorded: {fmt_int(st.eval_history[0][1])} pts average."
            t_col = C_GRAY
        else:
            takeaway = "Waiting for evaluation checkpoints across all 7 floors."
            t_col = C_MUTED
    else:
        if st.trace:
            final_f = st.trace[-1]
            start_fl = int(st.trace[0].get("fl", 0))
            by_fl = {LEVEL_TO_FLOOR.get(int(c.get("idx", i)), i): c for i, c in enumerate(st.courses)}
            # Use exact 60s benchmark score for this starting floor so chart matches tower panel
            final_sc = float(
                by_fl.get(start_fl, {}).get(
                    "score", float(final_f.get("tot", 0.0)) + float(final_f.get("cmb", 0.0))
                )
            )
            dur_s = int(round(float(final_f.get("t", 60.0))))
            total_flrs = len({int(f.get("fl", 0)) for f in st.trace})
            takeaway = f"{fmt_int(final_sc)} points in {dur_s} seconds, reaching {total_flrs} floors."
            t_col = C_WHITE
        else:
            takeaway = "No replay loaded."
            t_col = C_MUTED

    tx = ix + len(title) + 3
    buf.text(tx, y, takeaway, t_col, BG_PANEL, max_w=max(0, ix + iw - tx))

    chart_y = y + 1
    chart_ch = max(2, h - 2)
    y_lbl_w = 8  # " 33,200 "
    chart_x = ix + y_lbl_w
    chart_cw = max(16, iw - y_lbl_w - 1)
    can = BrailleCanvas(chart_cw, chart_ch, BG_PANEL)
    pw, ph = can.pw, can.ph

    # Subtle horizontal grid midline
    mid_py = ph // 2
    for gx in range(0, pw, 6):
        can.dot(gx, mid_py, C_DIVIDER, prio=0.2)

    hi = 1000.0
    if is_live:
        pts = st.eval_history
        if pts:
            hi = max(max(v for _, v in pts), 1000.0)
            xs_vals: list[tuple[int, int]] = []
            n = len(pts)
            for idx_p, (_, val) in enumerate(pts):
                px = int(round((idx_p / max(1, n - 1)) * (pw - 1))) if n > 1 else pw // 2
                py = (ph - 1) - int(round(clamp(val / hi, 0.0, 1.0) * (ph - 1)))
                xs_vals.append((px, py))
            # Soft gradient cell fill beneath curve + crisp Braille line
            for i in range(len(xs_vals)):
                px, py = xs_vals[i]
                if i > 0:
                    x0, y0 = xs_vals[i - 1]
                    steps = max(1, px - x0)
                    for s_i in range(steps + 1):
                        u = s_i / steps
                        sx = int(round(lerp(x0, px, u)))
                        sy = int(round(lerp(y0, py, u)))
                        can.dot(sx, sy, C_GREEN, prio=3.0)
                        cx_c = sx >> 1
                        top_row = sy >> 2
                        for cr in range(top_row, chart_ch):
                            t_g = 1.0 - (cr - top_row) / max(1, chart_ch - top_row)
                            can.blend_cell_bg(cx_c, cr, C_GREEN, 0.04 + 0.09 * t_g)
                else:
                    can.dot(px, py, C_GREEN, prio=3.0)
            lx, ly = xs_vals[-1]
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    can.dot(lx + dx, ly + dy, C_WHITE if (dx == 0 and dy == 0) else C_ACCENT, prio=6.0)
            hi_lbl = fmt_int(hi)
            x_left = f"Update {pts[0][0]}"
            x_right = f"Update {pts[-1][0]}"
        else:
            hi_lbl = "1,000"
            x_left, x_right = "Update 1", ""
    else:
        # Live replay score curve drawn left-to-right up to current play_t in 2x4 Braille
        if st.trace:
            max_t = max(1.0, float(st.trace[-1].get("t", 60.0)))
            start_fl = int(st.trace[0].get("fl", 0))
            by_fl = {LEVEL_TO_FLOOR.get(int(c.get("idx", i)), i): c for i, c in enumerate(st.courses)}
            bench_sc = float(by_fl.get(start_fl, {}).get("score", 0.0))
            hi = max(
                bench_sc,
                max(float(f.get("tot", 0.0)) + float(f.get("cmb", 0.0)) for f in st.trace),
                1000.0,
            )
            cur_px = int(round(clamp(st.play_t / max_t, 0.0, 1.0) * (pw - 1)))
            tip_y = ph - 1
            prev_y: int | None = None
            cell_min_row: dict[int, int] = {}
            for px in range(cur_px + 1):
                col_t = (px / max(1, pw - 1)) * max_t
                i0, _, _ = st._find_bracket(col_t)
                fr = st.trace[i0]
                val = float(fr.get("tot", 0.0)) + float(fr.get("cmb", 0.0))
                py = (ph - 1) - int(round(clamp(val / hi, 0.0, 1.0) * (ph - 1)))
                # Connect step-ups smoothly
                if prev_y is not None and abs(py - prev_y) > 1:
                    ya, yb = min(py, prev_y), max(py, prev_y)
                    for sy in range(ya, yb + 1):
                        can.dot(px, sy, C_GREEN, prio=3.0)
                can.dot(px, py, C_GREEN, prio=3.5)
                cx_c = px >> 1
                top_row = py >> 2
                prev_r = cell_min_row.get(cx_c)
                if prev_r is None or top_row < prev_r:
                    cell_min_row[cx_c] = top_row
                prev_y = py
                tip_y = py

            # Smooth vertical gradient area fill underneath the played curve
            for cx_c, top_row in cell_min_row.items():
                for cr in range(top_row, chart_ch):
                    t_g = 1.0 - (cr - top_row) / max(1, chart_ch - top_row)
                    can.blend_cell_bg(cx_c, cr, C_GREEN, 0.06 + 0.14 * t_g)

            # Floor-change vertical hairline markers + compact floor codes
            for ft, new_fl in st.floor_marks_t:
                if ft <= st.play_t + 0.05:
                    fpx = int(round(clamp(ft / max_t, 0.0, 1.0) * (pw - 1)))
                    for fy in range(0, ph, 2):
                        can.dot(fpx, fy, C_ACCENT_SOFT, prio=2.0)
                    fcx = fpx >> 1
                    code = FLOOR_CODES.get(new_fl, "")
                    if fcx + 1 + len(code) < chart_cw:
                        can.put_text(fcx + 1, 0, code, C_ACCENT, None, bold=True)

            # Glowing bright tip marker at the current playback moment
            tip_cx = cur_px >> 1
            tip_cy = tip_y >> 2
            can.put_text(tip_cx, tip_cy, "●", C_WHITE, None, bold=True)
            if cur_px > 0:
                can.dot(cur_px - 1, tip_y, C_ACCENT, prio=5.0)
            hi_lbl = fmt_int(hi)
            x_left = "0:00"
            x_right = fmt_clock(max_t)
        else:
            hi_lbl = "1,000"
            x_left, x_right = "0:00", "1:00"

    # Y-axis labels (top, optional midpoint, 0)
    buf.text(ix, chart_y, f"{hi_lbl:>6s} ┤", C_MUTED, BG_PANEL)
    mid_row = chart_ch // 2
    for r in range(1, chart_ch - 1):
        if chart_ch >= 4 and r == mid_row:
            buf.text(ix, chart_y + r, f"{fmt_int(hi * 0.5):>6s} ┤", C_MUTED, BG_PANEL)
        else:
            buf.text(ix, chart_y + r, "       │", C_DIVIDER, BG_PANEL)
    buf.text(ix, chart_y + chart_ch - 1, "     0 ┤", C_MUTED, BG_PANEL)

    can.blit(buf, chart_x, chart_y)

    # X-axis labels
    ax_y = y + h - 1
    buf.text(chart_x, ax_y, x_left, C_MUTED, BG_PANEL)
    if not is_live and st.trace:
        max_t = float(st.trace[-1].get("t", 60.0))
        for frac in (0.25, 0.5, 0.75):
            lbl = fmt_clock(max_t * frac)
            mx = chart_x + int(round(frac * (chart_cw - len(lbl))))
            buf.text(mx, ax_y, lbl, C_MUTED, BG_PANEL)
    if x_right:
        buf.text(chart_x + chart_cw - len(x_right), ax_y, x_right, C_MUTED, BG_PANEL)


# ---------------------------------------------------------------------------
# AI Brain & Vision View (B) — Plain-English Explainer of Sensors, Decisions & Learning
# ---------------------------------------------------------------------------
def render_brain_view(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                      x: int, y: int, w: int, h: int) -> None:
    gap = 2
    col_w = (w - gap) // 2
    lx, rx = x, x + col_w + gap
    rw = w - col_w - gap
    buf.fill_rect(lx, y, col_w, h, BG_PANEL)
    buf.fill_rect(rx, y, rw, h, BG_PANEL)

    perc = analyze_ai_perception(st, df)

    # ---- Left Column: What the AI Sees Right Now (Strict Camera-Frustum Radar + 5 Player Sensor Groups) ----
    cx = lx + 2
    iw = max(24, col_w - 4)
    cy = y + 1
    n_obs = st.obs_dim if st.obs_dim > 0 else 256
    buf.text(cx, cy, f"Player-camera view ({n_obs} inputs)" if iw < 58 else f"What the AI sees — strict player camera view ({n_obs} inputs)", C_ACCENT, BG_PANEL, bold=True, max_w=iw)
    cy += 1
    buf.text(cx, cy, f"UP = camera aim ({perc.cam_status_txt}) · behind = blind spot" if iw >= 62 else f"UP = {df.cam_mode} cam · behind = blind spot", C_MUTED, BG_PANEL, max_w=iw)
    cy += 2

    # High-res Camera-Frustum Radar (Braille canvas — ONLY forward FOV cone lit, behind is dark blind spot!)
    rad_ch = 9 if h >= 32 else 7
    rad_cw = min(28, max(20, int(round(rad_ch * 2.5))))
    rad = BrailleCanvas(rad_cw, rad_ch, (12, 16, 23))
    r_cx = (rad.pw - 1) * 0.5
    r_cy = float(rad.ph - 5)  # camera eye near bottom-center looking UP into its FOV cone
    r_max_x = r_cx - 2.0
    r_max_y = r_cy - 1.5
    max_range_m = 28.0

    # Faint distance arcs ONLY inside the active camera horizontal FOV
    half_fov = 0.5 * perc.fov_h_rad
    for ring_m, ring_c in ((8.0, (44, 54, 72)), (16.0, (34, 44, 62)), (24.0, (26, 34, 48))):
        rf = ring_m / max_range_m
        for step_k in range(-20, 21):
            a = half_fov * (step_k / 20.0)
            rad.dot(int(round(r_cx - math.sin(a) * r_max_x * rf)),
                    int(round(r_cy - math.cos(a) * r_max_y * rf)), ring_c, prio=0.4)

    # Crisp left & right FOV boundary lines (showing exact edge of monitor!)
    for edge_a in (-half_fov, +half_fov):
        ex = int(round(r_cx - math.sin(edge_a) * r_max_x))
        ey = int(round(r_cy - math.cos(edge_a) * r_max_y))
        rad.line(int(round(r_cx)), int(round(r_cy)), ex, ey, C_ACCENT_SOFT, prio=1.6)

    # 24 unoccluded camera-frustum sight rays strictly inside [-half_fov .. +half_fov]
    pts_contour: list[tuple[int, int, RGB]] = []
    for rel_a, hit_m in perc.rays_fov:
        rf = clamp(hit_m / max_range_m, 0.06, 1.0)
        ex = int(round(r_cx - math.sin(rel_a) * r_max_x * rf))
        ey = int(round(r_cy - math.cos(rel_a) * r_max_y * rf))
        rc = C_RED if hit_m < 8.5 else (C_AMBER if hit_m < 14.0 else C_GREEN)
        rad.line(int(round(r_cx)), int(round(r_cy)), ex, ey, blend_rgb(BG_PANEL, rc, 0.52), prio=1.2)
        rad.dot(ex, ey, rc, prio=3.5)
        pts_contour.append((ex, ey, rc))
    for i in range(len(pts_contour) - 1):
        x0, y0, c0 = pts_contour[i]
        x1, y1, _ = pts_contour[i + 1]
        rad.line(x0, y0, x1, y1, c0, prio=2.5)

    # Visible ramp marker ONLY if unoccluded inside camera FOV
    if perc.ramp_dist_m < 90.0:
        rf = clamp(perc.ramp_dist_m / max_range_m, 0.20, 0.96)
        rx_p = int(round(r_cx - math.sin(perc.ramp_rel_rad) * r_max_x * rf))
        ry_p = int(round(r_cy - math.cos(perc.ramp_rel_rad) * r_max_y * rf))
        rad.put_text(max(0, min(rad_cw - 1, rx_p >> 1)), max(0, min(rad_ch - 1, ry_p >> 2)), "R", C_GREEN, None, bold=True)

    # Visible closest pillar marker ONLY if unoccluded inside camera FOV
    if perc.pillar_dist_m < max_range_m:
        pf = clamp(perc.pillar_dist_m / max_range_m, 0.14, 0.94)
        px_p = int(round(r_cx - math.sin(perc.pillar_rel_rad) * r_max_x * pf))
        py_p = int(round(r_cy - math.cos(perc.pillar_rel_rad) * r_max_y * pf))
        rad.put_text(max(0, min(rad_cw - 1, px_p >> 1)), max(0, min(rad_ch - 1, py_p >> 2)), "P", C_AMBER, None, bold=True)

    # Camera eye marker at apex of FOV cone + blind-spot label behind it
    rad.put_text(rad_cw // 2, max(0, int(r_cy) >> 2), "◎", C_ACCENT, None, bold=True)
    rad.put_text(max(0, rad_cw // 2 - 4), 0, f"FOV {int(round(math.degrees(perc.fov_h_rad)))}°", C_MUTED, None)
    rad.put_text(max(0, rad_cw // 2 - 5), rad_ch - 1, "BLIND SPOT", (74, 82, 98), None)
    rad.blit(buf, cx, cy)

    # Radar sidebar key & live clearances
    sx = cx + rad_cw + 2
    sw = max(14, iw - rad_cw - 2)
    sy = cy
    buf.text(sx, sy, "In-FOV clearances", C_WHITE, BG_PANEL, bold=True, max_w=sw)
    sy += 1
    path_lbl = f"{perc.path_m:4.1f} m" if perc.path_in_fov else "BLIND"
    for lbl, dist_txt, dist_v in (
        ("Center:", f"{perc.front_m:4.1f} m", perc.front_m),
        ("Slide:", path_lbl, perc.path_m if perc.path_in_fov else 0.0),
        ("Left FOV:", f"{perc.left_m:4.1f} m", perc.left_m),
        ("Right FOV:", f"{perc.right_m:4.1f} m", perc.right_m),
    ):
        if sy >= cy + rad_ch - 1:
            break
        dc = C_RED if dist_v < 3.5 else (C_AMBER if dist_v < 8.0 else C_GREEN)
        if dist_txt == "BLIND":
            dc = C_AMBER
        buf.text(sx, sy, f"{lbl:<10s} {dist_txt}", dc, BG_PANEL, max_w=sw)
        sy += 1
    if sy + 1 < cy + rad_ch:
        sy += 1
        buf.text(sx, sy, "◎ Cam  R Ramp  P Pillar", C_MUTED, BG_PANEL, max_w=sw)
    if sy + 1 < cy + rad_ch:
        buf.text(sx, sy + 1, "Zero 360° / X-ray vision", C_ACCENT, BG_PANEL, max_w=sw)

    cy += rad_ch + 1
    buf.text(cx, cy, "─" * iw, C_DIVIDER, BG_PANEL)
    cy += 1
    buf.text(cx, cy, "Strictly gamer-visible inputs (0 hidden state)", C_ACCENT, BG_PANEL, bold=True, max_w=iw)
    cy += 1

    rear_grip_used = int(round(max(df.u[2], df.u[3]) * 100))
    front_grip_used = int(round(max(df.u[0], df.u[1]) * 100))
    compact_s = iw < 62
    setup_s = f"{st.setup.get('camera','WIDE')} · {st.setup.get('diff','2-WAY LSD')} · {st.setup.get('trans','AUTO')}"
    sensor_groups = [
        ("1. Camera FOV (188)",
         f"48-col depth/pillar/barrier + unoccluded ramp doors ({int(round(math.degrees(perc.fov_h_rad)))}°)"
         if not compact_s else f"48-col {df.cam_mode} frustum + visible doors"),
        ("2. Visible sights",
         f"{perc.ramp_label} · {perc.pillar_txt}"
         if not compact_s else f"{perc.ramp_label} · {perc.pillar_txt}"),
        ("3. In-game HUD (32)",
         f"{int(round(df.kmh))} km/h · {abs(df.beta):.1f}° slip · G{df.gear} · Bonus +{fmt_int(df.cmb)} ({df.mult:.1f}x)"
         if not compact_s else f"{int(round(df.kmh))} km/h · {abs(df.beta):.0f}° · +{fmt_int(df.cmb)} ({df.mult:.1f}x)"),
        ("4. G-Telemetry (20)",
         f"4-corner load & grip (F {front_grip_used}% / R {rear_grip_used}%) · LSD {abs(df.dlk):.0f} Nm"),
        ("5. Pad & Setup (16)",
         f"{setup_s} · R-Stick {df.cam_yaw_deg:+.0f}° / zoom {df.cam_zoom:+.1f}"
         if not compact_s else f"{setup_s} · pan {df.cam_yaw_deg:+.0f}°"),
    ]
    for g_title, g_val in sensor_groups:
        if cy + 1 >= y + h:
            break
        buf.text(cx, cy, g_title, C_WHITE, BG_PANEL, bold=True, max_w=iw)
        cy += 1
        buf.text(cx + 3, cy, g_val, C_GRAY, BG_PANEL, max_w=iw - 3)
        cy += 1

    # ---- Right Column: How It Decides + Live Learning Process ----
    rcx = rx + 2
    riw = max(24, rw - 4)
    ry = y + 1
    n_params = st.actor_params if st.actor_params > 0 else 199047
    buf.text(rcx, ry, "How it decides right now", C_ACCENT, BG_PANEL, bold=True, max_w=riw)
    ry += 1
    pipe_txt = (
        f"{n_obs} sensors ─▶ Brain ({n_params // 1000}k) ─▶ Gamepad"
        if riw < 58
        else f"{n_obs} sensors  ──▶  Neural brain ({fmt_int(n_params)} weights)  ──▶  Gamepad"
    )
    buf.text(rcx, ry, pipe_txt, C_WHITE, BG_PANEL, max_w=riw)
    ry += 2

    # Highlighted live decision card
    card_bg = BG_PANEL_HI
    buf.fill_rect(rcx - 1, ry, riw + 2, 3, card_bg)
    buf.text(rcx, ry, f"Decision:  {perc.action_txt}", C_WHITE, card_bg, bold=True, max_w=riw)
    buf.text(rcx, ry + 1, f"Why:       {perc.reason_txt}", perc.decision_col, card_bg, bold=True, max_w=riw)
    if riw < 60:
        hb_s = " · HB" if df.hb else ""
        pad_s = f"L {df.st:+.2f} · R {df.rsx:+.2f}/{df.rsy:+.1f} · Gas {int(round(df.th*100))}%{hb_s} · G{df.gear}"
    elif df.hb:
        pad_s = f"L-Stick {df.st:+.2f} · R-Stick {df.rsx:+.2f}/{df.rsy:+.1f} · RT {int(round(df.th*100))}% · LT {int(round(df.br*100))}% · HB"
    else:
        pad_s = f"L-Stick {df.st:+.2f} · R-Stick {df.rsx:+.2f}/{df.rsy:+.1f} · RT {int(round(df.th*100))}% · LT {int(round(df.br*100))}% · G{df.gear}"
    buf.text(rcx, ry + 2, f"Gamepad:   {pad_s}", C_GRAY, card_bg, max_w=riw)
    ry += 4

    buf.text(rcx, ry, "─" * riw, C_DIVIDER, BG_PANEL)
    ry += 1

    # Live Training Process (or explanation in replay mode)
    if st.mode == "LIVE":
        buf.text(rcx, ry, "How it is learning live (PPO reinforcement learning)", C_ACCENT, BG_PANEL, bold=True, max_w=riw)
        ry += 2
        n_env = st.envs_count or 98
        ev_pct = int(round(clamp(st.ev, 0.0, 1.0) * 100)) if st.ev is not None else 0
        sig_pct = int(round(st.sig[0] * 100)) if st.sig else 0
        stab = "Trimmed (protecting good habits)" if st.kl_stop else ("Smooth" if st.kl_k3 < 0.016 else "Fast step")
        compact_r = riw < 62
        steps_info = [
            ("1. Practice in parallel",
             f"{n_env} cars · {st.sps/1000.0:.0f}k ticks/s ({st.sps/240.0:.0f}x real-time)"
             if compact_r else f"{n_env} cars driving at once · {st.sps/1000.0:.0f}k sim ticks/sec ({st.sps/240.0:.0f}x real-time)"),
            ("2. Score every move",
             f"{st.mean_kmh_batch:.0f} km/h · {st.mean_beta_batch:.0f}° · {st.fchg_batch} climbs · {st.crashes} hit · {st.zz_flips_batch} flp"
             if compact_r else f"Batch avg {st.mean_kmh_batch:.0f} km/h · {st.mean_beta_batch:.0f}° slide · {st.fchg_batch} climbs · {st.crashes} crashes · {st.zz_flips_batch} flips"),
            ("3. Critic grades lines", f"Predicts future 10 s score {ev_pct}% accurately (EV {st.ev or 0.0:.2f})"),
            ("4. Update the brain", f"Update {st.upd}/{st.total_updates} · Exploration ±{sig_pct}% · Step: {stab}"),
        ]
        for s_t, s_d in steps_info:
            if ry + 1 >= y + h - 8:
                break
            buf.text(rcx, ry, s_t, C_WHITE, BG_PANEL, bold=True, max_w=riw)
            ry += 1
            buf.text(rcx + 3, ry, s_d, C_GRAY, BG_PANEL, max_w=riw - 3)
            ry += 1

        # Adaptive Floor Practice Focus (PLR) — visually shows WHICH floor the AI is studying hardest!
        if ry + 8 <= y + h:
            ry += 1
            plr_hdr = (
                "Practice focus (hardest floors get more reps)"
                if compact_r
                else "Where it is focusing practice right now (hardest floors get more reps)"
            )
            buf.text(rcx, ry, plr_hdr, C_ACCENT, BG_PANEL, bold=True, max_w=riw)
            ry += 1
            max_p = max(st.plr) if st.plr else 0.2
            max_p = max(max_p, 0.05)
            # Map C++ Level order (0=B2,1=Roof,2=B2P,3=Gym,4=F8,5=P2,6=P3) into top-down floor order
            floor_to_level = {v: k for k, v in LEVEL_TO_FLOOR.items()}
            bar_w = max(8, riw - 24)
            for fidx, _code, name in FLOOR_ORDER_TOP_DOWN:
                if ry >= y + h:
                    break
                lv = floor_to_level.get(fidx, 0)
                p = st.plr[lv] if lv < len(st.plr) else (1.0 / 7.0)
                pct_i = int(round(p * 100))
                is_hot = p >= max_p * 0.88 and p > 0.16
                c_txt = C_AMBER if is_hot else C_GRAY
                buf.text(rcx, ry, f"{name:<15s}", C_WHITE if is_hot else C_GRAY, BG_PANEL, bold=is_hot)
                buf.hbar(rcx + 15, ry, bar_w, p / max_p, C_ACCENT_SOFT, C_AMBER if is_hot else C_ACCENT, C_BAR_EMPTY, BG_PANEL)
                buf.text(rcx + 16 + bar_w, ry, f"{pct_i:2d}%", c_txt, BG_PANEL, bold=is_hot)
                ry += 1
    else:
        buf.text(rcx, ry, "How this AI learned to drive", C_ACCENT, BG_PANEL, bold=True, max_w=riw)
        ry += 2
        expl = [
            ("1. Trial & error", "Started knowing nothing, driving 98 virtual RX-7s simultaneously at 400x speed."),
            ("2. Pure score goal", "Rewarded for real drift points & clean multi-floor chains; penalized for crashes, circling & zig-zags."),
            ("3. Same controls", "Uses only a standard 30 Hz Xbox/PS gamepad — no hidden physics cheats or auto-steering."),
            ("4. Watch it learn", "Run with `--train` or `--watch-log` to watch live score curves and practice focus update in real time."),
        ]
        for s_t, s_d in expl:
            if ry + 2 >= y + h:
                break
            buf.text(rcx, ry, s_t, C_WHITE, BG_PANEL, bold=True, max_w=riw)
            ry += 1
            buf.text(rcx + 3, ry, s_d, C_GRAY, BG_PANEL, max_w=riw - 3)
            ry += 2


# ---------------------------------------------------------------------------
# Details View (D) — Everything Moved Off Default View, Nothing Deleted!
# ---------------------------------------------------------------------------
def render_details_view(buf: ScreenBuffer, st: HudState, df: DisplayFrame,
                        x: int, y: int, w: int, h: int) -> None:
    gap = 2
    col_w = (w - gap) // 2
    lx, rx = x, x + col_w + gap
    rw = w - col_w - gap

    buf.fill_rect(lx, y, col_w, h, BG_PANEL)
    buf.fill_rect(rx, y, rw, h, BG_PANEL)

    # Left column: 4-corner tire grip, G-force circle, turbo, smoothness, rates
    cx = lx + 2
    iw = max(24, col_w - 4)
    cy = y + 1
    buf.text(cx, cy, "Vehicle telemetry details", C_ACCENT, BG_PANEL, bold=True)
    cy += 2

    # 4-Corner Tire Grip, Weight Load, Slip Angle & Carcass Deflection
    wide_tire = iw >= 56
    hdr = "4-corner tires (grip% · wt% · slip° · flex mm)" if wide_tire else "Tire grip & weight (grip% / wt%)"
    buf.text(cx, cy, hdr, C_GRAY, BG_PANEL, max_w=iw)
    cy += 1
    tire_names = [("FL", df.u[0], df.wl[0], df.sa[0], df.df[0]),
                  ("FR", df.u[1], df.wl[1], df.sa[1], df.df[1]),
                  ("RL", df.u[2], df.wl[2], df.sa[2], df.df[2]),
                  ("RR", df.u[3], df.wl[3], df.sa[3], df.df[3])]
    bar_w = max(8, iw - (38 if wide_tire else 24))
    for tname, val, w_pct, sa_d, defl_mm in tire_names:
        v = clamp(val, 0.0, 1.0)
        if v >= 0.96:
            tc = C_RED
        elif v >= 0.80:
            tc = C_AMBER
        else:
            tc = C_GREEN
        buf.text(cx, cy, tname, C_WHITE, BG_PANEL, bold=True)
        buf.hbar(cx + 3, cy, bar_w, v, C_GREEN_DIM, tc, (40, 49, 66), BG_PANEL)
        if wide_tire:
            info = f"{int(round(v * 100)):3d}% {int(round(w_pct)):2d}%w {sa_d:+5.1f}° {defl_mm:+5.1f}mm"
        else:
            info = f"{int(round(v * 100)):3d}% {int(round(w_pct)):2d}%w {sa_d:+4.0f}°"
        buf.text(cx + 4 + bar_w, cy, info, tc, BG_PANEL, max_w=iw - 4 - bar_w)
        cy += 1
    cy += 1

    # G-Force Friction Circle (high-res Braille with 0.5G / 1.0G rings) + Turbo & Chassis
    g_mag = math.hypot(df.ax, df.ay)
    buf.text(cx, cy, f"G-force: {g_mag:.2f} G (fwd {df.ax:+.2f} / lat {df.ay:+.2f}) · μ {df.mu:.2f}", C_WHITE, BG_PANEL, max_w=iw)
    cy += 1
    gg_w, gg_h = 15, 4
    gg = BrailleCanvas(gg_w, gg_h, (13, 17, 24))
    gx0, gy0 = (gg.pw - 1) * 0.5, (gg.ph - 1) * 0.5
    grx, gry = (gg.pw - 4) * 0.5, (gg.ph - 2) * 0.5
    for px in range(1, gg.pw - 1, 2):
        gg.dot(px, int(round(gy0)), (44, 56, 76), prio=0.5)
    for py in range(1, gg.ph - 1, 2):
        gg.dot(int(round(gx0)), py, (44, 56, 76), prio=0.5)
    for ring_f, ring_c in ((0.5 / 1.4, (42, 54, 72)), (1.0 / 1.4, (64, 82, 108))):
        for deg in range(0, 360, 10):
            ra = math.radians(deg)
            gg.dot(int(round(gx0 + math.cos(ra) * grx * ring_f)),
                   int(round(gy0 + math.sin(ra) * gry * ring_f)), ring_c, prio=1.0)
    dot_x = int(clamp(round(gx0 + (df.ay / 1.4) * grx), 1, gg.pw - 2))
    dot_y = int(clamp(round(gy0 - (df.ax / 1.4) * gry), 1, gg.ph - 2))
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            gg.dot(dot_x + dx, dot_y + dy, C_WHITE if (dx == 0 and dy == 0) else C_ACCENT, prio=5.0)
    gg.blit(buf, cx, cy)

    # Sequential Twin-Turbo Boost + Drivetrain beside G-force box
    tx = cx + gg_w + 3
    tw = max(12, iw - gg_w - 3)
    psi = df.bst * 10.0
    stage = "twin" if df.rpm >= 4500 else "primary"
    buf.text(tx, cy, f"Turbo: {psi:.1f} psi ({stage})", C_WHITE, BG_PANEL, max_w=tw)
    buf.hbar(tx, cy + 1, min(20, tw), df.bst, C_ACCENT_SOFT, C_ACCENT, C_BAR_EMPTY, BG_PANEL)
    buf.text(tx, cy + 2, f"Wheel: {df.fl_s:+4.1f}° · SAT {df.sat:+4.0f} Nm", C_GRAY, BG_PANEL, max_w=tw)
    buf.text(tx, cy + 3, f"2-Way LSD: {abs(df.dlk):3.0f} Nm · Spin +{df.wsp:3.0f} km/h", C_GRAY, BG_PANEL, max_w=tw)
    cy += gg_h + 1

    # Line Quality & Combo Grace Telemetry
    if cy + 3 < y + h:
        buf.text(cx, cy, "Line quality & anti-zigzag telemetry", C_ACCENT, BG_PANEL, bold=True)
        cy += 1
        zz_c = C_RED if df.zzh > 0.50 else (C_AMBER if df.zzh > 0.25 else C_GREEN)
        ci_c = C_RED if df.sth > 0.50 else (C_AMBER if df.sth > 0.25 else C_GREEN)
        buf.text(cx, cy,
                 f"Zig-zag {int(round(df.zzh * 100)):2d}% (flips {df.flp}) · Circle {int(round(df.sth * 100)):2d}% · Grace {int(round(df.igr * 100)):2d}%",
                 zz_c if df.zzh > 0.25 else (ci_c if df.sth > 0.25 else C_WHITE), BG_PANEL, max_w=iw)
        cy += 1
        buf.text(cx, cy, f"Steering smoothness: {st.steer_rms:.3f} RMS (lower = smoother)", C_GRAY, BG_PANEL, max_w=iw)
        cy += 2

    # Simulation, Model & Control Loop
    if cy + 3 < y + h:
        buf.text(cx, cy, "Simulation, AI model & control loop", C_ACCENT, BG_PANEL, bold=True)
        cy += 1
        p_str = f" · {fmt_int(st.actor_params)} params ({st.obs_dim} sensors)" if st.actor_params > 0 else ""
        buf.text(cx, cy, f"240 Hz physics · 30 Hz gamepad{p_str}", C_GRAY, BG_PANEL, max_w=iw)
        cy += 1
        smoke_pct = int(round(st.smoke_quality * 100))
        mot_s = "Low motion" if st.reduced_motion else f"Smoke {smoke_pct}%"
        if st.video_protocol != "halfblock":
            px_tag = f"{st.video_px_w}×{st.video_px_h}" if st.video_px_w > 0 else "Retina"
            disp_s = f"Map: {st.video_label} ({px_tag}) · {int(round(st.measured_fps))} fps · {mot_s}"
        else:
            disp_s = f"Map: Half-block (30 fps) · {mot_s}"
        buf.text(cx, cy, disp_s, C_MUTED, BG_PANEL, max_w=iw)
        cy += 2

    # Live Training Diagnostics (only real in LIVE mode — never fabricated in REPLAY!)
    if cy + 3 < y + h:
        if st.mode == "LIVE":
            buf.text(cx, cy, "Live PPO training diagnostics", C_ACCENT, BG_PANEL, bold=True)
            cy += 1
            ev_s = f"{int(round(clamp(st.ev, 0.0, 1.0) * 100))}%" if st.ev is not None else "--"
            sig_s = f"{st.sig[0]:.2f}" if st.sig else "--"
            buf.text(cx, cy, f"Upd {st.upd}/{st.total_updates} · {st.sps/1000.0:.0f}k ticks/s · {fmt_hms(st.wall_s)}", C_WHITE, BG_PANEL, max_w=iw)
            cy += 1
            buf.text(cx, cy, f"EV {ev_s} · KL {st.kl_k3:.4f} · σ {sig_s} · {st.mean_kmh_batch:.0f} km/h ({st.mean_beta_batch:.0f}°)", C_GRAY, BG_PANEL, max_w=iw)
            cy += 1
            buf.text(cx, cy, f"Crash {st.crashes} · Ramps {st.ramps_entered} · FlChg {st.fchg_batch} · ZZflips {st.zz_flips_batch}", C_MUTED, BG_PANEL, max_w=iw)
        else:
            buf.text(cx, cy, "Replay info", C_ACCENT, BG_PANEL, bold=True)
            cy += 1
            buf.text(cx, cy, "Pre-trained AI replay (live PPO stats in --train).", C_GRAY, BG_PANEL, max_w=iw)

    # Right column: Per-floor detailed metrics + Raw event log
    rcx = rx + 2
    riw = max(24, rw - 4)
    ry = y + 1
    buf.text(rcx, ry, "Per-floor 60-second breakdown", C_ACCENT, BG_PANEL, bold=True)
    ry += 2
    wide_tbl = riw >= 54
    if wide_tbl:
        buf.text(rcx, ry, f"{'Floor':<15s}{'Score':>7s} {'km/h':>5s} {'Flrs':>5s} {'Circ':>5s} {'ZZ':>4s} {'Flp':>4s} {'Imp':>4s}", C_GRAY, BG_PANEL, max_w=riw)
    else:
        buf.text(rcx, ry, f"{'Floor':<15s}{'Score':>7s} {'km/h':>5s} {'Flrs':>4s} {'ZZ':>4s} {'Imp':>4s}", C_GRAY, BG_PANEL, max_w=riw)
    ry += 1
    by_floor = {LEVEL_TO_FLOOR.get(int(c.get("idx", i)), i): c for i, c in enumerate(st.courses)}
    for fidx, _, name in FLOOR_ORDER_TOP_DOWN:
        c = by_floor.get(fidx)
        if c is None:
            continue
        sc = fmt_int(float(c.get("score", 0.0)))
        kmh = f"{float(c.get('kmh', 0.0)):4.0f}"
        flrs = f"{int(c.get('flrs', 1))}/7"
        circ = f"{float(c.get('circ', 0.0)):4.1f}%"
        zz = f"{float(c.get('zz', 0.0)):3.0f}%"
        flp = int(c.get("flips", 0))
        imp = int(c.get("imp", 0))
        row_c = C_ACCENT if fidx == df.fl else C_WHITE
        if wide_tbl:
            buf.text(rcx, ry, f"{name:<15s}{sc:>7s} {kmh:>5s} {flrs:>5s} {circ:>5s} {zz:>4s} {flp:>4d} {imp:>4d}", row_c, BG_PANEL, max_w=riw)
        else:
            buf.text(rcx, ry, f"{name:<15s}{sc:>7s} {kmh:>5s} {flrs:>4s} {zz:>4s} {imp:>4d}", row_c, BG_PANEL, max_w=riw)
        ry += 1

    ry += 1
    buf.text(rcx, ry, "─" * riw, C_DIVIDER, BG_PANEL)
    ry += 1
    buf.text(rcx, ry, "Event log", C_ACCENT, BG_PANEL, bold=True)
    ry += 1
    avail_rows = max(1, y + h - 1 - ry)
    for ts, col, msg in list(st.event_log)[-avail_rows:]:
        buf.text(rcx, ry, f"[{ts}] ", C_MUTED, BG_PANEL)
        buf.text(rcx + len(ts) + 3, ry, msg, col, BG_PANEL, max_w=max(0, riw - len(ts) - 3))
        ry += 1


# ---------------------------------------------------------------------------
# Help View (?) — Plain-English Guide to Every Term, Color, Symbol & Key
# ---------------------------------------------------------------------------
def render_help_view(buf: ScreenBuffer, st: HudState, x: int, y: int, w: int, h: int) -> None:
    buf.fill_rect(x, y, w, h, BG_PANEL)
    ix = x + 3
    iw = max(40, w - 6)
    cy = y + 1

    buf.text(ix, cy, "Help — plain-English guide to this dashboard", C_ACCENT, BG_PANEL, bold=True)
    buf.text(ix + iw - 24, cy, "Press ? or Esc to return", C_GRAY, BG_PANEL)
    cy += 2

    left_items = [
        ("What is this?", "An AI driving a simulated Mazda RX-7 through a 7-floor Tokyo garage via gamepad controls."),
        ("Drift angle", "How sideways the car slides versus its travel direction. Above 12° scores drift points."),
        ("Drift bonus", "Unbanked points in an active drift. Driving straight >1.2 s banks it; crashing wipes it."),
        ("Multiplier", "Builds up to 5x on one floor, or up to 8x by carrying an unbroken drift onto new floors."),
        ("Floor bonus", "Carrying a live drift up or down a ramp onto a new floor awards a large chain bonus."),
        ("Circling penalty", "Orbiting one spot or pillar halts scoring and drains the bonus until you widen your line."),
        ("Zig-zag penalty", "Rapid straight-line fish-tailing or ramp weaving halts scoring and drains the bonus."),
        ("Score chart", "In Replay mode, charts this 60 s run's real score (replays contain no training history)."),
        ("Live training", "Run `python3 tools/drift_ai_tui.py --train` to chart real improvement across updates."),
    ]
    for term, desc in left_items:
        if cy >= y + h - 9:
            break
        buf.text(ix, cy, f"{term:<17s}", C_WHITE, BG_PANEL, bold=True)
        buf.text(ix + 18, cy, desc, C_GRAY, BG_PANEL, max_w=iw - 18)
        cy += 1

    cy += 1
    buf.text(ix, cy, "Colors and map symbols", C_ACCENT, BG_PANEL, bold=True)
    cy += 1
    if st.video_protocol != "halfblock":
        legend_rows = [
            (C_ACCENT, "Sky blue", "Current floor highlight, minimap camera box, down-ramps, and section titles."),
            (C_RX7_RED, "Red RX-7", "Overhead 3D FD3S car with headlights, brake lights, rubber tracks, and tire smoke."),
            (C_GREEN, "Green", "Good / scoring — active drift, gas bar, up-ramps, clean safety status, and score line."),
            (C_AMBER, "Amber", "Caution — handbrake pulled, engine nearing redline, or high unbanked bonus."),
            (C_RED, "Red", "Problem — brake bar, engine at redline, wall crash, circling, or lost drift bonus."),
            (C_GRAY, "Gray / White", "Solid concrete walls, structural pillars, minimap car dot, and labels/values."),
        ]
    else:
        legend_rows = [
            (C_ACCENT, "Sky blue", "The RX-7 car (white headlights, red taillights), current floor, down-ramps, and titles."),
            (C_GREEN, "Green", "Good / scoring — drifting skid marks, gas bar, up-ramps, clean status, and score line."),
            (C_AMBER, "Amber", "Caution — handbrake pulled, engine nearing redline, or high unbanked bonus."),
            (C_RED, "Red", "Problem — brake bar, engine at redline, wall crash, circling, or lost drift bonus."),
            (C_GRAY, "Gray / White", "Solid walls, structural pillars (with shadow), non-drifting trail, and labels/values."),
        ]
    for col, label, desc in legend_rows:
        if cy >= y + h - 4:
            break
        buf.text(ix, cy, "■ ", col, BG_PANEL, bold=True)
        buf.text(ix + 2, cy, f"{label:<15s}", col, BG_PANEL, bold=True)
        buf.text(ix + 18, cy, desc, C_GRAY, BG_PANEL, max_w=iw - 18)
        cy += 1

    cy += 1
    if cy < y + h - 1:
        buf.text(ix, cy, "Controls", C_ACCENT, BG_PANEL, bold=True)
        cy += 1
        ctl_a = "Space Pause/Resume   R Restart   V AI Vision overlay   B AI Brain & Radar"
        ctl_b = "1-7 Floor   A Follow   D Details   M Reduced motion   ? Help   Q Quit"
        if iw >= len(ctl_a) + len(ctl_b) + 3:
            buf.text(ix, cy, f"{ctl_a}   {ctl_b}", C_WHITE, BG_PANEL, max_w=iw)
        else:
            buf.text(ix, cy, ctl_a, C_WHITE, BG_PANEL, max_w=iw)
            if cy + 1 < y + h:
                buf.text(ix, cy + 1, ctl_b, C_WHITE, BG_PANEL, max_w=iw)


# ---------------------------------------------------------------------------
# Top-Level Layout Composer (120x36 .. 160x42+, graceful resize guard below)
# ---------------------------------------------------------------------------
def compose_screen(st: HudState, cols: int, rows: int) -> ScreenBuffer:
    buf = ScreenBuffer(cols, rows, BG_BASE)

    if cols < MIN_COLS or rows < MIN_ROWS:
        st.last_video_rect = None
        msg1 = "Please enlarge the terminal window"
        msg2 = f"Minimum size: {MIN_COLS}x{MIN_ROWS}   Current size: {cols}x{rows}"
        msg3 = "Press Q to quit"
        cy = rows // 2 - 1
        buf.text(max(0, (cols - len(msg1)) // 2), cy, msg1, C_ACCENT, BG_BASE, bold=True)
        buf.text(max(0, (cols - len(msg2)) // 2), cy + 1, msg2, C_GRAY, BG_BASE)
        buf.text(max(0, (cols - len(msg3)) // 2), cy + 3, msg3, C_MUTED, BG_BASE)
        return buf

    df = st.sample_display_frame()

    # ---- Area 1: Header (3 rows, opaque elevated strip) --------------------
    buf.fill_rect(0, 0, cols, 3, BG_PANEL)
    buf.text(2, 0, "Mazda RX-7 Drift AI", C_ACCENT, BG_PANEL, bold=True)
    if st.mode == "LIVE" and st.upd > 0:
        n_env = st.envs_count or 98
        ev_s = f"{int(round(clamp(st.ev, 0.0, 1.0) * 100))}%" if st.ev is not None else "--"
        sig_s = f"±{int(round(st.sig[0] * 100))}%" if st.sig else "--"
        sub_line = (
            f"Training {n_env} cars live · {st.sps/1000.0:.0f}k ticks/s · "
            f"Score accuracy {ev_s} · Exploration {sig_s} · Batch {st.mean_kmh_batch:.0f} km/h ({st.zz_flips_batch} flips)"
        )
        if st.phase == "final":
            sub_line = f"{n_env} cars · {st.upd} updates · Elapsed {fmt_hms(st.wall_s)}"
            if st.best_step:
                sub_line += f" · Best checkpoint at update {st.best_step}"
        buf.text(2, 1, sub_line, C_GRAY, BG_PANEL, max_w=cols - 4)
    else:
        buf.text(2, 1, "An AI driving a simulated Mazda RX-7 through a 7-floor Tokyo parking garage.", C_GRAY, BG_PANEL, max_w=cols - 4)

    # Top-right: Replay OR Live progress (never both!)
    if st.mode == "LIVE":
        phase_name = "Live training (polish)" if st.phase == "es_polish" else "Live training"
        if st.phase == "final":
            phase_name = "Stopped early" if st.stopped_early else "Training complete"
        pct = clamp(st.upd / max(1, st.total_updates), 0.0, 1.0)
        prog_txt = f"{phase_name}  {st.upd}/{st.total_updates}  "
        end_txt = f"  {int(round(pct * 100)):3d}%"
    else:
        max_t = float(st.trace[-1].get("t", 60.0)) if st.trace else 60.0
        pct = clamp(df.t / max(1.0, max_t), 0.0, 1.0)
        prog_txt = f"Replay  {fmt_clock(df.t)} / {fmt_clock(max_t)}  "
        end_txt = f"  {int(round(pct * 100)):3d}%"
    pb_w = 16 if cols >= 140 else 12
    total_rw = len(prog_txt) + pb_w + len(end_txt)
    rx = max(24, cols - 2 - total_rw)
    buf.text(rx, 0, prog_txt, C_WHITE, BG_PANEL, bold=True)
    buf.hbar(rx + len(prog_txt), 0, pb_w, pct, C_ACCENT_SOFT, C_ACCENT, C_BAR_EMPTY, BG_PANEL)
    buf.text(rx + len(prog_txt) + pb_w, 0, end_txt, C_GRAY, BG_PANEL)

    # Big headline status line (Row 2)
    headline, hl_col = build_headline(st, df)
    buf.fill_rect(0, 2, cols, 1, BG_PANEL_HI)
    buf.put(1, 2, "▶", hl_col, BG_PANEL_HI, bold=True)
    buf.text(3, 2, headline, hl_col, BG_PANEL_HI, bold=True, max_w=cols - 5)

    # ---- Main Body (Default / Details / Help) ------------------------------
    body_y = 4
    body_h = rows - 5  # leaves row 3 as 1-row spacing + bottom row for footer

    if st.view == "help":
        st.last_video_rect = None
        render_help_view(buf, st, 1, body_y, cols - 2, body_h)
    elif st.view == "brain":
        st.last_video_rect = None
        render_brain_view(buf, st, df, 1, body_y, cols - 2, body_h)
    elif st.view == "details":
        st.last_video_rect = None
        render_details_view(buf, st, df, 1, body_y, cols - 2, body_h)
    else:
        chart_h = 7 if rows >= 40 else 6
        mid_h = body_h - chart_h - 1  # 1-row dark spacing between middle row and chart

        gap = 2 if cols >= 144 else 1
        left_w = 32 if cols >= 144 else 28
        right_w = 44 if cols >= 148 else 38
        mid_w = cols - 2 - left_w - right_w - gap * 2

        lx = 1
        mx = lx + left_w + gap
        rx_col = mx + mid_w + gap

        render_gauges_panel(buf, st, df, lx, body_y, left_w, mid_h)
        render_map_panel(buf, st, df, mx, body_y, mid_w, mid_h)
        render_tower_panel(buf, st, df, rx_col, body_y, right_w, mid_h)
        render_chart_panel(buf, st, df, 1, body_y + mid_h + 1, cols - 2, chart_h)

    # ---- Footer (1 row, opaque dark strip) ---------------------------------
    fy = rows - 1
    buf.fill_rect(0, fy, cols, 1, BG_FOOTER)
    keys = [
        ("Space", "Resume" if st.paused else "Pause"),
        ("R", "Restart"),
        ("V", "Vision: on" if st.ai_vision else "Vision"),
        ("B", "Main" if st.view == "brain" else "AI Brain"),
        ("D", "Main" if st.view == "details" else "Details"),
        ("1-7", "Floor"),
        ("A", "Follow"),
        ("M", "Low" if st.reduced_motion else "Motion"),
        ("?", "Help"),
        ("Q", "Quit"),
    ]
    kx = 2
    for k, desc in keys:
        if kx + len(k) + len(desc) + 3 >= cols:
            break
        kx = buf.text(kx, fy, k, C_WHITE, BG_FOOTER, bold=True)
        kx = buf.text(kx, fy, f" {desc}  ", C_GRAY, BG_FOOTER)

    return buf


# ---------------------------------------------------------------------------
# JSONL Tailer & Interactive 30 FPS Event Loop
# ---------------------------------------------------------------------------
class JsonlTailer:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.buf = ""

    def poll(self, st: HudState) -> int:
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


def handle_key(ch: str, st: HudState) -> bool:
    if ch in ("q", "Q", "\x03"):
        return False
    if ch == "\x1b":
        if st.view != "main":
            st.view = "main"
        return True
    if ch == " ":
        st.paused = not st.paused
    elif ch in ("r", "R"):
        st.restart_replay()
    elif ch in ("a", "A"):
        st.focus_floor = None
    elif ch in ("d", "D"):
        st.view = "main" if st.view == "details" else "details"
    elif ch in ("b", "B"):
        st.view = "main" if st.view == "brain" else "brain"
    elif ch in ("v", "V"):
        st.ai_vision = not st.ai_vision
    elif ch in ("m", "M"):
        st.reduced_motion = not st.reduced_motion
        if st.reduced_motion:
            st.smoke.clear()
    elif ch == "?":
        st.view = "main" if st.view == "help" else "help"
    elif ch in "1234567":
        st.focus_floor = int(ch) - 1
    return True


def _sample_proc_stats(pids: list[int]) -> tuple[float, float]:
    """Return total (%CPU, RSS_MB) across given PIDs using macOS/POSIX ps."""
    valid = [str(p) for p in pids if p > 0]
    if not valid:
        return (0.0, 0.0)
    try:
        out = subprocess.check_output(
            ["ps", "-o", "pcpu=,rss=", "-p", ",".join(valid)],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        cpu = 0.0
        rss_kb = 0.0
        for line in out.strip().splitlines():
            parts = line.split()
            if len(parts) >= 2:
                cpu += float(parts[0])
                rss_kb += float(parts[1])
        return (cpu, rss_kb / 1024.0)
    except Exception:
        return (0.0, 0.0)


def run_interactive(
    st: HudState,
    tailer: JsonlTailer | None,
    child: subprocess.Popen[bytes] | None,
    truecolor: bool,
    *,
    forced_renderer: str = "auto",
    drone_bin: Path | None = None,
    start_time: float = -1.0,
    auto_quit_after: float = 0.0,
    profile_out: Path | None = None,
) -> int:
    fd = sys.stdin.fileno()
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()
    old_term = termios.tcgetattr(fd) if is_tty else None
    running = True
    resized = False

    def on_sig(_sig: int, _frame: Any) -> None:
        nonlocal running
        running = False

    def on_winch(_sig: int, _frame: Any) -> None:
        nonlocal resized
        resized = True

    signal.signal(signal.SIGINT, on_sig)
    signal.signal(signal.SIGTERM, on_sig)
    if hasattr(signal, "SIGWINCH"):
        signal.signal(signal.SIGWINCH, on_winch)

    drone: DroneVideoEngine | None = None
    prev_buf: ScreenBuffer | None = None
    prev_cols = 0
    prev_rows = 0
    cell_px_w, cell_px_h = 17, 41
    last_restart_epoch = st.restart_epoch

    # Profiling accumulators (for live 60 s verification)
    run_wall_start = 0.0
    frame_times_ms: list[float] = []
    dt_samples_ms: list[float] = []
    gpu_times_ms: list[float] = []
    cpu_samples: list[float] = []
    rss_samples_mb: list[float] = []
    last_stat_poll = 0.0

    try:
        if is_tty:
            tty.setcbreak(fd)
            proto, label = detect_terminal_graphics(fd, forced_renderer)
            sz0 = shutil.get_terminal_size((160, 42))
            cell_px_w, cell_px_h = query_terminal_pixel_geometry(fd, sz0.columns, sz0.lines)
            if proto != "halfblock":
                dbin = drone_bin or default_binary("drift_drone_render")
                eng = DroneVideoEngine(dbin, proto)
                if eng.start():
                    drone = eng
                    st.video_protocol = proto
                    st.video_label = label
                    st._push_log("0:00", C_ACCENT, f"Real-pixel drone renderer active ({label}, {cell_px_w}×{cell_px_h} px/cell).")
                else:
                    st.video_protocol = "halfblock"
                    st.video_label = "Half-block"
                    st._push_log("0:00", C_AMBER, f"drift_drone_render unavailable at {dbin}; using half-block fallback.")
            else:
                st.video_protocol = "halfblock"
                st.video_label = "Half-block"

            # Optional initial seek (e.g. for capturing a specific section smoothly with pre-warmed skids!)
            if start_time >= 0.0 and st.trace:
                st.seek_to_time(start_time, warm_seconds=3.0)
                if drone is not None:
                    # Fast-warm Metal skids & smoke over the preceding 2.5 s so tracks/smoke are already live!
                    warm_t0 = max(0.0, start_time - 2.5)
                    st_warm_dt = 1.0 / 60.0
                    wt = warm_t0
                    st.play_t = wt
                    df_w = st.sample_display_frame()
                    w_cx, w_cy = df_w.x, df_w.y
                    w_spin = 0.0
                    while wt < start_time:
                        st.play_t = wt
                        df_w = st.sample_display_frame()
                        spd_ms = df_w.kmh / 3.6
                        w_spin += spd_ms * st_warm_dt / 0.315
                        spd_v = math.hypot(df_w.vx, df_w.vy)
                        gx = df_w.x + ((df_w.vx / spd_v) * min(4.2, spd_v * 0.24) if spd_v > 1.2 else math.cos(df_w.yaw) * 1.4)
                        gy = df_w.y + ((df_w.vy / spd_v) * min(4.2, spd_v * 0.24) if spd_v > 1.2 else math.sin(df_w.yaw) * 1.4)
                        w_cx += (gx - w_cx) * (1.0 - math.exp(-5.4 * st_warm_dt))
                        w_cy += (gy - w_cy) * (1.0 - math.exp(-5.4 * st_warm_dt))
                        drone.warm_step(
                            floor_idx=df_w.fl, x=df_w.x, y=df_w.y, yaw=df_w.yaw,
                            steer_stick=df_w.st, wheel_spin=w_spin, brake=df_w.br,
                            drifting=df_w.dr, handbrake=df_w.hb, speed_ms=spd_ms,
                            beta_deg=df_w.beta, ax_g=df_w.ax, ay_g=df_w.ay, util=df_w.u,
                            cam_x=w_cx, cam_y=w_cy, time_s=wt, dt=st_warm_dt,
                            reduced_motion=st.reduced_motion,
                        )
                        wt += st_warm_dt
                    drone.active_image_placed = False
                    st.play_t = start_time
                    st.cam_x, st.cam_y = w_cx, w_cy
                    st.wheel_spin = w_spin
                    last_restart_epoch = st.restart_epoch

            sys.stdout.write("\033[?1049h\033[?25l\033[2J\033[H")
            sys.stdout.flush()

        target_dt = (1.0 / 60.0) if drone is not None else (1.0 / 30.0)
        ema_render_ms = 6.0
        ema_fps = 60.0 if drone is not None else 30.0
        run_wall_start = time.monotonic()
        last_wall = run_wall_start
        next_tick = run_wall_start
        last_stat_poll = run_wall_start
        frame_idx_loop = 0
        force_text_redraw = True
        cached_video_rect: tuple[int, int, int, int] | None = None

        while running:
            t_frame_start = time.monotonic()
            if auto_quit_after > 0.0 and (t_frame_start - run_wall_start) >= auto_quit_after:
                break
            raw_dt = clamp(t_frame_start - last_wall, 0.0, 0.05)
            last_wall = t_frame_start
            if frame_idx_loop > 0:
                dt_samples_ms.append(raw_dt * 1000.0)
                if raw_dt > 1e-4:
                    inst_fps = min(120.0, 1.0 / raw_dt)
                    ema_fps = ema_fps * 0.90 + inst_fps * 0.10
                    st.measured_fps = ema_fps
            # Use exact uniform target_dt when pacing holds steady (eliminates sub-ms OS sleep jitter in motion!)
            dt = target_dt if (frame_idx_loop > 0 and abs(raw_dt - target_dt) < 0.005) else raw_dt

            if tailer is not None:
                tailer.poll(st)
            if child is not None and child.poll() is not None and not st.finished:
                st.finished = True
                if child.returncode == 0:
                    st._set_event("Training complete — press Q to quit", C_GREEN, 60.0)
                else:
                    st._set_event(f"Trainer exited with code {child.returncode}", C_RED, 60.0)
                force_text_redraw = True

            prev_fl_before = st.last_floor
            st.step_animation(dt)
            if st.last_floor != prev_fl_before:
                force_text_redraw = True

            if drone is not None and st.restart_epoch != last_restart_epoch:
                drone.reset_effects()
                last_restart_epoch = st.restart_epoch
                force_text_redraw = True

            sz = shutil.get_terminal_size((160, 42))
            did_resize = resized or sz.columns != prev_cols or sz.lines != prev_rows
            if did_resize:
                resized = False
                prev_cols, prev_rows = sz.columns, sz.lines
                prev_buf = None
                force_text_redraw = True
                if is_tty:
                    cell_px_w, cell_px_h = query_terminal_pixel_geometry(fd, sz.columns, sz.lines)
                if drone is not None:
                    clr = drone.clear_terminal_image()
                    if clr:
                        sys.stdout.write(clr)

            # Update text panels at 15 Hz (matching telemetry rate, instant on input/resize/floor change),
            # while streaming the Kitty real-pixel drone video at a rock-solid locked 60.00 Hz!
            do_text = (
                (not is_tty)
                or drone is None
                or force_text_redraw
                or (frame_idx_loop % 4 == 0)
                or (prev_buf is None)
            )
            frame_idx_loop += 1

            if do_text:
                force_text_redraw = False
                if drone is not None and cached_video_rect is not None:
                    _, _, vcw0, vch0 = cached_video_rect
                    st.video_px_w = max(128, (int(round(vcw0 * cell_px_w * drone.render_scale)) // 2) * 2)
                    st.video_px_h = max(96, (int(round(vch0 * cell_px_h * drone.render_scale)) // 2) * 2)
                buf = compose_screen(st, sz.columns, sz.lines)
                video_rect = st.last_video_rect
                cached_video_rect = video_rect
                if drone is not None and video_rect is not None:
                    _, _, vcw, vch = video_rect
                    st.video_px_w = max(128, (int(round(vcw * cell_px_w * drone.render_scale)) // 2) * 2)
                    st.video_px_h = max(96, (int(round(vch * cell_px_h * drone.render_scale)) // 2) * 2)
                else:
                    st.video_px_w = 0
                    st.video_px_h = 0
            else:
                buf = prev_buf
                video_rect = cached_video_rect

            if is_tty:
                out_chunks: list[str] = []
                if drone is not None and video_rect is None and drone.active_image_placed:
                    out_chunks.append(drone.clear_terminal_image())

                # In Kitty shm 60 Hz mode, omit ?2026h/l sync pause on tiny gauge diffs so Ghostty's
                # CVDisplayLink never drops a vsync tick; keep ?2026h/l in half-block mode!
                use_sync = (drone is None) or (video_rect is None)
                diff_payload = (
                    buf.to_diff_ansi(prev_buf, truecolor=truecolor, sync=use_sync)
                    if (do_text and buf is not None)
                    else ""
                )

                img_seq = ""
                if drone is not None and video_rect is not None:
                    vx, vy, vcw, vch = video_rect
                    df = st.sample_display_frame()
                    view_fl = df.fl if st.focus_floor is None else st.focus_floor
                    inspecting_other = st.focus_floor is not None and st.focus_floor != df.fl
                    px_w = max(128, vcw * cell_px_w)
                    px_h = max(96, vch * cell_px_h)
                    render_key = (
                        round(st.play_t, 4),
                        view_fl,
                        inspecting_other,
                        vcw,
                        vch,
                        px_w,
                        px_h,
                        st.reduced_motion,
                        st.ai_vision,
                        round(drone.render_scale, 2),
                    )
                    need_img = (not st.paused) or (not drone.active_image_placed) or (render_key != drone.last_render_key)
                    if need_img:
                        span_m = 166.0 if inspecting_other else 27.0
                        cx = 0.0 if inspecting_other else st.cam_x
                        cy = 0.0 if inspecting_other else st.cam_y
                        cvx = 0.0 if (inspecting_other or st.paused) else st.cam_vx
                        cvy = 0.0 if (inspecting_other or st.paused) else st.cam_vy
                        seq = drone.render_escape(
                            floor_idx=view_fl,
                            x=df.x,
                            y=df.y,
                            yaw=df.yaw,
                            steer_stick=df.st,
                            wheel_spin=st.wheel_spin,
                            brake=df.br,
                            drifting=df.dr,
                            handbrake=df.hb,
                            speed_ms=df.kmh / 3.6,
                            beta_deg=df.beta,
                            ax_g=df.ax,
                            ay_g=df.ay,
                            util=df.u,
                            cam_x=cx,
                            cam_y=cy,
                            cam_vx=cvx,
                            cam_vy=cvy,
                            time_s=st.play_t,
                            dt=0.0 if st.paused else dt,
                            span_m=span_m,
                            cell_x=vx,
                            cell_y=vy,
                            cell_w=vcw,
                            cell_h=vch,
                            px_w=px_w,
                            px_h=px_h,
                            smoke_q=st.smoke_quality,
                            reduced_motion=st.reduced_motion,
                            show_car=(not inspecting_other),
                            ai_vision=st.ai_vision,
                            visited_mask=df.vm,
                            ai_cam=(df.cam_ex, df.cam_ey, df.cam_lx, df.cam_ly, df.cam_fov) if df.has_cam else None,
                        )
                        if seq:
                            img_seq = seq
                            drone.last_render_key = render_key
                            gpu_times_ms.append(drone.last_gpu_ms)

                # Emit text diff (synchronized) and then the atomic Kitty pixel swap OUTSIDE ?2026h/l!
                # (Ghostty 1.4 stalls CVDisplayLink if a Kitty shm upload sits inside ?2026h sync mode.)
                merged = diff_payload + img_seq
                full_out = ("".join(out_chunks) + merged) if out_chunks else merged

                # Measure pure work time (render + diff) BEFORE pacing wait
                render_ms = (time.monotonic() - t_frame_start) * 1000.0
                frame_times_ms.append(render_ms)
                ema_render_ms = ema_render_ms * 0.86 + render_ms * 0.14

                # Pace cleanly to next_tick while draining keyboard input, then flush at t = 0.00 ms!
                if frame_idx_loop > 1:
                    next_tick += target_dt
                    now = time.monotonic()
                    if next_tick < now - target_dt * 1.5:
                        next_tick = now
                    while running:
                        rem = next_tick - time.monotonic()
                        if rem <= 0.0003:
                            break
                        if rem > 0.0022:
                            rlist, _, _ = select.select([sys.stdin], [], [], min(rem - 0.0018, 0.006))
                            if rlist:
                                raw_keys = os.read(fd, 32).decode("utf-8", errors="ignore")
                                if "\033_" in raw_keys or "\033[" in raw_keys:
                                    continue
                                for ch in raw_keys:
                                    if not handle_key(ch, st):
                                        running = False
                                        break
                                    force_text_redraw = True
                        else:
                            time.sleep(0.00025)
                else:
                    next_tick = time.monotonic()

                if running and full_out:
                    sys.stdout.write(full_out)
                    sys.stdout.flush()
                if do_text and buf is not None:
                    prev_buf = buf
            else:
                assert buf is not None
                sys.stdout.write(buf.to_full_ansi(truecolor=truecolor) + "\n")
                sys.stdout.flush()
                break

            # Adaptive quality scaling: lower smoke detail FIRST, then render resolution, before FPS!
            if drone is not None:
                if ema_render_ms > 14.8:
                    if st.smoke_quality > 0.30:
                        st.smoke_quality = max(0.25, st.smoke_quality - 0.15)
                    elif drone.render_scale > 0.62:
                        drone.render_scale = max(0.60, round(drone.render_scale - 0.08, 2))
                elif ema_render_ms < 10.2:
                    if drone.render_scale < 1.0:
                        drone.render_scale = min(1.0, round(drone.render_scale + 0.04, 2))
                    elif st.smoke_quality < 1.0:
                        st.smoke_quality = min(1.0, st.smoke_quality + 0.05)
            else:
                if ema_render_ms > 27.0:
                    st.smoke_quality = max(0.0, st.smoke_quality - 0.15)
                elif ema_render_ms < 16.0 and st.smoke_quality < 1.0:
                    st.smoke_quality = min(1.0, st.smoke_quality + 0.05)

            # Periodic low-overhead CPU/RSS sample (every 2.0 s when profiling)
            if profile_out is not None and (time.monotonic() - last_stat_poll) >= 2.0:
                last_stat_poll = time.monotonic()
                pids = [os.getpid()]
                if drone is not None and drone.proc is not None:
                    pids.append(drone.proc.pid)
                cpu_p, rss_mb = _sample_proc_stats(pids)
                cpu_samples.append(cpu_p)
                rss_samples_mb.append(rss_mb)

            # Drain any instant keys that arrived during render
            while running and select.select([sys.stdin], [], [], 0.0)[0]:
                raw_keys = os.read(fd, 32).decode("utf-8", errors="ignore")
                if "\033_" in raw_keys or "\033[" in raw_keys:
                    continue
                for ch in raw_keys:
                    if not handle_key(ch, st):
                        running = False
                        break
                    force_text_redraw = True
    finally:
        if drone is not None:
            clr = drone.clear_terminal_image()
            if is_tty and clr:
                sys.stdout.write(clr)
            drone.close()
        if is_tty:
            sys.stdout.write(KITTY_DELETE_ALL + RESET + "\033[?25h\033[?1049l")
            sys.stdout.flush()
            if old_term is not None:
                termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
        if child is not None and child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                child.kill()

        if profile_out is not None and frame_times_ms:
            wall_total = max(1e-3, time.monotonic() - run_wall_start)
            ft_sorted = sorted(frame_times_ms)
            dt_sorted = sorted(dt_samples_ms) if dt_samples_ms else [16.67]
            gt_sorted = sorted(gpu_times_ms) if gpu_times_ms else [0.0]
            prof = {
                "protocol": st.video_protocol,
                "protocol_label": st.video_label,
                "terminal": os.environ.get("TERM_PROGRAM", os.environ.get("TERM", "")),
                "cols": prev_cols,
                "rows": prev_rows,
                "cell_px": [cell_px_w, cell_px_h],
                "video_px": [st.video_px_w, st.video_px_h],
                "wall_seconds": round(wall_total, 2),
                "total_frames": len(frame_times_ms),
                "avg_fps": round(len(frame_times_ms) / wall_total, 2),
                "dt_ms_p50": round(dt_sorted[len(dt_sorted) // 2], 2),
                "dt_ms_p95": round(dt_sorted[int(len(dt_sorted) * 0.95)], 2),
                "dt_ms_p99": round(dt_sorted[int(len(dt_sorted) * 0.99)], 2),
                "dt_ms_max": round(dt_sorted[-1], 2),
                "frames_over_20ms": sum(1 for v in dt_samples_ms if v > 20.0),
                "frame_ms_avg": round(sum(frame_times_ms) / len(frame_times_ms), 2),
                "frame_ms_p50": round(ft_sorted[len(ft_sorted) // 2], 2),
                "frame_ms_p95": round(ft_sorted[int(len(ft_sorted) * 0.95)], 2),
                "gpu_ms_avg": round(sum(gt_sorted) / len(gt_sorted), 2),
                "gpu_ms_p95": round(gt_sorted[int(len(gt_sorted) * 0.95)], 2),
                "final_smoke_quality": round(st.smoke_quality, 2),
                "final_render_scale": round(drone.render_scale, 2) if drone is not None else 1.0,
                "cpu_pct_avg": round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else 0.0,
                "cpu_pct_peak": round(max(cpu_samples), 1) if cpu_samples else 0.0,
                "rss_mb_avg": round(sum(rss_samples_mb) / len(rss_samples_mb), 1) if rss_samples_mb else 0.0,
                "rss_mb_peak": round(max(rss_samples_mb), 1) if rss_samples_mb else 0.0,
            }
            profile_out.write_text(json.dumps(prof, indent=2) + "\n", encoding="utf-8")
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
        description="Mazda RX-7 Drift AI — Racing HUD Terminal Dashboard (zero dependencies)."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--train", action="store_true", help="Launch drift_ai_train live with HUD")
    mode.add_argument("--watch-log", type=Path, help="Attach to an existing or running JSONL training log")
    mode.add_argument("--demo", action="store_true", help="Run 30 fps replay of the trained AI")
    mode.add_argument("--snapshot", type=Path, help="Render a single non-interactive frame from JSON/JSONL")
    parser.add_argument("--course", type=int, default=0, help="Starting course index (0..6) for --demo")
    parser.add_argument("--seconds", type=float, default=60.0, help="Duration for --demo")
    parser.add_argument("--width", type=int, default=160, help="Columns for --snapshot")
    parser.add_argument("--height", type=int, default=42, help="Rows for --snapshot")
    parser.add_argument("--plain", action="store_true", help="Strip ANSI colors in --snapshot output")
    parser.add_argument("--frame-index", type=int, default=-1, help="Replay frame index for --snapshot")
    parser.add_argument("--time", type=float, default=-1.0, help="Replay time in seconds for --snapshot")
    parser.add_argument("--view", choices=("main", "brain", "details", "help"), default="main", help="View for --snapshot / startup")
    parser.add_argument("--vision", action="store_true", help="Enable AI Vision sensor overlay on startup")
    parser.add_argument("--paused", action="store_true", help="Render paused state in --snapshot")
    parser.add_argument("--reduced-motion", action="store_true", help="Start with reduced motion enabled")
    parser.add_argument("--256color", dest="force_256", action="store_true", help="Force 256-color palette")
    parser.add_argument(
        "--renderer",
        choices=("auto", "kitty-shm", "kitty-direct", "iterm2", "sixel", "halfblock"),
        default="auto",
        help="Map image protocol (auto prefers Kitty shm > Kitty direct > iTerm2 > Sixel > half-block)",
    )
    parser.add_argument("--start-time", type=float, default=-1.0, help="Initial replay time in seconds")
    parser.add_argument("--auto-quit-after", type=float, default=0.0, help="Auto-exit after N wall seconds (for profiling)")
    parser.add_argument("--profile-out", type=Path, default=None, help="Write JSON performance stats on exit")
    parser.add_argument("--trace-file", type=Path, default=None, help="Load existing trace JSON instead of running bench")
    parser.add_argument("--train-bin", type=Path, default=None, help="Path to drift_ai_train binary")
    parser.add_argument("--bench-bin", type=Path, default=None, help="Path to drift_ai_bench binary")
    parser.add_argument("--drone-bin", type=Path, default=None, help="Path to drift_drone_render binary")
    args, extra_train_args = parser.parse_known_args()

    truecolor = False if args.force_256 else detect_truecolor()

    if args.snapshot is not None:
        raw_text = args.snapshot.read_text(encoding="utf-8", errors="ignore").strip()
        if raw_text.startswith("{") and "\n" not in raw_text and '"trace"' in raw_text:
            st = HudState("REPLAY")
            st.ingest_demo_payload(json.loads(raw_text))
        else:
            st = HudState("LIVE")
            JsonlTailer(args.snapshot).poll(st)
        st.reduced_motion = args.reduced_motion
        if args.vision:
            st.ai_vision = True
        st.view = args.view
        if st.trace:
            if args.time >= 0.0:
                st.seek_to_time(args.time)
            elif args.frame_index >= 0:
                idx = args.frame_index % len(st.trace)
                st.seek_to_time(float(st.trace[idx].get("t", 0.0)))
            else:
                # Default snapshot lands on a vivid mid-drift frame
                st.seek_to_time(19.93)
        st.paused = args.paused
        buf = compose_screen(st, args.width, args.height)
        # In --snapshot, default to truecolor unless --256color or --plain is requested
        print(buf.to_full_ansi(truecolor=(not args.force_256), plain=args.plain))
        return 0

    if args.demo:
        if args.trace_file is not None and args.trace_file.is_file():
            payload = json.loads(args.trace_file.read_text(encoding="utf-8"))
        else:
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
            payload = json.loads(proc.stdout)
        st = HudState("REPLAY")
        st.reduced_motion = args.reduced_motion
        if args.vision:
            st.ai_vision = True
        st.view = args.view
        st.ingest_demo_payload(payload)
        if args.paused:
            st.paused = True
        return run_interactive(
            st, None, None, truecolor=truecolor,
            forced_renderer=args.renderer,
            drone_bin=args.drone_bin,
            start_time=args.start_time,
            auto_quit_after=args.auto_quit_after,
            profile_out=args.profile_out,
        )

    if args.watch_log is not None:
        st = HudState("LIVE")
        st.reduced_motion = args.reduced_motion
        st.view = args.view
        return run_interactive(
            st, JsonlTailer(args.watch_log), None, truecolor=truecolor,
            forced_renderer=args.renderer,
            drone_bin=args.drone_bin,
            auto_quit_after=args.auto_quit_after,
            profile_out=args.profile_out,
        )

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

    st = HudState("LIVE")
    st.reduced_motion = args.reduced_motion
    st.view = args.view
    child = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        return run_interactive(
            st, JsonlTailer(log_path), child, truecolor=truecolor,
            forced_renderer=args.renderer,
            drone_bin=args.drone_bin,
            auto_quit_after=args.auto_quit_after,
            profile_out=args.profile_out,
        )
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
