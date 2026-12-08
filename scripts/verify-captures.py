#!/usr/bin/env python3
"""Validate the actual files and results from rx7drift --smoke-test."""

import re
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def main():
    directory = Path(sys.argv[1])
    log = (directory / "window-smoke.log").read_text()
    captures = re.findall(
        r"^(\d\d-[a-z-]+\.ppm) logical=(\d+)x(\d+) drawable=(\d+)x(\d+) level=(.+)"
        r" resize_tick=(\d+) capture_tick=(\d+)$",
        log, re.M,
    )
    expected = [
        ("01-wide.ppm", 1280, 720, "B2 GARAGE", 48),
        ("02-narrow.ppm", 420, 760, "B2 GARAGE", 480),
        ("03-resized.ppm", 960, 540, "B2 GARAGE", 960),
        ("04-roof-reset.ppm", 960, 540, "ROOF DECK", 2448),
        ("05-roof-driving.ppm", 1280, 800, "ROOF DECK", 3600),
    ]
    settle_ticks = 60  # A quarter-second at 240 Hz.
    finish_tick = 4560
    require(len(captures) == len(expected), "Wrong number of window capture records")
    for record, (shot, width, height, course, scheduled_tick) in zip(captures, expected):
        name, lw, lh, dw, dh, level, resize_tick, capture_tick = record
        require((name, int(lw), int(lh), level) == (shot, width, height, course),
                f"Wrong window dimensions or course for {name}")
        require(scheduled_tick <= int(resize_tick) <= int(capture_tick) - settle_ticks
                and int(capture_tick) <= finish_tick, f"Wrong capture timing for {name}")
        w, h = int(dw), int(dh)
        require(w >= width and h >= height, f"Wrong drawable size for {name}")
        ppm = (directory / name).read_bytes()
        header = f"P6\n{w} {h}\n255\n".encode()
        require(ppm.startswith(header) and len(ppm) == len(header) + 3 * w * h,
                f"Invalid PPM dimensions or payload for {name}")
        require(len(set(ppm[len(header)::123])) >= 16, f"Blank or flat frame for {name}")
        print(f"{name}: {lw}x{lh} window, {w}x{h} drawable, {course}, tick {capture_tick}")
    courses = re.findall(r"^Course key verified: (.+) tick=(\d+)$", log, re.M)
    expected_courses = [
        ("ROOF DECK", "2448"), ("B2 PRACTICE", "3888"), ("GYMKHANA", "3936"), ("FIGURE EIGHT", "3984"),
        ("P2 NIGHT SHIFT", "4032"), ("P3 SLALOM", "4080"), ("B2 GARAGE", "4128"),
    ]
    require(courses == expected_courses, f"Wrong course changes or physics ticks: {courses}")
    require(re.findall(r"^Camera key verified: (.+)$", log, re.M) == ["LOW"],
            "The live camera key did not select the low camera")
    require(re.findall(r"^Physics ticks: (\d+)$", log, re.M) == [str(finish_tick)],
            f"The smoke run did not end at physics tick {finish_tick}")
    print("Course and camera keys verified at their scheduled physics ticks.")
    impact = re.search(r"^Impact steps: (\d+)$", log, re.M)
    require(impact and int(impact[1]) > 0 and "GPU errors: 0\n" in log
            and "Window smoke completed." in log, "No valid collision or successful GPU completion")
    print(f"Window smoke verified through tick {finish_tick} with {impact[1]} impact steps and zero GPU errors.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: verify-captures.py <window-smoke-directory>")
    main()
