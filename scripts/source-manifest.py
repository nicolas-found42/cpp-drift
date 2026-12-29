#!/usr/bin/env python3
"""Print or check a SHA-256 manifest of the delivered first-party repository files."""

import argparse
import difflib
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "SOURCE_MANIFEST.sha256"
FILES = (".gitignore", "CMakeLists.txt", "CMakePresets.json", "README.md", "index.html", "setup-hub.command")
DIRECTORIES = (".github", ".githooks", "cmake", "docs", "game", "hub", "physics", "scripts", "tests", "tools")
IGNORED_COMPONENTS = {".DS_Store", "__pycache__", "build", ".afk"}


def sources():
    paths = [ROOT / name for name in FILES]
    for directory in DIRECTORIES:
        paths.extend(
            path for path in (ROOT / directory).rglob("*")
            if path.is_file() and not (set(path.relative_to(ROOT).parts) & IGNORED_COMPONENTS)
        )
    return sorted(paths, key=lambda path: path.relative_to(ROOT).as_posix())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Compare with SOURCE_MANIFEST.sha256")
    args = parser.parse_args()
    expected = "".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(ROOT).as_posix()}\n"
        for path in sources()
    )
    if not args.check:
        print(expected, end="")
        return
    actual = MANIFEST.read_text()
    if actual != expected:
        print("".join(difflib.unified_diff(actual.splitlines(True), expected.splitlines(True),
                                          fromfile=MANIFEST.name, tofile="current source")), end="")
        raise SystemExit("Source manifest is stale. Regenerate it with scripts/source-manifest.py.")
    print(f"Verified {len(expected.splitlines())} source manifest entries.")


if __name__ == "__main__":
    main()
