#!/usr/bin/env python3
"""Check README links, launch examples, and the offline game's catalog."""

import json
import re
import subprocess
from collections import Counter
from pathlib import Path, PurePosixPath
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
ASSIGNMENT = "globalThis.driftGames = "
REQUIRED = {"id", "name", "detail", "launch"}
OPTIONAL = {"icon", "tile"}
MEDIA_SIGNATURES = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".gif": (b"GIF87a", b"GIF89a"),
}


def require(condition, message):
    if not condition:
        raise SystemExit(message)


def headings(path):
    seen = Counter()
    result = set()
    for match in re.finditer(r"^#{1,6}\s+(.+)$", path.read_text(), re.M):
        slug = re.sub(r"[^\w -]", "", match[1].lower()).replace(" ", "-")
        count = seen[slug]
        result.add(f"{slug}-{count}" if count else slug)
        seen[slug] += 1
    return result


def check_links(document):
    for label, href in re.findall(r"(!?\[[^\]\n]*\])\(([^)\s]+)\)", document.read_text()):
        parts = urlsplit(href)
        if parts.scheme or parts.netloc:
            continue
        target = (document.parent / unquote(parts.path)).resolve() if parts.path else document
        require(target.is_relative_to(ROOT) and target.exists(), f"{document.name}: broken link {href}")
        if parts.fragment and target.suffix == ".md":
            require(unquote(parts.fragment) in headings(target), f"{document.name}: missing anchor {href}")
        if label.startswith("!") and target.suffix in MEDIA_SIGNATURES:
            require(target.stat().st_size <= 2_000_000, f"Oversized README media {href}")
            require(target.read_bytes().startswith(MEDIA_SIGNATURES[target.suffix]), f"Invalid media {href}")


def check_entry(game):
    fields = set(game)
    require(REQUIRED <= fields <= REQUIRED | OPTIONAL, f"Unexpected catalog fields: {game}")
    require(all(isinstance(game[key], str) and game[key] for key in REQUIRED), f"Empty catalog field: {game}")
    require(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", game["id"]), f"Invalid game id: {game['id']}")
    launch = PurePosixPath(game["launch"])
    require(not launch.is_absolute() and ".." not in launch.parts, f"Invalid launch path: {launch}")
    if "icon" in game:
        icon = game["icon"]
        require(isinstance(icon, str) and Path(icon).name == icon, f"Invalid icon: {icon}")
        require((ROOT / "hub/icons" / icon).is_file(), f"Missing icon: {icon}")
    if "tile" in game:
        require(game.get("icon") == "garage-covers.webp", "The tile field requires the bundled cover sheet")
        tile = game["tile"]
        require(type(tile) is int and 0 <= tile <= 5, f"Invalid cover number: {tile}")


def main():
    source = (ROOT / "hub/games.js").read_text().strip()
    require(source.startswith(ASSIGNMENT) and source.endswith(";"), "Unexpected catalog wrapper")
    catalog = json.loads(source[len(ASSIGNMENT):-1])
    require(isinstance(catalog, list) and catalog, "The catalog has no games")
    require(len(catalog) == 1 and catalog[0]["id"] == "rx7drift", "Expected the single RX-7 Drift entry")
    (game,) = catalog
    check_entry(game)
    require((ROOT / "CMakeLists.txt").is_file(), "The CMake project must be at the root")
    require(not (ROOT / "games").exists(), "Standalone projects still exist")
    readme = README.read_text()
    launch = f"open {game['launch']}"
    require(launch in readme, "README launch command differs from the catalog")
    require((ROOT / "index.html").is_file() and (ROOT / "setup-hub.command").is_file(),
            "Missing offline launcher entry point")

    documents = [README, *sorted(ROOT.glob("docs/*.md"))]
    for document in documents:
        check_links(document)
        for body in re.findall(r"```bash\n(.*?)\n```", document.read_text(), re.S):
            subprocess.run(["bash", "-n"], input=body, text=True, check=True)
    print(f"Root launch catalog and links in {len(documents)} documents verified.")


if __name__ == "__main__":
    main()
