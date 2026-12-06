#!/usr/bin/env python3
"""Check README links, launch examples, and the offline game's catalog."""

import json
import re
import subprocess
from collections import Counter
from html.parser import HTMLParser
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


class HomePage(HTMLParser):
    def __init__(self, document):
        super().__init__()
        self.ids = set()
        self.links = []
        self.examples = []
        self.example = None
        self.in_pre = False
        self.feed(document.read_text(encoding="utf8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if identifier := values.get("id"):
            require(identifier not in self.ids, f"index.html: duplicate anchor {identifier}")
            self.ids.add(identifier)
        for name in ("href", "src"):
            if url := values.get(name):
                self.links.append(url)
        if tag == "pre":
            self.in_pre = True
        if tag == "code" and self.in_pre:
            self.example = []

    def handle_data(self, data):
        if self.example is not None:
            self.example.append(data)

    def handle_endtag(self, tag):
        if tag == "code" and self.example is not None:
            self.examples.append("".join(self.example))
            self.example = None
        if tag == "pre":
            self.in_pre = False


def check_link(document, href, home):
    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return None
    target = (document.parent / unquote(parts.path)).resolve() if parts.path else document
    require(target.is_relative_to(ROOT) and target.exists(), f"{document.name}: broken link {href}")
    if parts.fragment:
        anchor = unquote(parts.fragment)
        if target.suffix == ".md":
            require(anchor in headings(target), f"{document.name}: missing anchor {href}")
        if target == ROOT / "index.html":
            require(anchor in home.ids, f"{document.name}: missing anchor {href}")
    return target


def check_links(document, home):
    for label, href in re.findall(r"(!?\[[^\]\n]*\])\(([^)\s]+)\)", document.read_text()):
        target = check_link(document, href, home)
        if target and label.startswith("!") and target.suffix in MEDIA_SIGNATURES:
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
    index = ROOT / "index.html"
    require(index.is_file() and (ROOT / "setup-hub.command").is_file(), "Missing offline launcher entry point")
    home = HomePage(index)
    launch_links = [url for url in home.links if urlsplit(url).scheme == "cpp-drift-garage"]
    require(launch_links == [f"cpp-drift-garage://play/{game['id']}"], "Home page launch link differs from the catalog")
    require({"quick-start", "learn", "guides", "reference", "games", "status"} <= home.ids,
            "Home page is missing a docs section or a legacy launcher anchor")
    for href in home.links:
        check_link(index, href, home)
    for example in home.examples:
        subprocess.run(["bash", "-n"], input=example, text=True, check=True)

    documents = [README, *sorted(ROOT.glob("docs/*.md"))]
    for document in documents:
        check_links(document, home)
        for body in re.findall(r"```bash\n(.*?)\n```", document.read_text(), re.S):
            subprocess.run(["bash", "-n"], input=body, text=True, check=True)
    print(f"Offline launch, {len(home.examples)} quick starts, and links in {len(documents)} Markdown documents verified.")


if __name__ == "__main__":
    main()
