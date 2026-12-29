#!/usr/bin/env python3
"""Render the RX-7 Drift docs and package an HTTP- and file-compatible site."""
import argparse
from collections import Counter
from html import escape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
from urllib.parse import quote, unquote, urlsplit, urlunsplit
from zipfile import ZIP_DEFLATED, ZipFile

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://nicolas-found42.github.io/cpp-drift/"
REPO = "https://github.com/nicolas-found42/cpp-drift/blob/"
ARCHIVE = "rx7-drift-offline.zip"
MEDIA = {".gif", ".jpg", ".jpeg", ".png", ".svg", ".webp"}


def relative_link(target, page):
    return quote(Path(os.path.relpath(target, page.parent)).as_posix())


def local_target(href, source):
    parts = urlsplit(href)
    if parts.scheme or parts.netloc:
        return parts, None
    target = (source.parent / unquote(parts.path)).resolve() if parts.path else source
    if not target.is_relative_to(ROOT) or not target.is_file():
        raise ValueError(f"{source.relative_to(ROOT)} links to missing source {href}")
    return parts, target


def rewrite_link(href, source, pages, files, revision):
    if source == ROOT / "index.html" and href.startswith(SITE):
        return href.removeprefix(SITE) or "index.html"
    parts, target = local_target(href, source)
    if target is None or not parts.path:
        return href
    if target in pages:
        path = relative_link(pages[target], pages[source])
    elif target.relative_to(ROOT) in files or target.suffix.lower() in MEDIA:
        files.add(target.relative_to(ROOT))
        path = relative_link(target.relative_to(ROOT), pages[source])
    else:
        path = REPO + revision + "/" + quote(target.relative_to(ROOT).as_posix())
    rebuilt = urlsplit(path)
    return urlunsplit((rebuilt.scheme, rebuilt.netloc, rebuilt.path, parts.query, parts.fragment))


def headings_and_links(tokens, source, pages, files, revision):
    seen = Counter()
    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            title = tokens[index + 1].content
            name = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            count = seen[name]
            seen[name] += 1
            token.attrSet("id", f"{name}-{count}" if count else name)
        for child in token.children or ():
            name = {"link_open": "href", "image": "src"}.get(child.type)
            if name:
                child.attrSet(name, rewrite_link(child.attrGet(name), source, pages, files, revision))


def render_document(parser, source, pages, files, revision):
    markdown = source.read_text(encoding="utf8")
    tokens = parser.parse(markdown)
    title = next((tokens[i + 1].content for i, token in enumerate(tokens)
                  if token.type == "heading_open"), source.stem)
    headings_and_links(tokens, source, pages, files, revision)
    content = parser.renderer.render(tokens, parser.options, {})
    page = pages[source]
    home = relative_link(Path("index.html"), page)
    style = relative_link(Path("hub/hub.css"), page)
    play = relative_link(Path("play.html"), page)
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="dark">
  <title>{escape(title)} — RX-7 Drift</title>
  <link rel="stylesheet" href="{style}">
</head>
<body>
  <a class="skip" href="#content">Skip to content</a>
  <header class="site-header">
    <div class="shell header-inner">
      <a class="brand" href="{home}"><span class="garage-mark" aria-hidden="true"></span> RX-7 Drift</a>
      <nav aria-label="Documentation">
        <a href="{home}#quick-start">Quick start</a>
        <a href="{home}#learn">Learn</a>
        <a href="{home}#guides">Guides</a>
        <a href="{home}#reference">Controls</a>
        <a href="{play}">Play RX-7 Drift</a>
      </nav>
    </div>
  </header>
  <main class="shell docs-page" id="content">
{content}
  </main>
</body>
</html>
"""


class PageLinks(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.path = path
        self.ids = set()
        self.links = []
        self.feed(path.read_text(encoding="utf8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if identifier := values.get("id"):
            if identifier in self.ids:
                raise ValueError(f"{self.path.name} has duplicate anchor {identifier}")
            self.ids.add(identifier)
        self.links.extend(values[name] for name in ("href", "src") if values.get(name))
        if tag == "input" and values.get("name") == "floor":
            self.links.append(values["value"])


def validate_site(directory, include_archive):
    pages = {path: PageLinks(path) for path in directory.rglob("*.html")}
    for path, page in pages.items():
        for href in page.links:
            parts = urlsplit(href)
            if parts.scheme or parts.netloc:
                continue
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            if not include_archive and target == directory / ARCHIVE:
                raise ValueError("The offline site's download would point to a missing archive")
            if not target.is_relative_to(directory) or not target.is_file():
                raise ValueError(f"{path.relative_to(directory)} has a broken link {href}")
            if target in pages and parts.fragment and unquote(parts.fragment) not in pages[target].ids:
                raise ValueError(f"{path.relative_to(directory)} has a broken anchor {href}")
    return len(pages)


def build(game, out, revision):
    if out.exists():
        raise ValueError(f"{out} already exists. Use a fresh site output directory.")
    if not game.is_file():
        raise ValueError(f"{game} is missing. Build the browser target first.")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Expected a full Git revision")
    documents = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    index = ROOT / "index.html"
    pages = {source: source.relative_to(ROOT).with_suffix(".html") for source in documents}
    pages[index] = Path("index.html")
    files = {Path("hub") / name for name in (
        "hub.css", "rx7-b2.webp", "start.webp", "rotor.svg", "wordmark.svg",
    )}
    files.update(path.relative_to(ROOT) for path in (ROOT / "hub/floors").glob("*.webp"))
    files.update(path.relative_to(ROOT) for path in (ROOT / "game/assets/fonts").glob("noto-sans-condensed-*"))
    parser = MarkdownIt("commonmark", {"html": False}).enable("table")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".docs-", dir=out.parent) as tmp:
        stage = Path(tmp) / "site"
        stage.mkdir()
        for source in documents:
            page = stage / pages[source]
            page.parent.mkdir(exist_ok=True)
            page.write_text(render_document(parser, source, pages, files, revision), encoding="utf8")

        homepage = re.sub(r'href="([^"]+)"', lambda match: f'href="{escape(rewrite_link(match[1], index, pages, files, revision), quote=True)}"',
                          index.read_text(encoding="utf8"))
        offline_home = re.sub(r' <a [^>]*data-offline-download[^>]*>.*?</a>', "", homepage)
        (stage / "index.html").write_text(offline_home, encoding="utf8")
        for file in files:
            (stage / file).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / file, stage / file)
        shutil.copyfile(game, stage / "play.html")
        (stage / ".nojekyll").touch()
        (stage / "revision.json").write_text(json.dumps({"revision": revision}) + "\n", encoding="utf8")
        count = validate_site(stage, include_archive=False)
        with ZipFile(stage / ARCHIVE, "w", compression=ZIP_DEFLATED) as archive:
            for file in sorted(stage.rglob("*")):
                if file.is_file() and file.name != ARCHIVE:
                    archive.write(file, file.relative_to(stage))
        (stage / "index.html").write_text(homepage, encoding="utf8")
        validate_site(stage, include_archive=True)
        if out.exists():
            raise ValueError(f"{out} already exists. Use a fresh site output directory.")
        stage.rename(out)
    print(f"Built {count} HTML pages, the browser game and an offline archive in {out}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--game", required=True, type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--revision", default=None)
    args = cli.parse_args()
    revision = args.revision or subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    try:
        build(args.game.resolve(), args.out.resolve(), revision)
    except (OSError, ValueError) as error:
        raise SystemExit(f"build-site: {error}") from error
