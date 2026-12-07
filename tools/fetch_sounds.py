"""Download the Street Fighter II sound effects from 101soundboards.

The board page embeds a schema.org ``ItemList`` of ``AudioObject`` entries, each
carrying the sound's name and a signed ``contentUrl``.  This tool reads that
list, downloads every clip into ``assets/sounds/`` as ``NN-<slug>.mp3`` and
writes ``assets/sounds/manifest.json`` in the same shape as the sprite manifest.

Usage::

    python tools/fetch_sounds.py
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BOARD = "https://www.101soundboards.com/boards/10441-street-fighter-ii-sounds"
OUT = ROOT / "assets" / "sounds"
UA = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"


def _get(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": UA})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def _slug(name: str) -> str:
    name = re.sub(r"\s*-\s*Street Fighter II Sounds$", "", name)
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _items() -> list[dict]:
    html = _get(BOARD).decode("utf-8", "replace")
    block = re.search(
        r'<script type="application/ld\+json">(.*?)</script>', html, re.DOTALL
    )
    if block is None:
        raise SystemExit("no JSON-LD block on the board page")
    data = json.loads(block.group(1))

    def walk(node):
        if isinstance(node, dict):
            if node.get("@type") == "ItemList":
                return node["itemListElement"]
            for value in node.values():
                found = walk(value)
                if found:
                    return found
        elif isinstance(node, list):
            for value in node:
                found = walk(value)
                if found:
                    return found
        return None

    entries = walk(data)
    if not entries:
        raise SystemExit("no ItemList in the board page")
    return [entry["item"] for entry in entries]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    assets = []
    for index, item in enumerate(_items(), start=1):
        name = re.sub(r"\s*-\s*Street Fighter II Sounds$", "", item["name"])
        filename = f"{index:02d}-{_slug(item['name'])}.mp3"
        path = OUT / filename
        if not path.exists():
            path.write_bytes(_get(item["contentUrl"]))
        payload = path.read_bytes()
        assets.append(
            {
                "index": index,
                "name": name,
                "file": filename,
                "bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
                "sourcePage": item["url"],
            }
        )
        print(f"{index:02d}/{len(assets)} {filename} ({len(payload)} bytes)")

    manifest = {
        "game": "Street Fighter II",
        "source": BOARD,
        "count": len(assets),
        "assets": assets,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {OUT / 'manifest.json'} ({len(assets)} sounds)")


if __name__ == "__main__":
    main()
