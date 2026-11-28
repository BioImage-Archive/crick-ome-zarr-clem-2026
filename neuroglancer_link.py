"""Save a portable Neuroglancer state and a browser launcher."""

import html
import json
from urllib.parse import quote


def write_view(folder, state):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "neuroglancer.json").write_text(json.dumps(state, indent=2) + "\n")
    link = "https://neuroglancer-demo.appspot.com/#!" + quote(json.dumps(state, separators=(",", ":")))
    url = html.escape(link, quote=True)
    title = html.escape(state["title"])
    (folder / "neuroglancer.html").write_text(
        f'<!doctype html><meta charset="utf-8"><title>{title}</title>'
        f'<meta http-equiv="refresh" content="0;url={url}">'
        f'<a href="{url}">Open {title} in Neuroglancer</a>\n'
    )
    return link
