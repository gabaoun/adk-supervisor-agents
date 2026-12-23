"""The demo page shows the agents' source; fail when that copy goes stale."""

import html
import re
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src" / "cabamodel"
PAGE = (SRC / "infrastructure" / "static" / "index.html").read_text(encoding="utf-8")
ROW = re.compile(
    r'<div class="ln[^"]*" id="(?P<pane>\w+)-(?P<number>\d+)" style="[^"]*">'
    r"<span>\d+</span><code>(?P<code>.*?)</code></div>"
)
FILES = {
    "supervisor": "supervisor_agent.py",
    "temporal": "temporal_agent.py",
    "c4b4": "c4b4_bot.py",
}


def _shown(pane: str) -> dict[int, str]:
    return {
        int(row["number"]): html.unescape(re.sub(r"<[^>]+>", "", row["code"])).rstrip()
        for row in ROW.finditer(PAGE)
        if row["pane"] == pane
    }


@pytest.mark.parametrize(("pane", "filename"), FILES.items())
def test_page_shows_the_current_source(pane, filename):
    source = (SRC / "application" / filename).read_text(encoding="utf-8").rstrip().split("\n")
    shown = _shown(pane)

    assert shown, f"no source rows for {filename}"
    first = min(shown)
    assert shown == {n: source[n - 1].rstrip() for n in range(first, len(source) + 1)}


def test_highlighted_line_numbers_match_the_note():
    highlighted = [n for n, code in _shown("supervisor").items() if "Use this tool when" in code]

    note = PAGE[PAGE.index('<p class="why">') : PAGE.index("</p>", PAGE.index('<p class="why">'))]
    assert [int(n) for n in re.findall(r"<i>(\d+)</i>", note)] == highlighted
