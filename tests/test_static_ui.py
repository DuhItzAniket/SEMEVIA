"""Static checks on the web UI: every element id the script uses exists, and the page loads nothing from other hosts."""
import json
import re
from pathlib import Path

STATIC = Path(__file__).resolve().parents[1] / "app" / "static"


def test_every_id_used_by_app_js_exists_in_index():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    js = (STATIC / "app.js").read_text(encoding="utf-8")
    ids = set(re.findall(r'id="([^"]+)"', html))
    used = set(re.findall(r"\$\('([a-z0-9-]+)'\)", js))
    assert used, "no element lookups found"
    assert not (used - ids), f"app.js uses ids missing from index.html: {sorted(used - ids)}"
    for target in re.findall(r'data-for="([^"]+)"', html):
        assert target in ids


def test_no_external_assets():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    for tag in re.findall(r"<(?:script|link)[^>]+>", html):
        src = re.search(r'(?:src|href)="([^"]+)"', tag)
        assert src and src.group(1).startswith("/static/"), f"asset not self-hosted: {tag}"
    css = (STATIC / "style.css").read_text(encoding="utf-8")
    assert "@import" not in css and "url(http" not in css


def test_cache_busting_versions_match_and_manifest_is_valid():
    html = (STATIC / "index.html").read_text(encoding="utf-8")
    v_css = re.search(r"style\.css\?v=(\d+)", html).group(1)
    v_js = re.search(r"app\.js\?v=(\d+)", html).group(1)
    assert v_css == v_js
    man = json.loads((STATIC / "manifest.json").read_text(encoding="utf-8"))
    assert man["start_url"] == "/" and man["icons"]
