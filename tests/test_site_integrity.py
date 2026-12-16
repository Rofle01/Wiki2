import json
import math
from pathlib import Path

from scripts.validate_site import (
    PROJECT_ROOT,
    parse_events_manifest,
    parse_js_weights_object,
    parse_roadmap_manifest,
    validate_site,
)


def test_site_validation_has_zero_errors():
    errors = validate_site(PROJECT_ROOT)
    assert errors == [], "Site bütünlük hataları:\n" + "\n".join(f"- {e}" for e in errors)


def test_events_manifest_registers_core_events():
    events = parse_events_manifest(PROJECT_ROOT / "web" / "shared" / "events.js")
    slugs = [ev["slug"] for ev in events]
    assert slugs[:3] == ["balik", "okey", "krali-yakala"]
    for ev in events:
        assert (PROJECT_ROOT / "web" / "events" / ev["slug"] / "index.html").is_file()
        assert (PROJECT_ROOT / "web" / "shared" / ev["icon"]).is_file()
        assert (PROJECT_ROOT / "web" / "shared" / ev["cardImg"]).is_file()


def test_headers_utf8_no_bom_and_no_coep():
    headers_path = PROJECT_ROOT / "web" / "_headers"
    raw = headers_path.read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf")
    text = raw.decode("utf-8")
    assert "/events/:slug/*.onnx" in text or "/events/*/*.onnx" in text
    lower = text.lower()
    assert "cross-origin-embedder-policy" not in lower
    assert "cross-origin-opener-policy" not in lower
    assert "coep" not in lower
    assert "coop" not in lower


def test_krali_yakala_weights_exact_sync():
    py_json = json.loads(
        (PROJECT_ROOT / "engines" / "krali_yakala" / "best_weights.json").read_text(encoding="utf-8")
    )
    py_weights = {str(k): float(v) for k, v in py_json["weights"].items()}
    js_weights = parse_js_weights_object(PROJECT_ROOT / "web" / "events" / "krali-yakala" / "index.html")
    assert set(py_weights.keys()) == set(js_weights.keys())
    for key, py_val in py_weights.items():
        assert math.isclose(py_val, js_weights[key], rel_tol=0.0, abs_tol=1e-12), (
            f"Mismatch for {key}: {py_val} != {js_weights[key]}"
        )


def test_no_legacy_nexus_folder_at_root():
    assert not (PROJECT_ROOT / "nexus").exists()
    archive_dir = PROJECT_ROOT / "_archive"
    if archive_dir.is_dir():
        assert (archive_dir / "pre_unify_refactor" / "nexus").is_dir()
        assert (archive_dir / "pre_unify_refactor" / "web").is_dir()


def test_roadmap_manifest_integrity():
    events_js = PROJECT_ROOT / "web" / "shared" / "events.js"
    roadmap = parse_roadmap_manifest(events_js)
    assert roadmap == []

    hub_html = (PROJECT_ROOT / "web" / "index.html").read_text(encoding="utf-8")
    assert 'id="next-solver-stage"' in hub_html
    assert 'id="next-solver-word"' in hub_html
    assert "Sonraki çözüm yükleniyor..." in hub_html

    hub_js = (PROJECT_ROOT / "web" / "shared" / "hub.js").read_text(encoding="utf-8")
    assert "next-solver-word" in hub_js

    items_dir = PROJECT_ROOT / "web" / "shared" / "assets" / "wiki" / "items"
    assert len(list(items_dir.glob("*.png"))) >= 15
