#!/usr/bin/env python3
"""
Static site & architecture integrity validator for YABBY // Metin2 Solvers.

Checks:
  1. Single Source of Truth manifest (web/shared/events.js -> window.NEXUS_EVENTS)
  2. Equal-depth event structure (web/events/<slug>/index.html), shared refs,
     data-event attribute, ONNX files + WASM thread/proxy settings, wiki assets
  3. Clean web/ deploy root: no .py files, no localhost/127.0.0.1/legacy paths
  4. Cloudflare Pages web/_headers: UTF-8 without BOM, /events/*/*.onnx rule, no COEP/COOP
  5. Kralı Yakala 1:1 weight sync between engines/krali_yakala/best_weights.json and JS WEIGHTS
  6. scripts/serve_local.py serves web/ root
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_WEB_PATTERNS = [
    ("localhost", re.compile(r"\blocalhost\b", re.IGNORECASE)),
    ("127.0.0.1", re.compile(r"127\.0\.0\.1")),
    ("../nexus/", re.compile(r"\.\./nexus/")),
    ("../../nexus/", re.compile(r"\.\./\.\./nexus/")),
    ("../web/", re.compile(r"\.\./web/")),
]

TEXT_EXTENSIONS = {".html", ".js", ".css", ".svg", ".json", ".txt"}


def _extract_balanced_block(text: str, open_idx: int, open_ch: str, close_ch: str) -> str:
    """Extract a balanced [...] or {...} JS literal block respecting quotes and comments."""
    depth = 0
    i = open_idx
    n = len(text)
    in_str: str | None = None
    escaped = False

    while i < n:
        ch = text[i]
        if in_str is not None:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == in_str:
                in_str = None
            i += 1
            continue

        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl == -1 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        if ch in ("'", '"'):
            in_str = ch
            i += 1
            continue
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return text[open_idx : i + 1]
        i += 1

    raise ValueError(f"Unclosed {open_ch}...{close_ch} block starting at index {open_idx}")


def _js_literal_to_json(literal: str) -> Any:
    """Convert a simple JS array/object literal (single quotes, unquoted keys, comments) to Python."""
    out: list[str] = []
    i = 0
    n = len(literal)

    while i < n:
        ch = literal[i]

        # Skip line comments
        if ch == "/" and i + 1 < n and literal[i + 1] == "/":
            nl = literal.find("\n", i + 2)
            i = n if nl == -1 else nl
            continue

        # Skip block comments
        if ch == "/" and i + 1 < n and literal[i + 1] == "*":
            end = literal.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue

        # String literal ('...' or "...")
        if ch in ("'", '"'):
            quote = ch
            i += 1
            buf: list[str] = []
            while i < n:
                c = literal[i]
                if c == "\\" and i + 1 < n:
                    nxt = literal[i + 1]
                    if nxt == "'":
                        buf.append("'")
                    elif nxt == '"':
                        buf.append('\\"')
                    elif nxt in ("\\", "/", "b", "f", "n", "r", "t", "u"):
                        buf.append("\\" + nxt)
                    else:
                        buf.append(nxt)
                    i += 2
                    continue
                if c == quote:
                    i += 1
                    break
                if c == '"':
                    buf.append('\\"')
                else:
                    buf.append(c)
                i += 1
            out.append('"' + "".join(buf) + '"')
            continue

        # Unquoted identifier: could be object key or boolean/null literal
        if ch.isalpha() or ch in ("_", "$"):
            j = i + 1
            while j < n and (literal[j].isalnum() or literal[j] in ("_", "$")):
                j += 1
            ident = literal[i:j]
            k = j
            while k < n and literal[k].isspace():
                k += 1
            if k < n and literal[k] == ":":
                out.append(f'"{ident}"')
            elif ident in ("true", "false", "null"):
                out.append(ident)
            else:
                raise ValueError(f"Unexpected bare identifier in JS literal: {ident!r}")
            i = j
            continue

        out.append(ch)
        i += 1

    json_text = "".join(out)
    # Remove trailing commas before } or ]
    json_text = re.sub(r",\s*([}\]])", r"\1", json_text)
    return json.loads(json_text)


def parse_events_manifest(events_js_path: Path) -> list[dict[str, Any]]:
    content = events_js_path.read_text(encoding="utf-8")
    match = re.search(r"window\.NEXUS_EVENTS\s*=\s*\[", content)
    if not match:
        raise ValueError("window.NEXUS_EVENTS = [...] bulunamadı.")
    bracket_idx = content.index("[", match.start())
    raw_array = _extract_balanced_block(content, bracket_idx, "[", "]")
    data = _js_literal_to_json(raw_array)
    if not isinstance(data, list) or not data:
        raise ValueError("window.NEXUS_EVENTS boş veya dizi değil.")
    return data


def parse_roadmap_manifest(events_js_path: Path) -> list[dict[str, Any]]:
    content = events_js_path.read_text(encoding="utf-8")
    match = re.search(r"window\.NEXUS_ROADMAP\s*=\s*\[", content)
    if not match:
        raise ValueError("window.NEXUS_ROADMAP = [...] bulunamadı.")
    bracket_idx = content.index("[", match.start())
    raw_array = _extract_balanced_block(content, bracket_idx, "[", "]")
    data = _js_literal_to_json(raw_array)
    if not isinstance(data, list):
        raise ValueError("window.NEXUS_ROADMAP bir dizi değil.")
    return data


def parse_js_weights_object(html_path: Path) -> dict[str, float]:
    content = html_path.read_text(encoding="utf-8")
    match = re.search(r"const\s+WEIGHTS\s*=\s*\{", content)
    if not match:
        raise ValueError("const WEIGHTS = {...} bloğu bulunamadı.")
    brace_idx = content.index("{", match.start())
    raw_obj = _extract_balanced_block(content, brace_idx, "{", "}")
    data = _js_literal_to_json(raw_obj)
    if not isinstance(data, dict):
        raise ValueError("WEIGHTS objesi dict değil.")
    return {str(k): float(v) for k, v in data.items()}


def validate_site(project_root: Path | None = None) -> list[str]:
    root = Path(project_root) if project_root else PROJECT_ROOT
    web_dir = root / "web"
    shared_dir = web_dir / "shared"
    events_dir = web_dir / "events"
    errors: list[str] = []

    if not web_dir.is_dir():
        return [f"Yayın kökü bulunamadı: {web_dir}"]

    # 1. Check web/shared/events.js
    events_js = shared_dir / "events.js"
    events: list[dict[str, Any]] = []
    roadmap: list[dict[str, Any]] = []
    if not events_js.is_file():
        errors.append("Eksik dosya: web/shared/events.js")
    else:
        try:
            events = parse_events_manifest(events_js)
        except Exception as exc:
            errors.append(f"web/shared/events.js parse hatası: {exc}")
        try:
            roadmap = parse_roadmap_manifest(events_js)
        except Exception as exc:
            errors.append(f"web/shared/events.js NEXUS_ROADMAP parse hatası: {exc}")

    # Core shared files
    for req_shared in ("hub.css", "hub.js", "solver-theme.css", "solver-theme.js", "favicon.svg"):
        if not (shared_dir / req_shared).is_file():
            errors.append(f"Eksik ortak dosya: web/shared/{req_shared}")

    # Root index.html check
    hub_index = web_dir / "index.html"
    if not hub_index.is_file():
        errors.append("Eksik ana sayfa: web/index.html")
    else:
        hub_html = hub_index.read_text(encoding="utf-8")
        for ref in ("shared/favicon.svg", "shared/hub.css", "shared/events.js", "shared/hub.js"):
            if ref not in hub_html:
                errors.append(f"web/index.html içinde eksik referans: {ref}")
        for attr_match in re.finditer(r'(?:src|href)=["\']([^"\']+)["\']', hub_html):
            target = attr_match.group(1)
            if target.startswith(("http://", "https://", "#", "data:", "mailto:")):
                continue
            clean_target = target.split("?", 1)[0].split("#", 1)[0]
            if not clean_target:
                continue
            resolved = web_dir / clean_target
            if clean_target.endswith("/"):
                if not (resolved / "index.html").is_file():
                    errors.append(f"web/index.html kırık rota: {target}")
            elif not resolved.exists():
                errors.append(f"web/index.html kırık asset/link: {target}")

    # 2. Validate every registered event
    seen_slugs: set[str] = set()
    required_event_fields = (
        "slug",
        "path",
        "modelTag",
        "name",
        "shortLabel",
        "pillLabel",
        "relicSub",
        "cardDesc",
        "icon",
        "cardImg",
        "engineType",
    )

    for idx, ev in enumerate(events):
        if not isinstance(ev, dict):
            errors.append(f"events.js[{idx}] geçerli bir obje değil.")
            continue

        for field in required_event_fields:
            if field not in ev or not ev[field]:
                errors.append(f"events.js[{idx}] ({ev.get('slug', '?')}): eksik alan '{field}'")

        slug = str(ev.get("slug", "")).strip()
        if not slug:
            continue
        if slug in seen_slugs:
            errors.append(f"Yinelenen event slug: {slug}")
        seen_slugs.add(slug)

        expected_path = f"events/{slug}/"
        if ev.get("path") != expected_path:
            errors.append(f"[{slug}] path='{ev.get('path')}' beklenen='{expected_path}'")

        ev_dir = events_dir / slug
        ev_html_path = ev_dir / "index.html"
        if not ev_html_path.is_file():
            errors.append(f"[{slug}] Eksik çözücü sayfası: web/events/{slug}/index.html")
        else:
            html_text = ev_html_path.read_text(encoding="utf-8")

            if not re.search(rf'<body\b[^>]*\bdata-event=["\']{re.escape(slug)}["\']', html_text):
                errors.append(f"[{slug}] <body data-event=\"{slug}\"> niteliği eksik.")

            if 'id="ambientCanvas"' not in html_text and "id='ambientCanvas'" not in html_text:
                errors.append(f"[{slug}] <canvas id=\"ambientCanvas\"> eksik.")

            if re.search(r"function\s+initAmbient(?:Canvas)?\s*\(", html_text):
                errors.append(f"[{slug}] Eski inline #ambientCanvas animasyon döngüsü hâlâ duruyor.")

            for shared_ref in (
                "../../shared/favicon.svg",
                "../../shared/solver-theme.css",
                "../../shared/events.js",
                "../../shared/solver-theme.js",
            ):
                if shared_ref not in html_text:
                    errors.append(f"[{slug}] Eksik ortak referans: {shared_ref}")

            if ev.get("engineType") == "onnx":
                model_file = ev.get("modelFile")
                if not model_file:
                    errors.append(f"[{slug}] engineType='onnx' ancak modelFile boş.")
                else:
                    model_path = ev_dir / str(model_file)
                    if not model_path.is_file():
                        errors.append(f"[{slug}] ONNX dosyası bulunamadı: web/events/{slug}/{model_file}")
                    if f"./{model_file}" not in html_text:
                        errors.append(f"[{slug}] HTML içinde './{model_file}' yükleme çağrısı yok.")
                if not re.search(r"ort\.env\.wasm\.numThreads\s*=\s*1\b", html_text):
                    errors.append(f"[{slug}] 'ort.env.wasm.numThreads = 1' eksik.")
                if not re.search(r"ort\.env\.wasm\.proxy\s*=\s*false\b", html_text):
                    errors.append(f"[{slug}] 'ort.env.wasm.proxy = false' eksik.")

        # Validate wiki/shared assets
        for img_field in ("icon", "cardImg"):
            rel_img = ev.get(img_field)
            if rel_img and not (shared_dir / str(rel_img)).is_file():
                errors.append(f"[{slug}] Eksik görsel ({img_field}): web/shared/{rel_img}")

    # Check for unregistered directories in web/events/
    if events_dir.is_dir():
        for child in sorted(events_dir.iterdir()):
            if child.is_dir() and child.name not in seen_slugs:
                errors.append(f"web/events/{child.name} klasörü events.js içinde kayıtlı değil.")

    # 2b. Validate window.NEXUS_ROADMAP integrity
    seen_roadmap_slugs: set[str] = set()
    roadmap_orders: list[int] = []
    required_roadmap_fields = ("order", "slug", "name", "badge", "shortDesc", "detailText", "status")
    for idx, item in enumerate(roadmap):
        if not isinstance(item, dict):
            errors.append(f"NEXUS_ROADMAP[{idx}] geçerli bir obje değil.")
            continue
        for field in required_roadmap_fields:
            if field not in item or item[field] in (None, ""):
                errors.append(f"NEXUS_ROADMAP[{idx}] ({item.get('slug', '?')}): eksik alan '{field}'")
        r_slug = str(item.get("slug", "")).strip()
        if r_slug:
            if r_slug in seen_slugs:
                errors.append(f"NEXUS_ROADMAP slug '{r_slug}' canlı NEXUS_EVENTS ile çakışıyor.")
            if r_slug in seen_roadmap_slugs:
                errors.append(f"Yinelenen NEXUS_ROADMAP slug: {r_slug}")
            seen_roadmap_slugs.add(r_slug)
        if item.get("status") != "upcoming":
            errors.append(f"NEXUS_ROADMAP[{r_slug or idx}] status='upcoming' olmalı (bulunan: {item.get('status')!r}).")
        order_val = item.get("order")
        if not isinstance(order_val, int):
            errors.append(f"NEXUS_ROADMAP[{r_slug or idx}] order tam sayı olmalı.")
        else:
            roadmap_orders.append(order_val)
        icon_val = item.get("icon")
        if icon_val and not (shared_dir / str(icon_val)).is_file():
            errors.append(f"NEXUS_ROADMAP[{r_slug or idx}] eksik ikon dosyası: web/shared/{icon_val}")

    if roadmap_orders:
        expected_orders = list(range(1, len(roadmap) + 1))
        if roadmap_orders != expected_orders:
            errors.append(f"NEXUS_ROADMAP order sırası {expected_orders} olmalı (bulunan: {roadmap_orders}).")

    # 3. Scan web/ for .py files and forbidden legacy/localhost strings
    for path in sorted(web_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix.lower() == ".py":
            errors.append(f"web/ altında yasaklı Python dosyası: {rel}")
            continue
        if path.suffix.lower() in TEXT_EXTENSIONS or path.name == "_headers":
            try:
                content = path.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                errors.append(f"UTF-8 olmayan metin dosyası: {rel}")
                continue
            for label, pat in FORBIDDEN_WEB_PATTERNS:
                if pat.search(content):
                    errors.append(f"Yasaklı ifade '{label}' bulundu: {rel}")

    # 4. Validate web/_headers (UTF-8 without BOM, /events/*/*.onnx, no COEP/COOP)
    headers_path = web_dir / "_headers"
    if not headers_path.is_file():
        errors.append("Eksik dosya: web/_headers")
    else:
        raw_bytes = headers_path.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            errors.append("web/_headers UTF-8 BOM içeriyor (BOM'suz olmalı).")
        try:
            headers_text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            errors.append("web/_headers geçerli UTF-8 değil.")
            headers_text = ""
        if "/events/:slug/*.onnx" not in headers_text and "/events/*/*.onnx" not in headers_text:
            errors.append("web/_headers içinde '/events/:slug/*.onnx' kuralı eksik.")
        for forbidden_hdr in ("Cross-Origin-Embedder-Policy", "Cross-Origin-Opener-Policy", "COEP", "COOP"):
            if forbidden_hdr.lower() in headers_text.lower():
                errors.append(f"web/_headers yasaklı başlık içeriyor: {forbidden_hdr}")

    # 5. Kralı Yakala 1:1 weight sync check
    py_weights_path = root / "engines" / "krali_yakala" / "best_weights.json"
    js_ctk_path = events_dir / "krali-yakala" / "index.html"
    if not py_weights_path.is_file():
        errors.append("Eksik dosya: engines/krali_yakala/best_weights.json")
    elif js_ctk_path.is_file():
        try:
            py_data = json.loads(py_weights_path.read_text(encoding="utf-8"))
            py_weights = {str(k): float(v) for k, v in py_data.get("weights", {}).items()}
            js_weights = parse_js_weights_object(js_ctk_path)

            py_keys = set(py_weights.keys())
            js_keys = set(js_weights.keys())
            if py_keys != js_keys:
                missing_in_js = sorted(py_keys - js_keys)
                extra_in_js = sorted(js_keys - py_keys)
                if missing_in_js:
                    errors.append(f"Kralı Yakala WEIGHTS JS'de eksik anahtarlar: {missing_in_js}")
                if extra_in_js:
                    errors.append(f"Kralı Yakala WEIGHTS JS'de fazla anahtarlar: {extra_in_js}")
            for k in sorted(py_keys & js_keys):
                if not math.isclose(py_weights[k], js_weights[k], rel_tol=0.0, abs_tol=1e-12):
                    errors.append(
                        f"Kralı Yakala WEIGHTS uyumsuzluğu [{k}]: Python={py_weights[k]} != JS={js_weights[k]}"
                    )
        except Exception as exc:
            errors.append(f"Kralı Yakala WEIGHTS senkron kontrol hatası: {exc}")

    # 5b. Kahin Yarışması opening_table.json & engine.js check
    kahin_dir = events_dir / "kahin"
    if kahin_dir.is_dir():
        kahin_engine = kahin_dir / "engine.js"
        if not kahin_engine.is_file():
            errors.append("Eksik dosya: web/events/kahin/engine.js")
        kahin_table = kahin_dir / "opening_table.json"
        if not kahin_table.is_file():
            errors.append("Eksik dosya: web/events/kahin/opening_table.json")
        else:
            try:
                table_data = json.loads(kahin_table.read_text(encoding="utf-8"))
                npc_max = table_data.get("npc_max_coins")
                if not isinstance(npc_max, dict) or len(npc_max) < 2:
                    errors.append("web/events/kahin/opening_table.json içinde 'npc_max_coins' eksik veya boş.")
            except Exception as exc:
                errors.append(f"web/events/kahin/opening_table.json parse hatası: {exc}")

    # 5c. Yutnori engine.js & prob_config.json 1:1 sync check
    yutnori_dir = events_dir / "yutnori"
    if yutnori_dir.is_dir():
        yut_engine = yutnori_dir / "engine.js"
        py_prob_path = root / "engines" / "yutnori" / "prob_config.json"
        if not yut_engine.is_file():
            errors.append("Eksik dosya: web/events/yutnori/engine.js")
        elif py_prob_path.is_file():
            try:
                js_text = yut_engine.read_text(encoding="utf-8")
                m_prob = re.search(r"const\s+PROB_CONFIG\s*=\s*(\{)", js_text)
                if not m_prob:
                    errors.append("web/events/yutnori/engine.js içinde PROB_CONFIG bulunamadı.")
                else:
                    block = _extract_balanced_block(js_text, m_prob.start(1), "{", "}")
                    js_prob = _js_literal_to_json(block)
                    py_prob = json.loads(py_prob_path.read_text(encoding="utf-8"))
                    for k in ("base_normal", "boost_normal", "base_extra", "boost_extra", "pc_normal", "pc_extra"):
                        if js_prob.get(k) != py_prob.get(k):
                            errors.append(f"Yutnori PROB_CONFIG uyumsuzluğu [{k}]: Python={py_prob.get(k)} != JS={js_prob.get(k)}")
            except Exception as exc:
                errors.append(f"Yutnori PROB_CONFIG senkron kontrol hatası: {exc}")

    # 5d. Canavar Üçlüsü engine.js check
    canavar_dir = events_dir / "canavar-uclusu"
    if canavar_dir.is_dir():
        canavar_engine = canavar_dir / "engine.js"
        if not canavar_engine.is_file():
            errors.append("Eksik dosya: web/events/canavar-uclusu/engine.js")
        canavar_html = canavar_dir / "index.html"
        if canavar_html.is_file() and "./engine.js" not in canavar_html.read_text(encoding="utf-8"):
            errors.append("web/events/canavar-uclusu/index.html içinde './engine.js' referansı eksik.")

    # 6. Verify scripts/serve_local.py serves web/
    serve_script = root / "scripts" / "serve_local.py"
    if not serve_script.is_file():
        errors.append("Eksik dosya: scripts/serve_local.py")
    else:
        serve_text = serve_script.read_text(encoding="utf-8")
        if 'os.path.join(PROJECT_ROOT, "web")' not in serve_text and "web" not in serve_text:
            errors.append("scripts/serve_local.py web/ klasörünü sunmuyor.")

    return errors


def main() -> int:
    errors = validate_site(PROJECT_ROOT)
    if errors:
        print(f"[FAIL] Site doğrulama {len(errors)} hata buldu:")
        for err in errors:
            print(f"  - {err}")
        return 1

    events = parse_events_manifest(PROJECT_ROOT / "web" / "shared" / "events.js")
    slugs = ", ".join(ev["slug"] for ev in events)
    print(f"[OK] Site doğrulama başarılı — 0 hata ({len(events)} event: {slugs}).")
    return 0


if __name__ == "__main__":
    sys.exit(main())
