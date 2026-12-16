"""Generate a dark-themed small-multiples SVG chart from benchmarks/reproducible_summary.json."""

from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SUMMARY_PATH = ROOT / "benchmarks" / "reproducible_summary.json"
OUT_PATH = ROOT / "docs" / "charts" / "benchmark_comparison.svg"

BG = "#0d1117"
CARD_BG = "#161b22"
BORDER = "#30363d"
TEXT = "#e6edf3"
MUTED = "#8b949e"
TRACK = "#21262d"


def _bar_row(x: float, y: float, w: float, label: str, pct: float, val_text: str, color: str) -> list[str]:
    clamped = max(0.0, min(100.0, pct))
    fill_w = round(w * (clamped / 100.0), 1)
    return [
        f'<text x="{x}" y="{y}" fill="{MUTED}" font-size="11.5">{html.escape(label)}</text>',
        f'<text x="{x + w}" y="{y}" fill="{TEXT}" font-size="11.5" font-weight="600" text-anchor="end">{html.escape(val_text)}</text>',
        f'<rect x="{x}" y="{y + 6}" width="{w}" height="8" rx="4" fill="{TRACK}"/>',
        f'<rect x="{x}" y="{y + 6}" width="{fill_w}" height="8" rx="4" fill="{color}"/>',
    ]


def _card(col: int, row: int, title: str, subtitle: str, rows: list[tuple[str, float, str, str]]) -> list[str]:
    cw, ch = 296, 174
    gap_x, gap_y = 16, 16
    x0 = 20 + col * (cw + gap_x)
    y0 = 64 + row * (ch + gap_y)
    lines = [
        f'<rect x="{x0}" y="{y0}" width="{cw}" height="{ch}" rx="10" fill="{CARD_BG}" stroke="{BORDER}" stroke-width="1"/>',
        f'<text x="{x0 + 16}" y="{y0 + 26}" fill="{TEXT}" font-size="14" font-weight="600">{html.escape(title)}</text>',
        f'<text x="{x0 + 16}" y="{y0 + 44}" fill="{MUTED}" font-size="11">{html.escape(subtitle)}</text>',
    ]
    bar_w = cw - 32
    for idx, (label, pct, val_text, color) in enumerate(rows):
        ry = y0 + 70 + idx * 34
        lines.extend(_bar_row(x0 + 16, ry, bar_w, label, pct, val_text, color))
    return lines


def build_svg(data: dict) -> str:
    e = data["engines"]
    balik = e["balik"]
    okey = e["okey"]
    krali = e["krali-yakala"]
    kahin = e["kahin"]
    yut = e["yutnori"]
    canavar = e["canavar-uclusu"]

    cards = [
        (
            0,
            0,
            "Fish Jigsaw (YABBY)",
            f"ONNX 681.8 KB | N={balik['games']}, seed={balik['seed']}",
            [
                ("Finish <=24 moves", balik["measured"]["win_25_pct"], f"{balik['measured']['win_25_pct']:.1f}%", "#f85149"),
                ("Gold L (<=10 moves)", balik["measured"]["gold_L_pct"], f"{balik['measured']['gold_L_pct']:.1f}% (Exact 19.2%)", "#d29922"),
                ("Avg moves vs 24 cap", (balik["measured"]["avg_moves"] / 24.0) * 100.0, f"{balik['measured']['avg_moves']:.2f} (Exact 15.57)", "#58a6ff"),
            ],
        ),
        (
            1,
            0,
            "Okey Card (YANCI)",
            f"ONNX 1.74 MB | N={okey['games']}, seed={okey['seed']}",
            [
                ("Silver+ (>=300, p_silver)", okey["measured_hybrid_fast"]["p_silver"]["silver_plus_pct"], f"{okey['measured_hybrid_fast']['p_silver']['silver_plus_pct']:.1f}%", "#a371f7"),
                ("Gold (>=400, p_gold)", okey["measured_hybrid_fast"]["p_gold"]["gold_pct"], f"{okey['measured_hybrid_fast']['p_gold']['gold_pct']:.1f}%", "#d29922"),
                ("Avg score vs 400", (okey["measured_hybrid_fast"]["p_silver"]["avg_score"] / 400.0) * 100.0, f"{okey['measured_hybrid_fast']['p_silver']['avg_score']:.1f} pts", "#58a6ff"),
            ],
        ),
        (
            2,
            0,
            "Catch the King (YARGI)",
            f"Pure JS Fast | N={krali['games']}, seed={krali['seed']}",
            [
                ("Silver+ (>=400)", krali["measured_fast"]["p_gold"]["silver_plus_pct"], f"{krali['measured_fast']['p_gold']['silver_plus_pct']:.1f}%", "#3fb950"),
                ("Gold (>=550)", krali["measured_fast"]["p_gold"]["gold_pct"], f"{krali['measured_fast']['p_gold']['gold_pct']:.1f}%", "#d29922"),
                ("Avg score vs 600", (krali["measured_fast"]["p_gold"]["avg_score"] / 600.0) * 100.0, f"{krali['measured_fast']['p_gold']['avg_score']:.1f} pts", "#58a6ff"),
            ],
        ),
        (
            0,
            1,
            "Seer Contest (KAHIN)",
            f"Exact Expectimax | N={kahin['games_total']}, seed={kahin['seed_range']}",
            [
                ("Win rate (NPC starts)", kahin["measured"]["npc_starts"]["win_pct"], f"{kahin['measured']['npc_starts']['win_pct']:.1f}%", "#3fb950"),
                ("Win rate (Player starts)", kahin["measured"]["player_starts"]["win_pct"], f"{kahin['measured']['player_starts']['win_pct']:.1f}%", "#58a6ff"),
                ("Combined avg coins / 9", (kahin["measured"]["combined_avg_coins"] / 9.0) * 100.0, f"{kahin['measured']['combined_avg_coins']:.2f} coins", "#a371f7"),
            ],
        ),
        (
            1,
            1,
            "Yutnori (YAZGI)",
            f"ONNX 1.70 MB | N={yut['games']}, seed={yut['seed']}",
            [
                ("Silver+ (>=150, onnx_silver)", yut["measured"]["onnx_silver"]["silver_plus_pct"], f"{yut['measured']['onnx_silver']['silver_plus_pct']:.1f}% (Exact 79.3%)", "#3fb950"),
                ("Gold (>=220, onnx_gold)", yut["measured"]["onnx_gold"]["gold_pct"], f"{yut['measured']['onnx_gold']['gold_pct']:.1f}% (Exact 36.4%)", "#d29922"),
                ("Win vs PC (onnx_silver)", yut["measured"]["onnx_silver"]["win_pct"], f"{yut['measured']['onnx_silver']['win_pct']:.1f}%", "#58a6ff"),
            ],
        ),
        (
            2,
            1,
            "Monster Trio (YANKI)",
            f"Exact DP (0 weights) | N={canavar['games']}, seed={canavar['seed_range']}",
            [
                ("Silver+ (<=24 turns)", canavar["measured"]["exact_dp_silver"]["silver_plus_pct"], f"{canavar['measured']['exact_dp_silver']['silver_plus_pct']:.1f}%", "#3fb950"),
                ("Gold (<=16 turns)", canavar["measured"]["exact_dp_gold"]["gold_pct"], f"{canavar['measured']['exact_dp_gold']['gold_pct']:.1f}% (Exact 85.2%)", "#d29922"),
                ("Avg turns vs 24 cap", (canavar["measured"]["exact_dp_gold"]["avg_turns"] / 24.0) * 100.0, f"{canavar['measured']['exact_dp_gold']['avg_turns']:.2f} turns", "#58a6ff"),
            ],
        ),
    ]

    width, height = 960, 444
    svg_lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img" aria-label="Wiki2 quick benchmark summary across 6 engines">',
        "<style>text { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif; }</style>",
        f'<rect width="{width}" height="{height}" rx="12" fill="{BG}"/>',
        f'<text x="20" y="30" fill="{TEXT}" font-size="16" font-weight="600">Wiki2 Quick Benchmark Summary (benchmarks/reproducible_summary.json)</text>',
        f'<text x="20" y="48" fill="{MUTED}" font-size="12">Generated by scripts/run_benchmarks.py --mode quick (each engine shown on its own metric scale)</text>',
    ]
    for c in cards:
        svg_lines.extend(_card(*c))
    svg_lines.append("</svg>")
    return "\n".join(svg_lines) + "\n"


def main() -> None:
    data = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(build_svg(data), encoding="utf-8")
    print(f"Wrote {OUT_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
