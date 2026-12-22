"""从评测结果 JSON 导出静态 PNG 图表（无需浏览器/额外绘图库，仅用 Pillow）。

输出目录默认：backend/eval/results/charts/
用法：
    cd backend && .venv/bin/python -m eval.export_charts
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from eval.visualize import (
    DEFAULT_BIZ_DIR,
    DEFAULT_DU_DIR,
    EVAL_DIR,
    build_visual_data,
)

# ---------------------------------------------------------------------------
# 设计 token（与 dashboard 保持一致；静态图使用浅色卡面，已通过 dataviz 调色板校验）
# ---------------------------------------------------------------------------
SCALE = 2
BG = "#f4f6f8"
SURFACE = "#ffffff"
SURFACE_2 = "#f7f8fa"
BORDER = "#e1e5ea"
INK = "#191919"
INK2 = "#56606a"
MUTED = "#858c96"
GRID = "#e7e9ec"
AXIS = "#c2c6cc"
BLUE = "#257de0"
ORANGE = "#f47230"
NEUTRAL = "#cfd5dd"
TRACK = "#dbe9fb"
REF = "#666b73"
ACCENT_WASH = "#eaf3fd"
WHITE = "#ffffff"

WIDTH = 1400
MARGIN_X = 40

MSYH_PATH = "/home/daizxn/.fonts/msyh.ttc"
DEJAVU_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
DEJAVU_BOLD_PATH = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def hex_to_rgb(color: str) -> tuple[int, int, int]:
    value = color.lstrip("#")
    return int(value[0:2], 16), int(value[2:4], 16), int(value[4:6], 16)


def rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return "#%02x%02x%02x" % rgb


def mix(color_a: str, color_b: str, amount_b: float) -> str:
    a = hex_to_rgb(color_a)
    b = hex_to_rgb(color_b)
    return rgb_to_hex(
        tuple(int(round(a[i] * (1 - amount_b) + b[i] * amount_b)) for i in range(3))  # type: ignore[return-value]
    )


class Canvas:
    def __init__(self, width: int, height: int) -> None:
        self.w = width
        self.h = height
        self.s = SCALE
        self.img = Image.new("RGB", (width * SCALE, height * SCALE), BG)
        self.draw = ImageDraw.Draw(self.img)
        self._fonts: dict[tuple[int, bool, bool], ImageFont.FreeTypeFont] = {}
        for path in (MSYH_PATH, DEJAVU_PATH, DEJAVU_BOLD_PATH):
            if not Path(path).exists():
                raise FileNotFoundError(f"缺少字体文件：{path}")

    def _font(self, size: float, bold: bool, latin: bool) -> ImageFont.FreeTypeFont:
        px = max(1, int(round(size * self.s)))
        key = (px, bold, latin)
        cached = self._fonts.get(key)
        if cached is not None:
            return cached
        if latin:
            font = ImageFont.truetype(DEJAVU_BOLD_PATH if bold else DEJAVU_PATH, px)
        else:
            font = ImageFont.truetype(MSYH_PATH, px, index=0)
        self._fonts[key] = font
        return font

    def measure(
        self,
        text: str,
        size: float = 14,
        *,
        bold: bool = False,
        latin: bool = False,
    ) -> float:
        font = self._font(size, bold, latin)
        return float(font.getlength(str(text))) / self.s

    def text(
        self,
        x: float,
        y: float,
        content: Any,
        size: float = 14,
        color: str = INK,
        *,
        bold: bool = False,
        latin: bool = False,
        anchor: str = "lt",
    ) -> None:
        font = self._font(size, bold, latin)
        stroke = 0
        if bold and not latin:
            stroke = max(1, int(round(size * self.s * 0.022)))
        self.draw.text(
            (round(x * self.s), round(y * self.s)),
            str(content),
            font=font,
            fill=color,
            anchor=anchor,
            stroke_width=stroke,
            stroke_fill=color,
        )

    def rrect(
        self,
        box: tuple[float, float, float, float],
        radius: float = 0,
        *,
        fill: str | None = None,
        outline: str | None = None,
        width: float = 1,
    ) -> None:
        x0, y0, x1, y1 = (round(v * self.s) for v in box)
        radius_px = int(round(radius * self.s))
        width_px = max(1, int(round(width * self.s))) if outline else 0
        if radius_px > 0:
            self.draw.rounded_rectangle(
                (x0, y0, x1, y1),
                radius=radius_px,
                fill=fill,
                outline=outline,
                width=width_px,
            )
        else:
            self.draw.rectangle((x0, y0, x1, y1), fill=fill, outline=outline, width=width_px)

    def line(
        self,
        points: list[tuple[float, float]],
        fill: str,
        width: float = 1,
    ) -> None:
        pixels = [(round(x * self.s), round(y * self.s)) for x, y in points]
        self.draw.line(
            pixels,
            fill=fill,
            width=max(1, int(round(width * self.s))),
            joint="curve",
        )

    def dashed_vline(
        self,
        x: float,
        y0: float,
        y1: float,
        fill: str = REF,
        width: float = 1.5,
        dash: float = 6,
        gap: float = 4,
    ) -> None:
        cursor = y0
        while cursor < y1:
            end = min(y1, cursor + dash)
            self.line([(x, cursor), (x, end)], fill, width)
            cursor += dash + gap

    def circle(
        self,
        cx: float,
        cy: float,
        radius: float,
        *,
        fill: str | None = None,
        outline: str | None = None,
        width: float = 1,
    ) -> None:
        box = (
            round((cx - radius) * self.s),
            round((cy - radius) * self.s),
            round((cx + radius) * self.s),
            round((cy + radius) * self.s),
        )
        self.draw.ellipse(
            box,
            fill=fill,
            outline=outline,
            width=max(1, int(round(width * self.s))) if outline else 0,
        )

    def bar_rounded_right(
        self,
        x: float,
        y: float,
        width: float,
        height: float,
        fill: str,
        radius: float = 4,
    ) -> None:
        if width <= 0:
            return
        x0 = round(x * self.s)
        y0 = round(y * self.s)
        x1 = round((x + width) * self.s)
        y1 = round((y + height) * self.s)
        r = int(min(radius * self.s, x1 - x0, max(1, (y1 - y0) // 2)))
        if x1 - x0 > 2 * r and r > 0:
            self.draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill)
            self.draw.rectangle((x0, y0, x0 + r, y1), fill=fill)
        elif r > 0:
            self.draw.rounded_rectangle((x0, y0, x1, y1), radius=r, fill=fill)
        else:
            self.draw.rectangle((x0, y0, x1, y1), fill=fill)

    def output(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        final = self.img.resize((self.w, self.h), Image.Resampling.LANCZOS)
        final.save(path, format="PNG", optimize=True)


# ---------------------------------------------------------------------------
# 共享布局辅助
# ---------------------------------------------------------------------------
METHOD_ORDER = ["dense", "bm25", "hybrid_rrf", "hybrid_rrf_rerank"]
METHOD_LABELS = {
    "dense": "Dense",
    "bm25": "BM25",
    "hybrid_rrf": "Hybrid + RRF",
    "hybrid_rrf_rerank": "Hybrid + RRF + Reranker",
}


def draw_header(c: Canvas, title: str, subtitle: str) -> None:
    c.text(MARGIN_X, 26, title, 27, INK, bold=True)
    c.text(MARGIN_X, 68, subtitle, 14, INK2)
    c.text(WIDTH - MARGIN_X, 34, "TALKLIVE · RAG EVALUATION", 11.5, MUTED, latin=True, anchor="rt")


def draw_note(c: Canvas, y: float, text: str, color: str = INK2, size: float = 13) -> None:
    c.rrect((MARGIN_X, y + 1, MARGIN_X + 3, y + 18), fill=BLUE)
    c.text(MARGIN_X + 15, y + 9, text, size, color, anchor="lm")


def ms_label(value: float) -> str:
    if value >= 100:
        return f"{value:.1f} ms"
    return f"{value:.2f} ms"


def draw_bar_panels(
    c: Canvas,
    box: tuple[float, float, float, float],
    panels: list[dict[str, Any]],
    *,
    columns: int,
    row_height: float = 40,
    bar_height: float = 22,
    gap_x: float = 30,
    gap_y: float = 22,
    title_height: float = 34,
) -> None:
    x0, y0, x1, y1 = box
    panel_w = (x1 - x0 - gap_x * (columns - 1)) / columns
    all_rows = [row for panel in panels for row in panel["rows"]]
    label_w = max(c.measure(row["label"], 13, latin=False) for row in all_rows) + 18
    value_w = max(c.measure(row["display"], 14, bold=True, latin=True) for row in all_rows) + 14
    row_count = len(panels[0]["rows"])
    panel_h = title_height + row_count * row_height + 4 + 26
    for index, panel in enumerate(panels):
        col = index % columns
        grid_row = index // columns
        px = x0 + col * (panel_w + gap_x)
        py = y0 + grid_row * (panel_h + gap_y)
        if panel.get("title"):
            title_latin = panel.get("title_latin", True)
            c.text(px, py + 2, panel["title"], 16, INK, bold=True, latin=title_latin)
        rows_top = py + title_height
        plot_x = px + label_w
        plot_w = panel_w - label_w - value_w - 2
        rows_end = rows_top + row_count * row_height
        axis_y = rows_end + 4
        ticks = panel["ticks"]
        max_value = panel["max"]
        for tick in ticks:
            tx = plot_x + (tick / max_value) * plot_w
            c.line([(tx, rows_top - 6), (tx, axis_y)], GRID, 1)
        c.line([(plot_x, rows_top - 6), (plot_x, axis_y)], AXIS, 1)
        for row_index, row in enumerate(panel["rows"]):
            center_y = rows_top + row_index * row_height + row_height / 2
            bar_y = center_y - bar_height / 2
            bar_w = max(0.0, min(max_value, float(row["value"])) / max_value) * plot_w
            c.text(px, center_y, row["label"], 13, INK2, anchor="lm")
            if bar_w > 0:
                c.bar_rounded_right(
                    plot_x,
                    bar_y,
                    bar_w,
                    bar_height,
                    row.get("color", BLUE),
                    radius=4,
                )
            c.text(
                plot_x + bar_w + 8,
                center_y,
                row["display"],
                14,
                INK,
                bold=True,
                latin=True,
                anchor="lm",
            )
        tick_format = panel.get("tick_format", lambda v: str(v))
        for tick in ticks:
            tx = plot_x + (tick / max_value) * plot_w
            c.text(tx, axis_y + 12, tick_format(tick), 11, MUTED, latin=True, anchor="mt")


def quality_panels(
    quality: dict[str, Any],
    metric_specs: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = []
    for key, label in metric_specs:
        rows = []
        for method in METHOD_ORDER:
            metrics = quality["methods"][method]["metrics"]
            value = float(metrics[key])
            rows.append(
                {
                    "label": METHOD_LABELS[method],
                    "value": value,
                    "display": f"{value:.4f}",
                    "color": BLUE,
                }
            )
        panels.append(
            {
                "title": label,
                "title_latin": True,
                "rows": rows,
                "max": 1.0,
                "ticks": [0, 0.25, 0.5, 0.75, 1.0],
                "tick_format": lambda v: "0" if v == 0 else f"{v:.2f}",
            }
        )
    return panels


# ---------------------------------------------------------------------------
# 图 1：DuRetrieval 检索质量
# ---------------------------------------------------------------------------
def chart_quality_duretrieval(data: dict[str, Any], path: Path) -> None:
    W, H = WIDTH, 704
    c = Canvas(W, H)
    draw_header(
        c,
        "DuRetrieval · 检索质量消融",
        "150 条可作答查询 · 四组方法共享同一索引与同一批查询 · 数值越高越好",
    )
    c.rrect((40, 106, 1360, 634), radius=16, fill=SURFACE, outline=BORDER, width=1)
    panels = quality_panels(
        data["quality"]["duretrieval"],
        [("recall@3", "Recall@3"), ("recall@5", "Recall@5"), ("recall@10", "Recall@10"), ("ndcg@10", "NDCG@10")],
    )
    draw_bar_panels(c, (66, 130, 1334, 610), panels, columns=2, row_height=40, bar_height=22)
    meta = data["meta"]["du"]["dataset"]["meta"]
    docs = data["meta"]["du"]["dataset"]["documents"]
    ratio = meta["unique_positive_docs"] / docs * 100
    draw_note(
        c,
        652,
        f"抽样口径：唯一相关文档 {meta['unique_positive_docs']} / {docs}（{ratio:.1f}%），正样本占比偏高，Recall 易偏饱和；增大 --max-docs 增加干扰文档后可复核。",
    )
    c.text(
        MARGIN_X + 15,
        680,
        "指标口径：Recall@k = Top-k 命中相关文档数 / 该查询全部相关文档数；NDCG@10 使用 qrels 分数计算。",
        12,
        MUTED,
    )
    c.output(path)


# ---------------------------------------------------------------------------
# 图 2：业务模板质量
# ---------------------------------------------------------------------------
def chart_quality_business(data: dict[str, Any], path: Path) -> None:
    W, H = WIDTH, 462
    c = Canvas(W, H)
    draw_header(
        c,
        "中文业务模板 · MRR 与 NDCG",
        "13 条可作答查询 · Recall@3/5/10/20 均已饱和到 1.0000，排序质量看 MRR@10 / NDCG@10",
    )
    c.rrect((40, 106, 1360, 384), radius=16, fill=SURFACE, outline=BORDER, width=1)
    panels = quality_panels(
        data["quality"]["business"],
        [("mrr@10", "MRR@10"), ("ndcg@10", "NDCG@10")],
    )
    draw_bar_panels(c, (66, 130, 1334, 360), panels, columns=2, row_height=40, bar_height=22)
    draw_note(
        c,
        408,
        "业务模板：38 篇文档、18 条查询（5 条无答案/干扰题不参与 Recall/NDCG 平均）；高正样本密度下 Recall 已饱和。",
    )
    c.output(path)


# ---------------------------------------------------------------------------
# 图 3：延迟与瓶颈
# ---------------------------------------------------------------------------
def chart_latency(data: dict[str, Any], path: Path) -> None:
    W, H = WIDTH, 592
    c = Canvas(W, H)
    draw_header(
        c,
        "DuRetrieval · 延迟与瓶颈",
        "平均延迟（ms）· GPU 同步边界内逐阶段计时 · 模型加载、预热与首轮推理不计入查询延迟",
    )
    latency = data["latency"]["duretrieval"]
    e2e = latency["end_to_end_ms"]
    stages = latency["per_query_ms"]

    # 左卡：端到端
    left = (40, 106, 680, 466)
    c.rrect(left, radius=16, fill=SURFACE, outline=BORDER, width=1)
    c.text(66, 130, "端到端平均延迟", 17, INK, bold=True)
    c.text(66, 158, "蓝色为完整链路，灰色为其它消融链路", 12.5, INK2)
    e2e_specs = [
        ("dense_e2e", "Dense-only", NEUTRAL),
        ("bm25_e2e", "BM25-only", NEUTRAL),
        ("hybrid_rrf_e2e", "Hybrid + RRF", NEUTRAL),
        ("hybrid_rrf_rerank_e2e", "完整链路 + Reranker", BLUE),
    ]
    e2e_rows = [
        {
            "label": label,
            "value": e2e[key]["mean"],
            "display": ms_label(e2e[key]["mean"]),
            "color": color,
        }
        for key, label, color in e2e_specs
    ]
    draw_bar_panels(
        c,
        (66, 184, 654, 448),
        [
            {
                "rows": e2e_rows,
                "max": 600,
                "ticks": [0, 150, 300, 450, 600],
                "tick_format": lambda v: f"{v:.0f}",
            }
        ],
        columns=1,
        row_height=42,
        bar_height=22,
        title_height=0,
    )
    e2e_full = e2e["hybrid_rrf_rerank_e2e"]
    c.text(
        66,
        424,
        f"P50 {e2e_full['p50']:.1f} ms · P95 {e2e_full['p95']:.1f} ms · P99 {e2e_full['p99']:.1f} ms · n={e2e_full['count']}",
        12.5,
        INK2,
    )

    # 右卡：分阶段 + Reranker callout
    right = (720, 106, 1360, 466)
    c.rrect(right, radius=16, fill=SURFACE, outline=BORDER, width=1)
    c.text(746, 130, "分阶段平均延迟（Reranker 之外）", 17, INK, bold=True)
    c.text(746, 158, "Query Embedding、Dense、BM25 与 RRF 融合", 12.5, INK2)
    stage_specs = [
        ("query_embedding", "Query Embedding"),
        ("dense_query", "Dense（Chroma）"),
        ("bm25_query", "BM25"),
        ("rrf_fusion", "RRF 融合"),
    ]
    stage_rows = [
        {
            "label": label,
            "value": stages[key]["mean"],
            "display": ms_label(stages[key]["mean"]),
            "color": BLUE,
        }
        for key, label in stage_specs
    ]
    draw_bar_panels(
        c,
        (746, 184, 1334, 448),
        [
            {
                "rows": stage_rows,
                "max": 50,
                "ticks": [0, 10, 20, 30, 40, 50],
                "tick_format": lambda v: f"{v:.0f}",
            }
        ],
        columns=1,
        row_height=42,
        bar_height=22,
        title_height=0,
    )
    rerank = stages["reranker"]
    share = rerank["mean"] / e2e_full["mean"] * 100
    c.rrect((746, 398, 1334, 452), radius=10, fill=ACCENT_WASH)
    big = f"{rerank['mean']:.1f} ms"
    c.text(762, 425, big, 24, INK, bold=True, latin=True, anchor="lm")
    big_w = c.measure(big, 24, bold=True, latin=True)
    c.text(762 + big_w + 14, 416, "Reranker 平均延迟", 13, INK, anchor="lm")
    c.text(
        762 + big_w + 14,
        436,
        f"占完整链路 {share:.1f}% · P95 {rerank['p95']:.1f} ms · P99 {rerank['p99']:.1f} ms",
        12,
        INK2,
        anchor="lm",
    )

    biz = data["latency"]["business"]
    biz_e2e = biz["end_to_end_ms"]["hybrid_rrf_rerank_e2e"]
    biz_rerank = biz["per_query_ms"]["reranker"]
    draw_note(
        c,
        494,
        f"业务模板对比（18 条查询）：Reranker 平均 {biz_rerank['mean']:.1f} ms，完整链路 {biz_e2e['mean']:.1f} ms（P95 {biz_e2e['p95']:.1f} ms）；短文本片段使 Reranker 延迟显著更低。",
    )
    c.text(
        MARGIN_X + 15,
        524,
        "完整链路 = Query Embedding + Dense + BM25 + RRF + Reranker；查询向量在各消融组间复用。",
        12,
        MUTED,
    )
    c.output(path)


# ---------------------------------------------------------------------------
# 图 4：索引与资源
# ---------------------------------------------------------------------------
def chart_index_resources(data: dict[str, Any], path: Path) -> None:
    W, H = WIDTH, 540
    c = Canvas(W, H)
    draw_header(
        c,
        "DuRetrieval · 索引构建与运行资源",
        "1000 篇文档 · 索引总耗时 {:.2f} s · 预热（Embedding / jieba / Reranker）单独统计，不计入索引耗时".format(
            data["indexing"]["total_index_s"]
        ),
    )
    idx = data["indexing"]
    # 左卡
    c.rrect((40, 106, 760, 432), radius=16, fill=SURFACE, outline=BORDER, width=1)
    c.text(66, 130, "索引构建耗时", 17, INK, bold=True)
    c.text(66, 158, f"{idx['documents']} 篇 · 总耗时 {idx['total_index_s']:.2f} s", 12.5, INK2)
    rows = [
        {
            "label": "Embedding（BGE-M3）",
            "value": idx["embedding"]["total_s"],
            "display": f"{idx['embedding']['total_s']:.2f} s",
            "color": BLUE,
        },
        {
            "label": "Chroma 写入",
            "value": idx["chroma_write"]["total_s"],
            "display": f"{idx['chroma_write']['total_s']:.2f} s",
            "color": BLUE,
        },
        {
            "label": "BM25 建索引",
            "value": idx["bm25"]["total_s"],
            "display": f"{idx['bm25']['total_s']:.2f} s",
            "color": BLUE,
        },
    ]
    draw_bar_panels(
        c,
        (66, 184, 734, 420),
        [
            {
                "rows": rows,
                "max": 30,
                "ticks": [0, 5, 10, 15, 20, 25, 30],
                "tick_format": lambda v: f"{v:.0f}",
            }
        ],
        columns=1,
        row_height=42,
        bar_height=22,
        title_height=0,
    )
    stats = [
        (f"{idx['embedding']['chunks_per_s']:.2f} chunks/s", "Embedding 吞吐 · batch 16"),
        (f"{idx['chroma_write']['chunks_per_s']:.2f} chunks/s", "Chroma 吞吐 · 4 批 × 256"),
        (f"{idx['bm25']['total_s']:.3f} s", "BM25 · 含 Chroma 导出文档"),
    ]
    col_w = (734 - 66 - 2 * 20) / 3
    for i, (value, label) in enumerate(stats):
        sx = 66 + i * (col_w + 20)
        c.text(sx, 368, value, 18, INK, bold=True, latin=True)
        c.text(sx, 394, label, 11.5, INK2)

    # 右卡：资源
    c.rrect((800, 106, 1360, 432), radius=16, fill=SURFACE, outline=BORDER, width=1)
    c.text(826, 130, "运行资源", 17, INK, bold=True)
    gpu = data["memory"]["gpu"]
    c.text(826, 158, f"{gpu['device']} · {gpu['total_vram_mb'] / 1024:.2f} GB 显存", 12.5, INK2)
    reserved_gb = gpu["peak_reserved_mb"] / 1024
    total_gb = gpu["total_vram_mb"] / 1024
    pct = gpu["peak_reserved_mb"] / gpu["total_vram_mb"] * 100
    c.text(826, 194, "GPU 显存保留峰值", 13, INK2)
    c.text(
        1334,
        194,
        f"{reserved_gb:.2f} / {total_gb:.2f} GB（{pct:.1f}%）",
        13,
        INK,
        anchor="rt",
    )
    c.rrect((826, 220, 1334, 234), radius=7, fill=TRACK)
    fill_w = max(14, (1334 - 826) * min(1.0, pct / 100))
    c.rrect((826, 220, 826 + fill_w, 234), radius=7, fill=BLUE)
    mem = data["memory"]
    mini = [
        (f"{mem['peak_rss_mb'] / 1024:.2f} GB", "阶段峰值 RSS"),
        (f"{mem['process_peak_rss_mb'] / 1024:.2f} GB", "进程峰值 RSS（含数据加载）"),
        (f"{gpu['peak_allocated_mb'] / 1024:.2f} GB", "GPU allocated 峰值"),
        (f"{reserved_gb:.2f} GB", "GPU reserved 峰值"),
    ]
    col_w2 = (1334 - 826 - 20) / 2
    for i, (value, label) in enumerate(mini):
        col = i % 2
        row = i // 2
        sx = 826 + col * (col_w2 + 20)
        sy = 266 + row * 66
        c.text(sx, sy, value, 21, INK, bold=True, latin=True)
        c.text(sx, sy + 28, label, 11.5, INK2)
    c.text(826, 392, "采样峰值 RSS 覆盖索引与查询阶段；GPU 由 torch.cuda 峰值统计。", 11.5, MUTED)

    draw_note(
        c,
        464,
        "索引耗时不含模型预热：Embedding 预热与 jieba 初始化、查询/Reranker 预热均单独记录；Chroma 写入 4 批 × 256。",
    )
    c.text(
        MARGIN_X + 15,
        492,
        f"索引构成：Embedding {idx['embedding']['total_s']:.2f} s + Chroma {idx['chroma_write']['total_s']:.2f} s + BM25 {idx['bm25']['total_s']:.2f} s = {idx['total_index_s']:.2f} s。",
        12,
        MUTED,
    )
    c.output(path)


# ---------------------------------------------------------------------------
# 图 5：分数分布与阈值
# ---------------------------------------------------------------------------
def chart_score_distribution(data: dict[str, Any], path: Path) -> None:
    W, H = WIDTH, 552
    c = Canvas(W, H)
    draw_header(
        c,
        "DuRetrieval · 分数分布与文档级阈值",
        "候选文档对统计（未标注相关的候选计为非相关）· rerank_score 为原始相关性分值（logit），仅用于排序与阈值观察，不是概率",
    )
    # 图例
    legend_y = 104
    c.rrect((42, legend_y, 54, legend_y + 12), radius=2, fill=BLUE)
    c.text(62, legend_y + 6, "相关文档", 12.5, INK2, anchor="lm")
    c.rrect((152, legend_y, 164, legend_y + 12), radius=2, fill=ORANGE)
    c.text(172, legend_y + 6, "非相关文档", 12.5, INK2, anchor="lm")
    c.dashed_vline(284, legend_y - 1, legend_y + 13, REF, 1.5, 6, 4)
    c.text(300, legend_y + 6, "最佳 F1 阈值", 12.5, INK2, anchor="lm")

    c.rrect((40, 128, 1360, 432), radius=16, fill=SURFACE, outline=BORDER, width=1)
    scores = data["scores"]["duretrieval"]
    panels = [
        {
            "title": "dense_score（cosine 相似度）",
            "dist": scores["dense"],
            "domain": (0.25, 0.90),
            "ticks": [0.30, 0.45, 0.60, 0.75, 0.90],
            "tick_format": lambda v: f"{v:.2f}",
        },
        {
            "title": "rerank_score（原始 logit）",
            "dist": scores["rerank"],
            "domain": (-12.0, 12.0),
            "ticks": [-12, -8, -4, 0, 4, 8, 12],
            "tick_format": lambda v: f"{v:.0f}",
        },
    ]
    gap = 30
    panel_w = (1228 - gap) / 2
    for index, panel in enumerate(panels):
        px = 66 + index * (panel_w + gap)
        py = 152
        dist = panel["dist"]
        th = dist["threshold_analysis"]
        c.text(px, py, panel["title"], 15, INK, bold=True)
        c.text(
            px,
            py + 27,
            f"最佳 F1 阈值 ≥ {th['best_threshold']:.4f} · P {th['precision']:.3f} · R {th['recall']:.3f} · F1 {th['f1']:.3f}",
            12,
            INK2,
        )
        label_w = 112
        plot_x = px + label_w
        plot_w = panel_w - label_w - 18
        rows_top = py + 58
        row_h = 84
        axis_y = rows_top + 2 * row_h + 4
        dom0, dom1 = panel["domain"]

        def x_of(value: float) -> float:
            return plot_x + ((value - dom0) / (dom1 - dom0)) * plot_w

        for tick in panel["ticks"]:
            tx = x_of(tick)
            c.line([(tx, rows_top - 4), (tx, axis_y)], GRID, 1)
            c.text(tx, axis_y + 12, panel["tick_format"](tick), 11, MUTED, latin=True, anchor="mt")
        c.line([(plot_x, axis_y), (plot_x + plot_w, axis_y)], AXIS, 1)
        threshold_x = x_of(th["best_threshold"])
        c.dashed_vline(threshold_x, rows_top - 6, axis_y, REF, 1.5, 6, 4)

        rows = [
            ("相关文档", dist["positive"], BLUE),
            ("非相关文档", dist["negative"], ORANGE),
        ]
        for row_index, (label, stats, color) in enumerate(rows):
            center_y = rows_top + row_index * row_h + row_h / 2
            c.rrect((px, center_y - 20, px + 12, center_y - 8), radius=2, fill=color)
            c.text(px + 20, center_y - 14, label, 13, INK, anchor="lm")
            c.text(px + 20, center_y + 7, f"n={stats['count']:,}", 11, MUTED, latin=True, anchor="lm")
            light = mix(color, SURFACE, 0.45)
            x1 = x_of(stats["p10"])
            x2 = x_of(stats["p90"])
            c.line([(x1, center_y), (x2, center_y)], light, 3)
            c.circle(x1, center_y, 1.5, fill=light)
            c.circle(x2, center_y, 1.5, fill=light)
            bx1 = x_of(stats["p25"])
            bx2 = x_of(stats["p75"])
            c.rrect((bx1, center_y - 8, max(bx1 + 2, bx2), center_y + 8), radius=4, fill=color)
            median_x = x_of(stats["median"])
            c.circle(median_x, center_y, 9, fill=SURFACE)
            c.circle(median_x, center_y, 6.5, fill=color)
            median_label = f"中位 {stats['median']:.4f}"
            label_w_px = c.measure(median_label, 11.5, latin=False) + 10
            label_y = center_y - 31
            c.rrect(
                (median_x - label_w_px / 2, label_y - 9, median_x + label_w_px / 2, label_y + 9),
                radius=5,
                fill=SURFACE,
            )
            c.text(median_x, label_y, median_label, 11.5, INK2, latin=False, anchor="mm")

    draw_note(
        c,
        456,
        "阈值仅作观察：dense_score 阈值作用于 Dense 召回阶段（RRF 之前）；rerank_score 为原始 logit，不是概率或可信度百分比。",
    )
    c.text(
        MARGIN_X + 15,
        484,
        "图形口径：区间线 P10–P90，色块 P25–P75，圆点及标注为中位数；细致数值见 dashboard.html 与 metrics_summary.json。",
        12,
        MUTED,
    )
    c.output(path)


# ---------------------------------------------------------------------------
# 图 6：业务模板 Top1 分值
# ---------------------------------------------------------------------------
def chart_business_top1(data: dict[str, Any], path: Path) -> None:
    W, H = WIDTH, 540
    c = Canvas(W, H)
    biz = data["scores"]["business"]
    points = biz["top1_points"]
    threshold = biz["top1"]["threshold_analysis"]["rerank"]
    draw_header(
        c,
        "中文业务模板 · Query Top1 Rerank 分值",
        "每条查询按 Rerank 第一名分值 · 13 条有答案 vs 5 条无答案 / 干扰题 · 虚线为 Top1 参考阈值（仅小样本，作方向性参考）",
    )
    legend_y = 104
    c.circle(48, legend_y + 6, 5, fill=BLUE)
    c.text(60, legend_y + 6, "有答案查询", 12.5, INK2, anchor="lm")
    c.circle(160, legend_y + 6, 5, fill=ORANGE)
    c.text(172, legend_y + 6, "无答案 / 干扰题", 12.5, INK2, anchor="lm")
    c.dashed_vline(292, legend_y - 1, legend_y + 13, REF, 1.5, 6, 4)
    c.text(308, legend_y + 6, "Top1 参考阈值", 12.5, INK2, anchor="lm")

    c.rrect((40, 128, 1360, 418), radius=16, fill=SURFACE, outline=BORDER, width=1)
    inner_x = 68
    label_w = 156
    plot_x = inner_x + label_w
    plot_w = 1332 - plot_x - 10
    dom0, dom1 = -8.0, 9.0
    ticks = [-8, -4, 0, 4, 8]

    def x_of(value: float) -> float:
        return plot_x + ((value - dom0) / (dom1 - dom0)) * plot_w

    rows_top = 172
    row_h = 90
    axis_y = rows_top + 2 * row_h + 4
    for tick in ticks:
        tx = x_of(tick)
        c.line([(tx, rows_top - 14), (tx, axis_y)], GRID, 1)
        c.text(tx, axis_y + 12, f"{tick:+d}" if tick > 0 else f"{tick}", 11, MUTED, latin=True, anchor="mt")
    c.line([(plot_x, axis_y), (plot_x + plot_w, axis_y)], AXIS, 1)
    threshold_x = x_of(threshold["best_threshold"])
    c.dashed_vline(threshold_x, rows_top - 14, axis_y, REF, 1.5, 6, 4)
    threshold_label = f"Top1 阈值 {threshold['best_threshold']:.2f} · F1 {threshold['f1']:.2f}"
    tw = c.measure(threshold_label, 12)
    tx = min(max(threshold_x, plot_x + tw / 2), plot_x + plot_w - tw / 2)
    c.text(tx, 144, threshold_label, 12, INK2, anchor="mt")

    groups = [
        ("有答案", "有答案", [p for p in points if not p["no_answer"]], BLUE),
        ("无答案 / 干扰题", "无答案", [p for p in points if p["no_answer"]], ORANGE),
    ]
    offsets = [0, -18, 18, -9, 9, -24, 24, -13, 13, -4, 4, -20, 20]
    placed: dict[str, tuple[float, float]] = {}
    for row_index, (label, short, group, color) in enumerate(groups):
        center_y = rows_top + row_index * row_h + row_h / 2
        c.line([(plot_x, center_y), (plot_x + plot_w, center_y)], GRID, 1)
        c.circle(inner_x + 5, center_y, 5, fill=color)
        c.text(inner_x + 17, center_y, f"{label} · {len(group)}", 13, INK, anchor="lm")
        ordered = sorted(group, key=lambda p: p["rerank_score"])
        for index, point in enumerate(ordered):
            px = x_of(point["rerank_score"])
            py = center_y + offsets[index % len(offsets)]
            placed[point["id"]] = (px, py)
            c.circle(px, py, 11, fill=SURFACE)
            c.circle(px, py, 8, fill=color)

    answerable = [p for p in points if not p["no_answer"]]
    no_answer = [p for p in points if p["no_answer"]]
    min_ans = min(answerable, key=lambda p: p["rerank_score"])
    max_no = max(no_answer, key=lambda p: p["rerank_score"])

    def annotate(point: dict[str, Any], label: str) -> None:
        px, py = placed[point["id"]]
        tw = c.measure(label, 12)
        bx = min(max(px, plot_x + tw / 2 + 6), plot_x + plot_w - tw / 2 - 6)
        box_y = py - 42
        c.rrect((bx - tw / 2 - 6, box_y - 10, bx + tw / 2 + 6, box_y + 10), radius=5, fill=SURFACE)
        c.text(bx, box_y, label, 12, INK2, anchor="mm")
        c.line([(px, py - 11), (bx, box_y + 10)], MUTED, 1)

    annotate(min_ans, f"最低有答案 {min_ans['id']} · {min_ans['rerank_score']:.2f}")
    annotate(max_no, f"最高无答案 {max_no['id']} · {max_no['rerank_score']:.2f}")

    draw_note(
        c,
        444,
        f"无答案最高 Top1 = {max_no['rerank_score']:.2f}（{max_no['id']}），有答案最低 Top1 = {min_ans['rerank_score']:.2f}（{min_ans['id']}），两者存在重叠；"
        f"Top1 阈值 {threshold['best_threshold']:.2f} 基于仅 {len(no_answer)} 条无答案样本，仅作方向性参考。",
    )
    c.text(
        MARGIN_X + 15,
        472,
        "业务模板：38 篇文档 / 18 条查询；5 条无答案查询不参与 Recall/NDCG 平均。分数为 Reranker 原始 logit，不是概率。",
        12,
        MUTED,
    )
    c.output(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出 TalkLive RAG 评测 PNG 图表")
    parser.add_argument("--duretrieval-dir", default=str(DEFAULT_DU_DIR))
    parser.add_argument("--business-dir", default=str(DEFAULT_BIZ_DIR))
    parser.add_argument("--output-dir", default=str(EVAL_DIR / "results" / "charts"))
    args = parser.parse_args(argv)

    data = build_visual_data(
        Path(args.duretrieval_dir).expanduser().resolve(),
        Path(args.business_dir).expanduser().resolve(),
    )
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    outputs = [
        ("01_retrieval_quality_duretrieval.png", chart_quality_duretrieval),
        ("02_retrieval_quality_business.png", chart_quality_business),
        ("03_latency_breakdown.png", chart_latency),
        ("04_indexing_and_resources.png", chart_index_resources),
        ("05_score_distribution.png", chart_score_distribution),
        ("06_business_top1_scores.png", chart_business_top1),
    ]
    for filename, draw_fn in outputs:
        target = out_dir / filename
        draw_fn(data, target)
        print(f"已生成：{target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
