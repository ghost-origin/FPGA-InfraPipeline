"""Annotated PDF & live page preview renderer for zero-GPU pure-FPGA MinerU demo."""

from __future__ import annotations

import pathlib
from collections import Counter

from PIL import Image, ImageDraw, ImageFont

LABEL_COLORS: dict[str, tuple[int, int, int]] = {
    "inline_formula": (15, 118, 110),
    "display_formula": (37, 99, 235),
    "formula_number": (29, 78, 216),
    "doc_title": (126, 34, 206),
    "paragraph_title": (147, 51, 234),
    "abstract": (109, 40, 217),
    "table": (217, 119, 6),
    "image": (234, 88, 12),
    "chart": (202, 138, 4),
    "figure_title": (180, 83, 9),
    "text": (71, 85, 105),
    "reference": (100, 116, 139),
    "reference_content": (100, 116, 139),
    "header": (225, 29, 72),
    "footer": (225, 29, 72),
    "number": (244, 63, 94),
}

LABEL_ZH: dict[str, str] = {
    "inline_formula": "行内公式", "display_formula": "行间公式", "formula_number": "公式编号",
    "doc_title": "文档标题", "paragraph_title": "节标题", "abstract": "摘要",
    "table": "表格", "image": "图片", "chart": "图表", "figure_title": "图注",
    "text": "正文", "header": "页眉", "footer": "页脚", "number": "页码",
    "reference": "参考文献", "reference_content": "文献条目", "footnote": "脚注",
}


def _load_font(size: int) -> ImageFont.ImageFont:
    for p in ("C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/consola.ttf"):
        if pathlib.Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def annotate_layout_page(
    pil_img: Image.Image,
    layout_items: list[dict],
    formula_items: list[dict],
    page_no: int,
    total_pages: int,
) -> tuple[Image.Image, dict]:
    """Draw color-coded PP-DocLayoutV2 boxes and UniMERNet LaTeX labels onto a page copy."""
    base = pil_img.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw_ov = ImageDraw.Draw(overlay)
    draw = ImageDraw.Draw(base)
    w, h = base.size
    f_lbl = _load_font(max(13, int(w * 0.011)))
    f_hdr = _load_font(max(15, int(w * 0.013)))

    latex_by_box: dict[tuple[int, int, int, int], tuple[int, str]] = {}
    for f_idx, fi in enumerate(formula_items, 1):
        bb = fi.get("bbox")
        if bb and len(bb) == 4:
            latex_by_box[tuple(int(round(float(v))) for v in bb)] = (f_idx, str(fi.get("latex", "")).strip())

    counts: Counter = Counter()
    for item in layout_items:
        lbl = str(item.get("label", "text"))
        bb = item.get("bbox")
        if not bb or len(bb) != 4:
            continue
        x1, y1, x2, y2 = [max(0, int(round(float(v)))) for v in bb]
        if x2 <= x1 or y2 <= y1:
            continue
        counts[lbl] += 1
        col = LABEL_COLORS.get(lbl, (71, 85, 105))
        is_f = lbl in ("inline_formula", "display_formula")
        draw_ov.rectangle([x1, y1, x2, y2], fill=(col[0], col[1], col[2], 42 if is_f else 20))
        draw.rectangle([x1, y1, x2, y2], outline=col, width=3 if is_f else 2)
        f_hit = latex_by_box.get((x1, y1, x2, y2))
        if f_hit is not None:
            tag = f"#{f_hit[0]} {LABEL_ZH.get(lbl, lbl)} {float(item.get('score', 0.0)):.2f}"
        else:
            tag = f"{LABEL_ZH.get(lbl, lbl)} {float(item.get('score', 0.0)):.2f}"
        tb = draw.textbbox((0, 0), tag, font=f_lbl)
        tw, th = tb[2] - tb[0] + 8, tb[3] - tb[1] + 4
        ty = max(40, y1 - th)
        tx = min(max(0, x1), max(0, w - tw))
        draw.rectangle([tx, ty, tx + tw, ty + th], fill=col)
        draw.text((tx + 4, ty + 1), tag, fill=(255, 255, 255), font=f_lbl)

    merged = Image.alpha_composite(base, overlay).convert("RGB")
    d2 = ImageDraw.Draw(merged)
    n_in, n_dp = counts.get("inline_formula", 0), counts.get("display_formula", 0)
    hdr = f"PYNQ-Z2 FPGA 纯原生硬件解析 | 第 {page_no}/{total_pages} 页 | 区域 {sum(counts.values())} | 行内公式 {n_in} · 行间公式 {n_dp}"
    d2.rectangle([0, 0, w, 38], fill=(15, 23, 42))
    d2.text((12, 8), hdr, fill=(248, 250, 252), font=f_hdr)
    meta = {
        "page_no": page_no, "layout_total": int(sum(counts.values())),
        "layout_counts": {LABEL_ZH.get(k, k): int(v) for k, v in counts.items()},
        "inline_formulas": int(n_in), "display_formulas": int(n_dp),
        "formulas": [
            {
                "idx": idx,
                "label": str(fi.get("label", "inline_formula")),
                "label_zh": LABEL_ZH.get(str(fi.get("label", "inline_formula")), "公式"),
                "score": round(float(fi.get("score", 0.0)), 3),
                "bbox": [int(round(float(v))) for v in fi.get("bbox", [0, 0, 0, 0])],
                "latex": str(fi.get("latex", "")).strip(),
            }
            for idx, fi in enumerate(formula_items, 1)
        ],
    }
    return merged, meta


def save_annotated_pdf(page_imgs: list[Image.Image], pdf_out: pathlib.Path) -> pathlib.Path:
    """Save a list of annotated RGB PIL pages into a single multi-page PDF."""
    pdf_out.parent.mkdir(parents=True, exist_ok=True)
    if not page_imgs:
        raise ValueError("No annotated pages to save")
    rgb_pages = [im.convert("RGB") for im in page_imgs]
    rgb_pages[0].save(
        str(pdf_out), "PDF", resolution=150.0,
        save_all=True, append_images=rgb_pages[1:],
    )
    return pdf_out


def write_formula_summary_md(
    stem: str,
    pages_meta: list[dict],
    report: dict,
    md_out: pathlib.Path,
) -> pathlib.Path:
    """Write a clean Markdown summary of layout counts, recognized formulas, and FPGA telemetry."""
    md_out.parent.mkdir(parents=True, exist_ok=True)
    fs = report.get("fpga_stats", {})
    tot_in = sum(p["inline_formulas"] for p in pages_meta)
    tot_dp = sum(p["display_formulas"] for p in pages_meta)
    tot_box = sum(p["layout_total"] for p in pages_meta)
    lines = [
        f"# PYNQ-Z2 纯硬件高占空版面检测与公式识别摘要：{stem}",
        "",
        "## 一、硬件运行核心指标",
        "",
        f"1. **输入文档与规模**：`{stem}.pdf`，共 `{len(pages_meta)}` 页，检出 `{tot_box}` 个版面区域，识别 `{tot_in}` 个行内公式与 `{tot_dp}` 个行间公式。",
        f"2. **零 GPU 独立运行**：GPU 显存占用 `0.0 MB`，完全不加载 VLM；核心执行耗时 `{report.get('exec_s', 0):.2f} s`，总墙上耗时 `{report.get('total_wall_s', 0):.2f} s`。",
        f"3. **PYNQ-Z2 硬件加速与占空**：单板常驻 `{fs.get('cma_used_mb', 0):.2f} MB` CMA 共 `{fs.get('params_offloaded_m', 0):.2f} M` 参数，执行 `{fs.get('total_ops', 0)}` 次 PL 矩阵算子，纯板端耗时 `{fs.get('total_board_ms', 0)/1000:.2f} s`，板端硬件占空比 **`{fs.get('board_duty_pct', 0):.1f}%`**，RPC 墙钟占空比 **`{fs.get('wall_duty_pct', 0):.1f}%`**，板墙效率 **`{fs.get('board_wall_eff_pct', 0):.1f}%`**，等效 Q8 带宽 **`{fs.get('equiv_q8_reuse_bw_gbps', 0):.2f} GB/s`**。",
        "",
        "## 二、逐页版面检测与公式识别清单",
        "",
    ]
    for p in pages_meta:
        cnt_str = "，".join(f"{k} {v}" for k, v in sorted(p["layout_counts"].items(), key=lambda kv: -kv[1]))
        lines.append(f"### 第 {p['page_no']} 页")
        lines.append("")
        lines.append(f"1. **版面区域统计**：共 `{p['layout_total']}` 项，分布为 {cnt_str}。")
        if p["formulas"]:
            for idx, f in enumerate(p["formulas"], 1):
                ltx = f["latex"].replace("\n", " ") or "(空)"
                lines.append(f"{idx + 1}. **{f['label_zh']}** 置信度 `{f['score']:.2f}`：`{ltx}`")
        else:
            lines.append("2. 本页未检测到公式区域。")
        lines.append("")
    md_out.write_text("\n".join(lines), encoding="utf-8")
    return md_out
