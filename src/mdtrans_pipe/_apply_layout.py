import json, os, re, sys, glob
from html.parser import HTMLParser


# PowerPoint frequently exposes bullets as private-use glyphs.  Keeping those
# characters makes Obsidian depend on the source presentation's symbol font.
_BULLET_RE = re.compile(r"^[\s\u2022\u2023\u25aa\u25ab\u25b6\u25cf\u25e6\u25fc\uf000-\uf8ff]+")
_PRIVATE_USE_RE = re.compile(r"[\uf000-\uf8ff]")
_SINGLE_IMAGE_MAX_WIDTH = 520
_SINGLE_IMAGE_MAX_HEIGHT = 340
_GRID_CONTENT_WIDTH = 680
_GRID_MAX_HEIGHT = {2: 220, 3: 190, 4: 160, 5: 130, 6: 110}


def clean_text(text):
    """Normalize OCR text without changing Markdown/LaTeX punctuation."""
    text = _PRIVATE_USE_RE.sub("", str(text or ""))
    text = text.replace("\u00a0", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def strip_bullet(text):
    """Return (clean text, nested-bullet hint)."""
    raw = str(text or "").lstrip()
    nested = bool(re.match(r"^[\u25e6\u25aa\u25ab]", raw))
    return clean_text(_BULLET_RE.sub("", raw)), nested


def has_leading_bullet(parts):
    """Inspect source inline parts before private-use glyphs are normalized."""
    if isinstance(parts, str):
        raw = parts
    elif isinstance(parts, list):
        raw = "".join(
            part if isinstance(part, str) else str(part.get("content", ""))
            for part in parts if isinstance(part, (str, dict))
        )
    else:
        raw = ""
    return bool(_BULLET_RE.match(raw.lstrip()))

def inline_content_text(parts, inline_math=True):
    """把 JSON 中的 inline content 扁平化为 Markdown 文本。"""
    if not parts:
        return ""
    if isinstance(parts, str):
        return parts

    out = []
    for c in parts:
        if isinstance(c, str):
            out.append(c)
            continue
        if not isinstance(c, dict):
            out.append(str(c))
            continue

        ct = c.get("type", "text")
        txt = c.get("content", "")
        if ct == "equation_inline":
            out.append(f"${txt}$" if inline_math else txt)
        else:
            out.append(txt)
    return clean_text("".join(out))

def render_algorithm_block(content):
    """把 algorithm item 渲染成纯 Markdown 行文本，保留换行、公式渲染和空格缩进。"""
    if not isinstance(content, dict):
        return ""

    caption = inline_content_text(content.get("algorithm_caption", []))
    raw = inline_content_text(content.get("algorithm_content", []), inline_math=True)
    if not raw.strip():
        return f"**{caption}**" if caption else ""

    raw_lines = [re.sub(r"[ \t]+", " ", l).strip() for l in raw.splitlines()]
    raw_lines = [l for l in raw_lines if l]

    # 分离行号前缀和内容，并计算缩进层级
    indent = 0
    processed = []
    control_pattern = re.compile(r'^\d+\s+(if|foreach|for|while)\b')
    end_pattern = re.compile(r'^\d+\s+end\b')
    else_pattern = re.compile(r'^\d+\s+else\b')

    for line in raw_lines:
        m_num = re.match(r'^(\d+)\s+(.*)', line)
        if not m_num:
            processed.append(line)
            continue
        num, rest = m_num.group(1), m_num.group(2)

        # else 先退一级再进一级（net 不变），end 退一级
        if end_pattern.match(line):
            indent = max(0, indent - 1)
        elif else_pattern.match(line):
            indent = max(0, indent - 1)

        prefix = "    " * indent
        new_line = f"{num} {prefix}{rest}"

        # 新开的控制块缩进+1
        if control_pattern.match(line):
            indent += 1
        elif end_pattern.match(line):
            pass  # 已处理
        elif else_pattern.match(line):
            indent += 1  # else 本身是上一级的结束，新块的开始

        processed.append(new_line)

    parts = []
    if caption:
        parts.append(f"**{caption}**")
    parts.append("  \n".join(processed))
    return "\n\n".join(parts)


class _HTMLTableParser(HTMLParser):
    """Extract table cells without carrying raw HTML into Obsidian Markdown."""

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.rows = []
        self._row = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        tag = tag.lower()
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th") and self._row is not None:
            attributes = dict(attrs)
            try:
                colspan = max(1, int(attributes.get("colspan", 1)))
            except (TypeError, ValueError):
                colspan = 1
            try:
                rowspan = max(1, int(attributes.get("rowspan", 1)))
            except (TypeError, ValueError):
                rowspan = 1
            self._cell = {
                "parts": [], "colspan": colspan, "rowspan": rowspan,
            }
        elif tag == "br" and self._cell is not None:
            self._cell["parts"].append(" ")

    def handle_data(self, data):
        if self._cell is not None:
            self._cell["parts"].append(data)

    def handle_endtag(self, tag):
        tag = tag.lower()
        if tag in ("td", "th") and self._cell is not None:
            text = clean_text("".join(self._cell["parts"]))
            self._row.append((text, self._cell["colspan"], self._cell["rowspan"]))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if self._row:
                self.rows.append(self._row)
            self._row = None


def _markdown_table_cell(text):
    """Normalize a table cell while preserving Markdown and inline math."""
    text = clean_text(text)
    text = re.sub(
        r"^γ\s*(\d+)\s*Error$",
        lambda match: f"$\\gamma^{{{match.group(1)}}}$ Error",
        text,
        flags=re.I,
    )
    return text.replace("|", "\\|")


def render_markdown_table(html):
    """Convert a MinerU HTML table into a rectangular Markdown table."""
    if not isinstance(html, str) or not html.strip():
        return ""
    parser = _HTMLTableParser()
    try:
        parser.feed(html)
        parser.close()
    except (ValueError, TypeError):
        return ""
    if not parser.rows:
        return ""

    rows = []
    active_rowspans = {}
    for source_row in parser.rows:
        row = []
        next_rowspans = {}
        column = 0

        def append_active_cells():
            nonlocal column
            while column in active_rowspans:
                remaining, text = active_rowspans[column]
                row.append(text)
                if remaining > 1:
                    next_rowspans[column] = (remaining - 1, text)
                column += 1

        for text, colspan, rowspan in source_row:
            append_active_cells()
            for offset in range(colspan):
                cell_text = text if offset == 0 else ""
                row.append(cell_text)
                if rowspan > 1:
                    next_rowspans[column] = (rowspan - 1, cell_text)
                column += 1
        append_active_cells()
        for occupied_column in sorted(active_rowspans):
            if occupied_column < column:
                continue
            while column < occupied_column:
                row.append("")
                column += 1
            remaining, text = active_rowspans[occupied_column]
            row.append(text)
            if remaining > 1:
                next_rowspans[occupied_column] = (remaining - 1, text)
            column += 1
        rows.append(row)
        active_rowspans = next_rowspans

    column_count = max(len(row) for row in rows)
    if column_count == 0:
        return ""
    rows = [row + [""] * (column_count - len(row)) for row in rows]
    escaped = [[_markdown_table_cell(cell) for cell in row] for row in rows]
    lines = [
        "| " + " | ".join(escaped[0]) + " |",
        "| " + " | ".join(["---"] * column_count) + " |",
    ]
    lines.extend("| " + " | ".join(row) + " |" for row in escaped[1:])
    return "\n".join(lines)


def render_table_block(content):
    """Render table caption, data, and footnote with minimal HTML."""
    if not isinstance(content, dict):
        return ""
    blocks = []
    caption = inline_content_text(content.get("table_caption", []))
    caption = re.sub(r"(\$[^$]+\$)(?=[A-Za-z0-9])", r"\1 ", caption)
    if caption:
        blocks.append(f"*{caption}*")

    table = render_markdown_table(content.get("html", ""))
    if table:
        blocks.append(table)
    else:
        source = content.get("image_source", {}).get("path", "")
        filename = str(source).replace("\\", "/").split("/")[-1]
        if filename:
            blocks.append(f"![表格](images/{filename})")

    footnote = inline_content_text(content.get("table_footnote", []))
    if footnote:
        blocks.append(footnote)
    return "\n\n".join(blocks)

def infer_title_level(title_text, raw_level=1):
    """根据标题文本推断 Markdown 层级。"""
    text = re.sub(r"\s+", " ", title_text).strip()
    if not text:
        return max(1, raw_level)

    if re.match(r"^[IVXLCDM]+\.\s+", text):
        return 2
    if text.isupper():
        return 2
    if re.match(r"^[A-Z]\.\s+", text):
        return 3
    if re.match(r"^\d+[\.\)]\s*", text):
        return 3
    return max(2, raw_level + 1)

def detect_chunk_name(chunk_dir):
    """从 chunk 目录名提取 chunk 名称，如 chunk_0012_0015"""
    basename = os.path.basename(os.path.normpath(chunk_dir))
    return basename

def find_json(chunk_dir, chunk_name):
    """优先找 content_list_v2.json，否则回退到 content_list.json"""
    for name in [f"{chunk_name}_content_list_v2.json", f"{chunk_name}_content_list.json"]:
        path = os.path.join(chunk_dir, name)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"No content_list JSON found in {chunk_dir}")

def x_overlap(a, b):
    return max(0, min(a["x"] + a["w"], b["x"] + b["w"]) - max(a["x"], b["x"]))

def split_caption_parts(caption):
    """Split image-local labels from a shared figure caption.

    MinerU commonly attaches a shared caption to the last image, for example
    ``(d) Probability Map Fig. 2: ...``.  Only the text before the figure label
    belongs to that image; everything from ``Fig/Figure`` onwards is the shared
    caption.  Parenthesized references inside the shared caption must stay there.
    """
    if not caption:
        return [], ""
    caption = re.sub(r"\s+", " ", caption).strip()

    figure_match = re.search(
        r"\b(?:Fig(?:ure)?s?)\.?\s*\d+(?:\s*[-–—]\s*\d+)?\s*[:.]\s*",
        caption,
        flags=re.I,
    )
    if figure_match:
        local_text = caption[:figure_match.start()].strip(" ,;")
        figure_desc = caption[figure_match.start():].strip(" ,;")
    else:
        local_text = caption
        figure_desc = ""

    if not local_text:
        return [], figure_desc

    pattern = r"\([a-z]\)\s*.*?(?=(?:\s+\([a-z]\)\s)|$)"
    if re.match(r"^\([a-z]\)", local_text, flags=re.I):
        parts = [
            re.sub(r"\s+", " ", match.group(0)).strip()
            for match in re.finditer(pattern, local_text, flags=re.I)
        ]
        parts = [part for part in parts if part]
    else:
        parts = [local_text]
    return parts, figure_desc

def item_text(item, content_left=0, title_level=None):
    """从 non-image 元素提取文本内容"""
    t = item["type"]
    content = item.get("content", "")

    if t in ("page_header", "page_footer", "page_number"):
        return ""

    if t == "title":
        if isinstance(content, dict):
            title_text = inline_content_text(content.get("title_content", []))
            if not title_text:
                return ""
            level = title_level or infer_title_level(title_text, content.get("level", 1))
            return f'{"#" * level} {title_text}'
        return ""

    if t == "equation_interline":
        if isinstance(content, dict):
            mc = content.get("math_content", str(content))
        else:
            mc = str(content)
        return f"$$\n{mc}\n$$"

    if t == "table":
        if isinstance(content, dict):
            return render_table_block(content)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "".join([str(c) if isinstance(c, str) else c.get("content", "") for c in content])
        return ""

    if t == "list":
        if not isinstance(content, dict):
            return ""
        list_type = content.get("list_type", "")
        items = content.get("list_items", [])
        cleaned_items = []
        for li in items:
            if not isinstance(li, dict):
                continue
            raw_text = inline_content_text(li.get("item_content", []))
            text, nested_marker = strip_bullet(raw_text)
            if not text:
                continue
            cleaned_items.append((text, nested_marker))

        if not cleaned_items:
            return ""

        # MinerU occasionally loses only the first numeral in an ordered list.
        numbered_tail = sum(bool(re.match(r"^\d+[\.\)]\s*", text))
                            for text, _ in cleaned_items[1:])
        restore_order = (
            len(cleaned_items) >= 2
            and re.match(r"^2[\.\)]\s*", cleaned_items[1][0])
            and numbered_tail >= max(1, len(cleaned_items) - 2)
        )

        block_indent = 1 if item.get("bbox", [content_left])[0] - content_left >= 28 else 0
        lines = []
        for index, (text, nested_marker) in enumerate(cleaned_items, start=1):
            depth = max(block_indent, 1 if nested_marker else 0)
            indent = "    " * depth
            if list_type == "reference_list":
                lines.append(f"{indent}{text}")
            elif restore_order:
                body = re.sub(r"^\d+[\.\)]\s*", "", text)
                lines.append(f"{indent}{index}. {body}")
            else:
                lines.append(f"{indent}- {text}")
        return "\n".join(lines)

    if t == "algorithm":
        return render_algorithm_block(content)

    if t == "page_footnote":
        if isinstance(content, dict):
            return inline_content_text(content.get("page_footnote_content", []))
        return ""

    if isinstance(content, list):
        return inline_content_text(content)

    if isinstance(content, dict):
        if "paragraph_content" in content:
            paragraph_parts = content["paragraph_content"]
            source_had_bullet = has_leading_bullet(paragraph_parts)
            raw_text = inline_content_text(paragraph_parts)
            text, nested_marker = strip_bullet(raw_text)
            if not text:
                return ""
            if source_had_bullet:
                block_indent = 1 if item.get("bbox", [content_left])[0] - content_left >= 28 else 0
                depth = max(block_indent, 1 if nested_marker else 0)
                return f'{"    " * depth}- {text}'
            return text
        for key in (
            "page_header_content",
            "page_footer_content",
            "page_number_content",
            "title_content",
            "page_footnote_content",
        ):
            if key in content:
                return inline_content_text(content[key])
        return ""

    return str(content) if content else ""

def _markdown_escape(text):
    return clean_text(text).replace("|", "\\|").replace("]", "\\]")


def image_markdown(img, width_hint=None, escape_width_pipe=False):
    """Render an Obsidian-compatible image without HTML."""
    # Long captions (especially citations containing ``]``) make Obsidian's
    # Markdown-table parser treat the image syntax as literal text.  Captions are
    # rendered separately, so the alt field only carries a short subfigure label.
    caption = clean_text(img.get("caption", ""))
    label_match = re.match(r"^\([a-z]\)", caption, flags=re.I)
    alt = label_match.group(0) if label_match else "插图"
    if width_hint:
        separator = "\\|" if escape_width_pipe else "|"
        alt = f"{alt}{separator}{width_hint}"
    return f"![{alt}](images/{img['file']})"


def image_aspect_ratio(img):
    """Return a safe aspect ratio from the JSON bounding box."""
    return max(0.05, img["w"] / max(1, img["h"]))


def single_image_width(img):
    """Keep standalone images legible without letting them dominate an A4 page."""
    aspect = image_aspect_ratio(img)
    natural_width = round(img["w"] * 0.72)
    height_limited_width = round(_SINGLE_IMAGE_MAX_HEIGHT * aspect)
    return max(48, min(natural_width, _SINGLE_IMAGE_MAX_WIDTH, height_limited_width))


def grid_image_widths(row):
    """Choose widths that give every image in a Markdown-table row equal height."""
    count = len(row)
    if count <= 1:
        return [single_image_width(row[0])] if row else []

    aspects = [image_aspect_ratio(img) for img in row]
    max_height = _GRID_MAX_HEIGHT.get(count, _GRID_MAX_HEIGHT[4])
    horizontal_padding = 16 * count
    available_width = max(120, _GRID_CONTENT_WIDTH - horizontal_padding)
    per_cell_width = available_width / count
    target_height = min(
        max_height,
        available_width / max(0.05, sum(aspects)),
        per_cell_width / max(aspects),
    )
    return [max(48, round(aspect * target_height)) for aspect in aspects]


def render_markdown_image_row(row, max_columns=None):
    """Render one visual row; tables are the most stable HTML-free grid in Obsidian."""
    if not row:
        return []
    if max_columns is None:
        # Six-frame experiment strips are common in papers and should stay on
        # one line.  Longer icon sequences retain the more readable 4-column
        # wrapping instead of producing a very wide row plus a single orphan.
        max_columns = len(row) if 5 <= len(row) <= 6 else min(4, len(row))
    rendered = []
    for start in range(0, len(row), max_columns):
        chunk = row[start:start + max_columns]
        if len(chunk) == 1:
            img = chunk[0]
            width = single_image_width(img)
            block = [image_markdown(img, width)]
            if img.get("caption"):
                block.append(f"*{clean_text(img['caption'])}*")
            rendered.append("\n\n".join(block))
            continue

        widths = grid_image_widths(chunk)
        image_cells = [
            image_markdown(img, width, escape_width_pipe=True)
            for img, width in zip(chunk, widths)
        ]
        lines = [
            "| " + " | ".join(image_cells) + " |",
            "| " + " | ".join([":---:"] * len(chunk)) + " |",
        ]
        if any(img.get("caption") for img in chunk):
            captions = [f"*{_markdown_escape(img.get('caption', ''))}*" if img.get("caption") else "" for img in chunk]
            lines.append("| " + " | ".join(captions) + " |")
        rendered.append("\n".join(lines))
    return rendered

def render_caption_row(cells, page_left, italic=False):
    """用 Markdown 输出说明文字，避免 LaTeX 在 HTML 中失效。"""
    texts = []
    for cell in cells:
        text = cell.get("text", "").strip()
        if text:
            texts.append(text)
    if not texts:
        return ""

    if len(texts) == 1:
        return f"*{texts[0]}*" if italic else texts[0]

    row = "| " + " | ".join([f"*{t}*" if italic else t for t in texts]) + " |"
    sep = "| " + " | ".join(["---"] * len(texts)) + " |"
    return "\n".join([row, sep])

def collect_row_descriptions(rows):
    before = {ri: [] for ri in range(len(rows))}
    after = {ri: [] for ri in range(len(rows))}
    for ri, row in enumerate(rows):
        for ii, img in enumerate(row):
            _, desc = split_caption_parts(img.get("caption", ""))
            if not desc:
                continue
            if ii == 0:
                before[ri].append(desc)
            else:
                after[ri].append(desc)
    return before, after

def build_columns(rows):
    """先按垂直对齐关系建立列"""
    nodes = []
    for ri, row in enumerate(rows):
        for ii, img in enumerate(row):
            nodes.append({"id": len(nodes), "row": ri, "idx": ii, "img": img})

    parent = list(range(len(nodes)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    by_row = {}
    for node in nodes:
        by_row.setdefault(node["row"], []).append(node)

    row_indices = sorted(by_row)
    for r0, r1 in zip(row_indices, row_indices[1:]):
        prev_nodes = by_row[r0]
        cur_nodes = by_row[r1]
        prev_bottom = max(n["img"]["y"] + n["img"]["h"] for n in prev_nodes)
        cur_top = min(n["img"]["y"] for n in cur_nodes)
        if cur_top - prev_bottom > 80:
            continue
        for a in prev_nodes:
            for b in cur_nodes:
                overlap = x_overlap(a["img"], b["img"])
                if overlap <= 0:
                    continue
                min_w = min(a["img"]["w"], b["img"]["w"])
                if overlap >= max(20, int(min_w * 0.5)):
                    union(a["id"], b["id"])

    columns = {}
    for node in nodes:
        root = find(node["id"])
        columns.setdefault(root, []).append(node)

    cols = []
    for comp in columns.values():
        imgs = [n["img"] for n in comp]
        rows_present = tuple(sorted({n["row"] for n in comp}))
        cols.append({
            "rows_present": rows_present,
            "x": min(img["x"] for img in imgs),
            "right": max(img["x"] + img["w"] for img in imgs),
            "nodes": comp,
        })

    cols.sort(key=lambda c: c["x"])
    return cols

def build_sections(rows):
    """把具有相同 rows_present 的相邻列合成一个版面 section"""
    cols = build_columns(rows)
    sections = []
    for col in cols:
        if not sections or sections[-1]["rows_present"] != col["rows_present"]:
            sections.append({
                "rows_present": col["rows_present"],
                "x": col["x"],
                "right": col["right"],
                "nodes": list(col["nodes"]),
            })
        else:
            sections[-1]["right"] = max(sections[-1]["right"], col["right"])
            sections[-1]["nodes"].extend(col["nodes"])
    return sections

def best_slot_counts(img_counts, label_count):
    """为一个 section 的各行分配 caption 槽位数。
    约束：每行槽位数不超过图片数，且自上而下不递减。"""
    if label_count == 0:
        return [0] * len(img_counts)

    best_counts = None
    best_cost = None

    def dfs(i, prev_count, remaining, chosen, cost):
        nonlocal best_counts, best_cost
        if i == len(img_counts):
            if remaining == 0 and (best_cost is None or cost < best_cost):
                best_counts = list(chosen)
                best_cost = cost
            return

        max_rest = sum(img_counts[i + 1:])
        for cur in range(prev_count, img_counts[i] + 1):
            rest = remaining - cur
            if rest < 0 or rest > max_rest:
                continue
            # 优先把 caption 放在更靠下的行；同层再比较槽位利用率
            row_penalty = (len(img_counts) - 1 - i) * 100
            dfs(i + 1, cur, rest, chosen + [cur], cost + cur * row_penalty + (img_counts[i] - cur) ** 2)

    dfs(0, 0, label_count, [], 0)
    return best_counts

def split_row_into_slots(imgs, slot_count):
    """把一行图片按顺序切成若干连续槽位"""
    if slot_count <= 0:
        return []
    if slot_count == 1:
        return [imgs]
    if slot_count >= len(imgs):
        return [[img] for img in imgs]

    slots = []
    n = len(imgs)
    for i in range(slot_count):
        start = (i * n) // slot_count
        end = ((i + 1) * n) // slot_count
        slots.append(imgs[start:end])
    return [slot for slot in slots if slot]

def build_caption_cells(rows):
    """保留 caption 的来源行/列关系，再决定是否向上回填。"""
    cells_by_row = {ri: [] for ri in range(len(rows))}
    sections = build_sections(rows)

    for section in sections:
        block_rows = []
        for ri in section["rows_present"]:
            imgs = [n["img"] for n in section["nodes"] if n["row"] == ri]
            imgs.sort(key=lambda img: img["x"])
            parts_with_src = []
            for ii, img in enumerate(imgs):
                parts, _ = split_caption_parts(img.get("caption", ""))
                for part_text in parts:
                    parts_with_src.append((part_text, ii, img["x"], img["w"]))
            block_rows.append({"row": ri, "imgs": imgs, "parts_with_src": parts_with_src})

        # 通用规则：
        # 如果一个 section 只有最后一行带 caption，且 caption 数量恰好等于总行数，
        # 则把这些 caption 解释为“按行分组标题”，依次挂到每一整行下方。
        labeled_rows = [r for r in block_rows if r["parts_with_src"]]
        if (
            len(block_rows) >= 2
            and len(labeled_rows) == 1
            and labeled_rows[0] is block_rows[-1]
        ):
            row_level_parts = [text for text, _, _, _ in block_rows[-1]["parts_with_src"]]
            if len(row_level_parts) == len(block_rows):
                for info, text in zip(block_rows, row_level_parts):
                    imgs = info["imgs"]
                    x0 = imgs[0]["x"]
                    x1 = imgs[-1]["x"] + imgs[-1]["w"]
                    cells_by_row[info["row"]].append({
                        "x": x0,
                        "w": x1 - x0,
                        "text": text,
                    })
                continue

        for bi, info in enumerate(block_rows):
            parts_with_src = list(info["parts_with_src"])
            imgs = info["imgs"]
            if not parts_with_src:
                continue

            later_labeled = any(block_rows[j]["parts_with_src"] for j in range(bi + 1, len(block_rows)))
            if later_labeled and len(parts_with_src) <= len(imgs):
                spill_needed = len(parts_with_src)
            else:
                spill_needed = max(0, len(parts_with_src) - len(imgs))

            if spill_needed > 0:
                for pj in range(bi - 1, -1, -1):
                    prev = block_rows[pj]
                    if cells_by_row[prev["row"]]:
                        continue
                    recv_imgs = prev["imgs"]
                    take = min(spill_needed, len(recv_imgs), len(parts_with_src))
                    if take <= 0:
                        continue

                    recv_parts = [parts_with_src.pop(0) for _ in range(take)]
                    spill_needed -= take
                    for text, _, src_x, src_w in recv_parts:
                        matching = [ri for ri, rimg in enumerate(recv_imgs)
                                    if x_overlap({"x": src_x, "w": src_w}, rimg) > 0]
                        if matching:
                            x0 = recv_imgs[matching[0]]["x"]
                            x1 = recv_imgs[matching[-1]]["x"] + recv_imgs[matching[-1]]["w"]
                        else:
                            x0 = recv_imgs[0]["x"]
                            x1 = recv_imgs[-1]["x"] + recv_imgs[-1]["w"]
                        cells_by_row[prev["row"]].append({
                            "x": x0,
                            "w": x1 - x0,
                            "text": text,
                        })
                    if spill_needed <= 0:
                        break

            by_src = {}
            for text, src_idx, _, _ in parts_with_src:
                by_src.setdefault(src_idx, []).append(text)

            for src_idx, texts in by_src.items():
                if src_idx >= len(imgs):
                    continue
                img = imgs[src_idx]
                cells_by_row[info["row"]].append({
                    "x": img["x"],
                    "w": img["w"],
                    "text": "  ".join(texts),
                })

    for row_cells in cells_by_row.values():
        row_cells.sort(key=lambda c: c["x"])
    return cells_by_row

def group_row_images(imgs):
    """按垂直重叠分组为视觉行，兼容顶对齐、居中和底对齐图片。"""
    if not imgs:
        return []
    s = sorted(imgs, key=lambda i: (i["y"], i["x"]))
    rows = []
    for img in s:
        best_row = None
        best_overlap = 0
        for row in rows:
            top = min(i["y"] for i in row)
            bottom = max(i["y"] + i["h"] for i in row)
            overlap = max(0, min(bottom, img["y"] + img["h"]) - max(top, img["y"]))
            ratio = overlap / max(1, min(bottom - top, img["h"]))
            if ratio >= 0.30 and ratio > best_overlap:
                best_row, best_overlap = row, ratio
        if best_row is None:
            rows.append([img])
        else:
            best_row.append(img)
    for r in rows:
        r.sort(key=lambda i: i["x"])
    rows.sort(key=lambda r: min(i["y"] for i in r))
    return rows

def build_caption_cells_grouped(rows, overlays):
    """按图组边界分批理解版面，避免相邻图组串 caption。"""
    cells_by_row = {ri: [] for ri in range(len(rows))}
    if not rows:
        return cells_by_row

    groups = []
    start = 0
    for i in range(len(rows) - 1):
        cur_bottom = max(img["y"] + img["h"] for img in rows[i])
        next_top = min(img["y"] for img in rows[i + 1])
        has_overlay_between = any(cur_bottom <= ov["y"] <= next_top for ov in overlays)
        if has_overlay_between or next_top - cur_bottom > 80:
            groups.append((start, i + 1))
            start = i + 1
    groups.append((start, len(rows)))

    for start, end in groups:
        local_rows = rows[start:end]
        local_cells = build_caption_cells(local_rows)
        for local_idx, cells in local_cells.items():
            cells_by_row[start + local_idx].extend(cells)

    for row_cells in cells_by_row.values():
        row_cells.sort(key=lambda c: c["x"])
    return cells_by_row

def render_image_block(block_items):
    """Render image rows while keeping sublabels and shared figure captions distinct."""
    real = [
        it for it in block_items
        if it.get("file")
        and not (it["w"] < 70 and it["h"] < 70 and not it.get("caption"))
    ]
    if not real:
        return []

    rows = group_row_images(real)
    lines = []
    for row in rows:
        display_row = []
        descriptions = []
        for image in row:
            subcaptions, description = split_caption_parts(image.get("caption", ""))
            display_row.append({**image, "caption": " ".join(subcaptions)})
            if description and description not in descriptions:
                descriptions.append(description)

        lines.extend(render_markdown_image_row(display_row))
        lines.extend(f"*{clean_text(description)}*" for description in descriptions)

    return lines

def _attach_short_image_labels(page_items):
    """Turn a short label directly above an image into its caption.

    This recovers common PowerPoint card grids (label + image) before the
    normal Markdown flow would split every card into a separate block.
    """
    result = []
    index = 0
    while index < len(page_items):
        item = page_items[index]
        if index + 1 < len(page_items) and item.get("type") == "paragraph":
            nxt = page_items[index + 1]
            label = item_text(item)
            if nxt.get("type") == "image" and 0 < len(label) <= 40 and not label.startswith("-"):
                a, b = item.get("bbox", [0, 0, 0, 0]), nxt.get("bbox", [0, 0, 0, 0])
                overlap = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                if overlap >= min(a[2] - a[0], b[2] - b[0]) * 0.25 and 0 <= b[1] - a[3] <= 100:
                    if not nxt.get("caption"):
                        nxt["caption"] = clean_text(label)
                    result.append(nxt)
                    index += 2
                    continue
        result.append(item)
        index += 1
    return result


def render_page(page_items, page_index=None):
    """按 JSON 顺序渲染，连续图片段单独理解为独立图组。"""
    lines = []
    image_block = []

    def flush_image_block():
        nonlocal image_block
        if image_block:
            lines.extend(render_image_block(image_block))
            image_block = []

    body_items = [item for item in page_items
                  if item.get("type") not in ("page_header", "page_footer", "page_number")]
    left_candidates = [item.get("bbox", [0])[0] for item in body_items
                       if item.get("type") not in ("title", "image") and item.get("bbox")]
    content_left = min(left_candidates, default=0)
    body_items = _attach_short_image_labels(body_items)
    first_title = True

    for item in body_items:
        if item["type"] == "image":
            image_block.append(item)
            continue
        flush_image_block()
        title_level = None
        if item.get("type") == "title" and first_title:
            title_level = 1 if page_index == 0 else 2
            first_title = False
        text = item_text(item, content_left=content_left, title_level=title_level)
        if text.strip():
            lines.append(text)

    flush_image_block()
    return "\n\n".join([l for l in lines if l.strip()]) if lines else ""


def add_page_marker(rendered, page_number):
    """Append a visible source-page marker with a blank line before the rule."""
    marker = f"P{page_number}"
    return f"{rendered.rstrip()}\n\n{marker}" if rendered.strip() else marker

def extract_image_data(data):
    """给每个 image 元素追加提取后的字段"""
    for page_data in data:
        for it in page_data:
            if it["type"] != "image":
                continue
            b = it["bbox"]
            path = it.get("content", {}).get("image_source", {}).get("path", "")
            caps = []
            for c in it["content"].get("image_caption", []):
                ct = c.get("type")
                txt = c.get("content", "")
                if ct == "equation_inline":
                    caps.append(f"${txt}$")
                elif ct == "text":
                    caps.append(txt)
            it["file"] = path.replace("\\", "/").split("/")[-1]
            it["w"] = b[2]-b[0]
            it["h"] = b[3]-b[1]
            it["x"] = b[0]
            it["y"] = b[1]
            it["caption"] = " ".join(caps).strip()

def process_chunk(chunk_dir):
    """处理一个 chunk 目录：读取 JSON，重建版面，写回最终 Markdown。"""
    hybrid_dir = os.path.join(chunk_dir, "hybrid_auto")
    if not os.path.isdir(hybrid_dir):
        print(f"未找到 hybrid_auto 目录: {hybrid_dir}")
        return

    chunk_name = detect_chunk_name(chunk_dir)
    json_path = find_json(hybrid_dir, chunk_name)
    out_path = os.path.join(hybrid_dir, f"{chunk_name}.md")

    print(f"Chunk: {chunk_name}")
    print(f"  JSON: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    extract_image_data(data)

    rendered_pages = []
    for pi, page in enumerate(data):
        rendered = render_page(page, page_index=pi)
        rendered_pages.append(add_page_marker(rendered, pi + 1))
        print(f"  Page {pi}: {len(page)} items → {len(rendered.split(chr(10)))} lines")

    output = "\n\n---\n\n".join(rendered_pages)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(output)
    print(f"  Output: {out_path}\n")


if __name__ == "__main__":
    base_dir = os.path.join(
        os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            )
        ),
        "source_material",
    )

    # 接受命令行参数指定 chunk 目录，否则自动扫描所有 chunk_* 目录
    if len(sys.argv) > 1:
        targets = sys.argv[1:]
        # 允许相对路径：chunk_0000_0003 → 完整路径
        targets = [t if os.path.isabs(t) else os.path.join(base_dir, t) for t in targets]
    else:
        targets = sorted(glob.glob(os.path.join(base_dir, "chunk_*")))
        targets = [t for t in targets if os.path.isdir(t) and not t.endswith("_backup")]

    if not targets:
        print("未找到任何 chunk 目录")
        sys.exit(1)

    print(f"共 {len(targets)} 个 chunk 待处理\n")
    for target in targets:
        process_chunk(target)
    print("全部完成。")
