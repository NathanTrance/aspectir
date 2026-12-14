import copy, sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.oxml.ns import qn
from lxml import etree

SRC, OUT, FIG = sys.argv[1], sys.argv[2], sys.argv[3]

NAVY = RGBColor(0x00, 0x37, 0x6F)
HDR = RGBColor(0x1F, 0x38, 0x64)
ROW = RGBColor(0xF2, 0xF5, 0xFA)
INK = RGBColor(0x22, 0x22, 0x22)
QUIET = RGBColor(0x5F, 0x67, 0x73)
RED = RGBColor(0xC0, 0x00, 0x00)
GREY = RGBColor(0xA6, 0xAE, 0xB8)
DARK = RGBColor(0x40, 0x40, 0x40)
GOOD = RGBColor(0xE2, 0xEF, 0xDA)
BAD = RGBColor(0xFC, 0xE4, 0xE4)
TINT = RGBColor(0xE8, 0xEE, 0xF6)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

prs = Presentation(SRC)
slides = list(prs.slides)
layout = slides[1].slide_layout                      # "Section Header": navy title band + body
sldnum_xml = None
for sh in slides[1].shapes:
    if sh.is_placeholder and sh.placeholder_format.idx == 12:
        sldnum_xml = copy.deepcopy(sh._element)

# ---- title slide (keep template art, swap words) ----
def set_runs(shape, lines):
    tf = shape.text_frame
    paras = tf.paragraphs
    for p, text in zip(paras, lines):
        runs = p.runs
        runs[0].text = text
        for r in runs[1:]:
            r._r.getparent().remove(r._r)
    for p in paras[len(lines):]:
        p._p.getparent().remove(p._p)

t1, t2 = [sh for sh in slides[0].shapes if sh.has_text_frame and sh.text_frame.text.strip()][:2]
set_runs(t1, ["Aspect–sentiment opinion retrieval"])
set_runs(t2, ["Progress report — Web Mining", "Nhat Hong Tran"])
slides[0].notes_slide.notes_text_frame.text = (
    "Em chào thầy và các bạn. Hôm nay em báo cáo tiến độ đồ án Web Mining: truy hồi câu review theo ràng buộc "
    "khía cạnh – cảm xúc, ví dụ \"đồ ăn ngon nhưng phục vụ kém\". Em sẽ trình bày bài toán, benchmark, hệ thống, "
    "kết quả chính, giới hạn và việc còn lại.")

# ---- contents slide ----
body = [sh for sh in slides[1].shapes if sh.is_placeholder and sh.placeholder_format.idx == 13][0]
items = ["Problem and research questions", "Benchmark and system", "Results",
         "Honest limits", "Progress and next steps"]
tf = body.text_frame
for p, text in zip(tf.paragraphs, items):
    p.runs[0].text = text
    for r in p.runs[1:]:
        r._r.getparent().remove(r._r)
for text in items[len(tf.paragraphs):]:
    np_ = copy.deepcopy(tf.paragraphs[-1]._p)
    tf._txBody.append(np_)
    tf.paragraphs[-1].runs[0].text = text
slides[1].notes_slide.notes_text_frame.text = (
    "Bố cục: bài toán và câu hỏi nghiên cứu, benchmark và hệ thống, kết quả, giới hạn trung thực, rồi tiến độ và hướng tiếp theo.")

# ---- delete every other template slide except title, contents, thank-you ----
keep = {0, 1, 17}
sldIdLst = prs.slides._sldIdLst
for i, sldId in enumerate(list(sldIdLst)):
    if i not in keep:
        prs.part.drop_rel(sldId.rId)
        sldIdLst.remove(sldId)
thanks_id = list(sldIdLst)[-1]

# ---------------- helpers ----------------
def new_slide(title, notes):
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    if sldnum_xml is not None:
        s.shapes._spTree.append(copy.deepcopy(sldnum_xml))
    s.notes_slide.notes_text_frame.text = notes
    return s

def body_ph(s):
    return [sh for sh in s.placeholders if sh.placeholder_format.idx == 13][0]

def drop_body(s):
    ph = body_ph(s)
    ph._element.getparent().remove(ph._element)

def bullets(s, items, x=None, y=None, w=None, h=None, size=18):
    ph = body_ph(s)
    if x is not None:
        ph.left, ph.top, ph.width, ph.height = Inches(x), Inches(y), Inches(w), Inches(h)
    tf = ph.text_frame
    tf.word_wrap = True
    first = True
    for it in items:
        lvl = 0
        if isinstance(it, tuple):
            it, lvl = it
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.level = lvl
        parts = it.split("**")
        for k, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size = Pt(size if lvl == 0 else size - 2)
            r.font.bold = (k % 2 == 1)
            r.font.color.rgb = INK
        p.space_after = Pt(6)
    return ph

def text(s, x, y, w, h, runs, size=16, color=INK, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, italic=False):
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    lines = runs if isinstance(runs, list) else [runs]
    for i, line in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        parts = line.split("**")
        for k, part in enumerate(parts):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size = Pt(size)
            r.font.bold = bold or (k % 2 == 1)
            r.font.italic = italic
            r.font.color.rgb = color
    return tb

def box(s, x, y, w, h, fill=None, line=GREY, radius=True, lw=1.25):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                             Inches(x), Inches(y), Inches(w), Inches(h))
    if radius:
        shp.adjustments[0] = 0.08
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(lw)
    shp.shadow.inherit = False
    shp.text_frame.text = ""
    return shp

def label_box(s, x, y, w, h, name, lines, fill=None, line=GREY, lw=1.25, name_size=15, size=13):
    shp = box(s, x, y, w, h, fill=fill, line=line, lw=lw)
    tf = shp.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = tf.margin_right = Inches(0.08)
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = name; r.font.size = Pt(name_size); r.font.bold = True; r.font.color.rgb = INK
    for ln in lines:
        p = tf.add_paragraph(); p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.color.rgb = QUIET
    return shp

def arrow(s, pts, color=DARK):
    """polyline of straight connectors; arrowhead on the last segment"""
    for i in range(len(pts) - 1):
        (x1, y1), (x2, y2) = pts[i], pts[i + 1]
        c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
        c.line.color.rgb = color
        c.line.width = Pt(1.5)
        if i == len(pts) - 2:
            ln = c.line._get_or_add_ln()
            te = etree.SubElement(ln, qn("a:tailEnd"))
            te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")

def table(s, x, y, w, rows, colw, size=14, tints=None, bold_rows=()):
    nr, nc = len(rows), len(rows[0])
    gf = s.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(0.4 * nr))
    tbl = gf.table
    for j, cw in enumerate(colw):
        tbl.columns[j].width = Inches(cw)
    tints = tints or {}
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(0.4)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.margin_top = cell.margin_bottom = Emu(36576)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            cell.fill.fore_color.rgb = HDR if i == 0 else tints.get(i, ROW)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            parts = str(val).split("**")
            for k, part in enumerate(parts):
                if not part:
                    continue
                r = p.add_run(); r.text = part
                r.font.size = Pt(size)
                r.font.bold = (i == 0) or (k % 2 == 1) or (i in bold_rows)
                r.font.color.rgb = WHITE if i == 0 else INK
    return tbl

def style_chart(ch, size=12):
    ch.font.size = Pt(size)
    ch.font.color.rgb = INK
    ch.has_legend = False
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE6, 0xEA)
    va.format.line.fill.background()
    va.tick_labels.font.color.rgb = QUIET
    va.tick_labels.font.size = Pt(size)
    ca = ch.category_axis
    ca.format.line.color.rgb = GREY
    ca.tick_labels.font.size = Pt(size)
    ca.tick_labels.font.color.rgb = INK
    ca.has_major_gridlines = False

def color_points(series, colors):
    for i, c in enumerate(colors):
        pt = series.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = c
        pt.format.line.fill.background()

def data_labels(plot, size=12, fmt='0.000'):
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format = fmt
    dl.number_format_is_linked = False
    dl.font.size = Pt(size)
    dl.font.color.rgb = INK
    dl.position = XL_LABEL_POSITION.OUTSIDE_END

# =============== 3. Problem ===============
s = new_slide("The problem: search by opinion, not by topic",
    "Tìm kiếm thông thường khớp chủ đề; nhưng người dùng muốn bằng chứng có đúng cảm xúc về đúng khía cạnh. "
    "Với truy vấn 'great food but poor service', câu chỉ liên quan khi khen đồ ăn VÀ chê phục vụ. Ví dụ bên trái là minh họa: "
    "câu thứ hai và câu thứ ba mỗi câu chỉ thỏa một ràng buộc – cả hai đều không liên quan. BM25 khớp từ, dense retriever học "
    "độ liên quan chủ đề, nên không ai kiểm tra từng ràng buộc. Năm câu hỏi nghiên cứu đã đăng ký trước trong docs/experiment_protocol.md.")
drop_body(s)
text(s, 0.6, 1.2, 6.0, 0.4, "Query (illustrative)", size=13, color=QUIET, bold=True)
q = box(s, 0.6, 1.6, 6.0, 0.75, fill=TINT, line=NAVY, lw=1.5)
text(s, 0.75, 1.68, 5.7, 0.6, "“Great food but poor service”   →   food +  AND  service −",
     size=17, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
cands = [
    ("The food was delicious but the service was terrible.", "Relevant: both constraints hold", GOOD, RGBColor(0x2E, 0x7D, 0x32)),
    ("Great food and very friendly staff.", "Not relevant: service is positive (partial)", BAD, RED),
    ("Poor service, but the music was great.", "Not relevant: food is not mentioned (partial)", BAD, RED),
]
yy = 2.65
for sent, verdict, fill, vc in cands:
    box(s, 0.6, yy, 6.0, 1.0, fill=fill, line=None)
    text(s, 0.75, yy + 0.08, 5.7, 0.45, sent, size=15, color=INK)
    text(s, 0.75, yy + 0.52, 5.7, 0.4, verdict, size=13, color=vc, bold=True)
    yy += 1.15
text(s, 7.1, 1.2, 5.7, 0.4, "Research questions (preregistered)", size=13, color=QUIET, bold=True)
rqs = [("RQ1", "Where do lexical, dense, hybrid and generic rerankers fail?"),
       ("RQ2", "Do negatives typed by the violated constraint beat topical ones? (primary)"),
       ("RQ3", "Which negative types matter, and why?"),
       ("RQ4", "Does explicit opinion mining help beyond a trained retriever?"),
       ("RQ5", "Does it transfer across domains without tuning?")]
yy = 1.65
for tag, qtext in rqs:
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(7.1), Inches(yy), Inches(0.62), Inches(0.62))
    c.fill.solid(); c.fill.fore_color.rgb = NAVY; c.line.fill.background(); c.shadow.inherit = False
    c.text_frame.text = tag
    r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = WHITE
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    c.text_frame.margin_left = c.text_frame.margin_right = 0
    text(s, 7.9, yy - 0.02, 4.9, 0.7, qtext, size=15, anchor=MSO_ANCHOR.MIDDLE)
    yy += 0.92

# =============== 4. Benchmark ===============
s = new_slide("A self-built benchmark from gold ABSA labels",
    "Không có benchmark sẵn cho bài toán này, nên em tự dựng từ nhãn gold của MAMS-ACSA. Mỗi nhu cầu là một chữ ký ràng buộc, "
    "ví dụ food+ & service−, sinh hai truy vấn mẫu; câu chỉ liên quan khi thỏa MỌI ràng buộc. Benchmark đóng băng bằng manifest và checksum "
    "trước khi chạy test. Các tập ACOS dùng cho thí nghiệm chuyển miền. [Nguồn: docs/report.md §3, docs/data_card.md]")
drop_body(s)
steps = [("Gold labels", ["MAMS-ACSA aspect", "+ polarity per sentence"]),
         ("Signature", ["food+  &  service−", "typed constraint set"]),
         ("2 queries", ["deterministic", "templates"]),
         ("AND qrels", ["relevant iff every", "constraint holds"])]
x0, bw, gap = 0.6, 2.75, 0.47
for i, (n, ls) in enumerate(steps):
    label_box(s, x0 + i * (bw + gap), 1.35, bw, 1.15, n, ls, fill=(TINT if i == 3 else None),
              line=(NAVY if i == 3 else GREY), lw=(2 if i == 3 else 1.25))
    if i < 3:
        xa = x0 + i * (bw + gap) + bw
        arrow(s, [(xa + 0.05, 1.925), (xa + gap - 0.05, 1.925)])
table(s, 0.6, 2.95, 7.4, [
    ["Split", "Documents", "Needs", "Queries", "Qrels"],
    ["train", "3,149", "160", "320", "31,220"],
    ["dev", "400", "99", "198", "3,884"],
    ["test", "400", "99", "198", "3,958"]], [1.4, 1.6, 1.3, 1.4, 1.7], size=15)
text(s, 8.4, 2.95, 4.4, 2.6, [
    "**Frozen before test:** manifest + checksums",
    "**Leakage audit:** 0 shared documents across splits; duplicates removed, near-duplicates flagged",
    "**Transfer sets:** Restaurant-ACOS (rest16), Laptop-ACOS"], size=15)
text(s, 0.6, 4.85, 12.1, 1.0, [
    "Partial satisfaction counts as non-relevant. Relevance comes from labels, so it is a proxy judgment: "
    "a missing annotation is not a verified absence."], size=14, color=QUIET, italic=True)

# =============== 5. Architecture ===============
s = new_slide("System: retrieve by topic, rerank by opinion",
    "Kiến trúc hai làn. Làn offline: từ nhãn gold dựng benchmark, đào hard negative (T1 lấy negative chủ đề – câu không nhắc khía cạnh được hỏi; T2 lấy mỗi loại vi phạm một câu), "
    "huấn luyện LoRA cho Qwen3-Embedding. Làn truy vấn chạy trên máy A100 không có mạng: first stage BM25 + dense gộp bằng RRF lấy top-100; "
    "parser tách truy vấn thành ràng buộc; mô hình NLI nhỏ chấm từng giả thuyết; cuối cùng trộn điểm theo λ chọn trên dev. "
    "Dữ liệu chỉ đi từ máy A sang máy B qua bundle có checksum.")
drop_body(s)
box(s, 0.45, 1.15, 12.45, 2.05, fill=RGBColor(0xF3, 0xF4, 0xF6), line=None)
text(s, 0.6, 1.2, 6, 0.35, "OFFLINE: BENCHMARK AND TRAINING", size=12, bold=True, color=QUIET)
box(s, 0.45, 3.55, 12.45, 2.95, fill=RGBColor(0xF3, 0xF4, 0xF6), line=None)
text(s, 0.6, 3.6, 8, 0.35, "QUERY TIME (OFFLINE A100, NO NETWORK)", size=12, bold=True, color=QUIET)
cw, cg, cx0 = 2.7, 0.42, 0.7
cols = [cx0 + i * (cw + cg) for i in range(4)]
ra, rb, rc, bh = 1.6, 3.98, 5.25, 1.1
label_box(s, cols[0], ra, cw, bh, "Gold ABSA labels", ["MAMS-ACSA,", "Restaurant/Laptop ACOS"])
label_box(s, cols[1], ra, cw, bh, "Benchmark builder", ["needs, template queries,", "AND-relevance qrels"])
label_box(s, cols[2], ra, cw, bh, "Negative miner", ["T1: topical (aspect-absent)", "T2: typed by violation"])
label_box(s, cols[3], ra, cw, bh, "LoRA training", ["Qwen3-Embedding", "contrastive, K = 4"])
label_box(s, cols[0], rb, cw, bh, "Query", ["“great food but", "poor service”"])
label_box(s, cols[1], rb, cw, bh, "First stage", ["BM25 + Qwen3 dense", "RRF → top-100 pool"])
label_box(s, cols[2], rb, cw, bh, "NLI rerank", ["“The food was good.”", "“The service was bad.”"])
label_box(s, cols[3], rb, cw, bh, "Score fusion", ["(1−λ)·IR + λ·NLI", "→ top-10"],
          fill=TINT, line=NAVY, lw=2)
label_box(s, cols[0], rc, cw, bh, "Constraint parser", ["food+, service−", "falls back on failure"])
for row in (ra, rb):
    for i in range(3):
        arrow(s, [(cols[i] + cw + 0.04, row + bh / 2), (cols[i + 1] - 0.04, row + bh / 2)])
mid3 = cols[3] + cw / 2
mid1 = cols[1] + cw / 2
arrow(s, [(mid3, ra + bh), (mid3, 3.38), (mid1, 3.38), (mid1, rb)])
text(s, mid1 + 0.2, 3.05, 3.5, 0.3, "T1 LoRA adapter", size=12, color=QUIET)
arrow(s, [(cols[0] + cw / 2, rb + bh), (cols[0] + cw / 2, rc)])
mid2 = cols[2] + cw / 2
arrow(s, [(cols[0] + cw, rc + bh / 2), (mid2, rc + bh / 2), (mid2, rb + bh)])
text(s, cols[1] + 0.2, rc + bh / 2 - 0.36, 2.5, 0.3, "constraints", size=12, color=QUIET)

# =============== 6. NLI design ===============
s = new_slide("Key design fix: bind the hypothesis to the aspect",
    "Một phát hiện thiết kế quan trọng. Với câu 'The food was delicious but the service was terrible', giả thuyết kiểu 'người viết có ý kiến tiêu cực về đồ ăn' "
    "bị cảm xúc chung của câu lấn át và được entail 0,993 – sai hoàn toàn. Viết lại thành câu khẳng định gắn khía cạnh 'The food was bad.' thì chỉ còn 0,006. "
    "Bộ giả thuyết decl-v2 chọn trên 120 câu dev (+22% pair-F1 so với decl-v1) rồi đóng băng. Điểm NLI được cache theo từng câu, không theo cặp truy vấn–câu. "
    "[Nguồn: docs/report.md §4.3]")
drop_body(s)
text(s, 0.6, 1.2, 12.1, 0.4, "Review sentence", size=13, color=QUIET, bold=True)
box(s, 0.6, 1.6, 12.1, 0.7, fill=TINT, line=None)
text(s, 0.75, 1.62, 11.8, 0.66, "“The food was delicious but the service was terrible.”", size=18,
     bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
for i, (head, hyp, num, verdict, fill, vc) in enumerate([
        ("Reviewer-meta hypothesis", "“The reviewer expresses a negative opinion about food.”", "0.993",
         "wrongly entailed: the sentence's overall negativity leaks in", BAD, RED),
        ("Declarative, aspect-bound (decl-v2)", "“The food was bad.”", "0.006",
         "correctly not entailed", GOOD, RGBColor(0x2E, 0x7D, 0x32))]):
    x = 0.6 + i * 6.25
    box(s, x, 2.65, 5.85, 3.25, fill=fill, line=None)
    text(s, x + 0.25, 2.8, 5.4, 0.4, head, size=15, bold=True, color=INK)
    text(s, x + 0.25, 3.25, 5.4, 0.8, hyp, size=16, color=INK, italic=True)
    text(s, x + 0.25, 4.05, 5.4, 1.0, num, size=54, bold=True, color=vc)
    text(s, x + 0.25, 5.1, 5.4, 0.7, "Entailment probability, " + verdict, size=14, color=vc)
text(s, 0.6, 6.05, 12.1, 0.5,
     "Model: nli-deberta-v3-small, run locally. One score per (aspect, polarity), cached per document. decl-v2 was chosen on 120 dev documents, then frozen.",
     size=13, color=QUIET)

# =============== 7. Main result ===============
s = new_slide("Opinion reranking carries the gain: 0.167 → 0.310 nDCG@10",
    "Bảng xếp hạng trên tập test MAMS, mỗi số là một lần chạy duy nhất của cấu hình đóng băng trên dev. Tô xanh đậm là hai pipeline có NLI rerank: "
    "O3 0,299 và T2R 0,310, tăng 86% so với BM25. T2R với retriever 0,6B vượt Qwen3-Embedding-4B đóng băng: +0,042, khoảng tin cậy [0,004; 0,077] không chứa 0 – nhưng lợi thế này chỉ có trên các chữ ký đã thấy ở dev. "
    "Màu đỏ: reranker tổng quát Qwen3-Reranker-4B làm TỤT chính pool của nó (0,158 so với 0,252), và T2 typed negatives. "
    "[Nguồn: STATUS.md, results/raw_metrics/runs/rerank/*_test_*.json, runs_b/qwen_rerank/.../4B/test]")
drop_body(s)
cats = ["T2 typed negatives", "Qwen3-Reranker-4B on hybrid", "BM25", "MiniLM dense", "Qwen3-Emb-0.6B frozen",
        "T1 topical negatives", "Hybrid BM25 + Qwen3 (RRF)", "Qwen3-Emb-4B frozen", "O3: hybrid + NLI rerank",
        "T2R: T1 + NLI rerank"]
vals = [0.1572, 0.1580, 0.1670, 0.2117, 0.2215, 0.2377, 0.2516, 0.2685, 0.2986, 0.3102]
cols_ = [RED, RED, GREY, GREY, GREY, GREY, GREY, DARK, NAVY, NAVY]
cd = CategoryChartData(); cd.categories = cats; cd.add_series("Test nDCG@10", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.15), Inches(8.4), Inches(5.6), cd)
ch = gf.chart; style_chart(ch, 12)
ch.plots[0].gap_width = 45
ch.value_axis.maximum_scale = 0.35; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
color_points(ch.plots[0].series[0], cols_)
data_labels(ch.plots[0], 12)
ch.has_title = True
ch.chart_title.text_frame.text = "MAMS-ACSA test, nDCG@10 (dev-frozen single passes)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = QUIET
text(s, 9.2, 1.3, 3.7, 1.0, "+86%", size=54, bold=True, color=NAVY)
text(s, 9.2, 2.3, 3.7, 0.8, "T2R over BM25 (0.310 vs 0.167)", size=15)
text(s, 9.2, 3.25, 3.7, 1.0, "+0.042", size=54, bold=True, color=NAVY)
text(s, 9.2, 4.25, 3.7, 1.0, "vs frozen 4B retriever, 95% CI [0.004, 0.077]; holds on seen signatures only", size=15)
text(s, 9.2, 5.45, 3.7, 1.2, "A generic 4B reranker scores below its own pool: “relevant-ish” is not “constraint-satisfying”", size=14, color=RED)

# =============== 8. RQ2 ===============
s = new_slide("RQ2: typed hard negatives lose at matched budget",
    "Giả thuyết chính bị bác bỏ, và em báo cáo trung thực. Cùng truy vấn, cùng positive, cùng 64 bước, K=4. T1 lấy 4 negative điểm cao nhất "
    "trong nhóm chủ đề – câu không nhắc khía cạnh nào được hỏi. T2 lấy mỗi loại vi phạm một câu: đảo cực, thỏa một phần, thay khía cạnh... "
    "Ba seed đều cho T1 > T2, chênh +0,081 [0,049; 0,113]. Huấn luyện lâu gấp 4 lần và backbone 4B vẫn giữ khoảng cách; bỏ từng loại (A1–A3) chỉ cứu được chút ít. "
    "T2 làm Recall@100 tụt xuống 0,51, thấp hơn cả mô hình đóng băng (0,64): không gian embedding bị méo toàn cục. Giải thích hợp lý nhất: một negative "
    "gắn nhãn lại là câu liên quan của một nhu cầu lân cận, ví dụ câu thỏa một phần cho food+ & service− lại liên quan với food+. "
    "Trên rest16 chiều đảo ngược nhưng không có ý nghĩa (−0,019, p = 0,18, một seed). [Nguồn: paper/aspectir/generated/stats.md]")
drop_body(s)
cd = CategoryChartData(); cd.categories = ["seed 42", "seed 123", "seed 456"]
cd.add_series("T1 topical (aspect-absent)", [0.2417, 0.2340, 0.2374])
cd.add_series("T2 typed (one per violation type)", [0.1618, 0.1501, 0.1597])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.15), Inches(6.6), Inches(5.0), cd)
ch = gf.chart; style_chart(ch, 12)
ch.has_legend = True; ch.legend.include_in_layout = False
from pptx.enum.chart import XL_LEGEND_POSITION
ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.font.size = Pt(12)
ch.value_axis.maximum_scale = 0.30; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.plots[0].gap_width = 70; ch.plots[0].overlap = 0
for ser, c in zip(ch.plots[0].series, [NAVY, RED]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c
data_labels(ch.plots[0], 12)
text(s, 0.6, 6.15, 6.5, 0.5, "Test nDCG@10, matched 1,000-group masks, K = 4, 64 steps", size=12, color=QUIET)
text(s, 7.5, 1.25, 5.4, 0.9, "T1 − T2 = +0.081", size=32, bold=True, color=NAVY)
text(s, 7.5, 2.0, 5.4, 0.5, "95% CI [0.049, 0.113], 3 seeds, paired bootstrap", size=14, color=QUIET)
table(s, 7.5, 2.65, 5.35, [
    ["Check", "Result"],
    ["Drop one typed quota (A1–A3)", "0.170–0.180, never recovers"],
    ["T2-hard (top-10 only)", "byte-identical adapter"],
    ["4× training", "0.236 vs 0.155, gap stays"],
    ["4B backbone", "same ordering (Δ 0.083)"],
    ["rest16 (1 seed)", "**reversed, n.s. (−0.019, p = 0.18)**"]], [2.45, 2.9], size=13, tints={5: BAD})
text(s, 7.5, 5.3, 5.4, 1.2, "T2 collapses Recall@100 to 0.51 (frozen model 0.64). Likely cause: a typed negative is relevant to a neighbouring need, e.g. a partial match for food+ & service− is relevant to food+.",
     size=14)

# =============== 9. Diagnostics ===============
s = new_slide("What nDCG hides: polarity sensitivity",
    "Thước đo paired-flip: một câu thỏa đúng một trong hai truy vấn đảo cực phải lên top-10 của truy vấn nó thỏa và không lên của truy vấn kia. "
    "Hybrid mạnh về chủ đề nhưng lại GIẢM độ nhạy cực xuống dưới BM25 (0,028 so với 0,056). T2R tăng gần gấp bốn, lên 0,206. "
    "O3 là phương pháp duy nhất giảm polarity mismatch@10 xuống dưới BM25. Partial-constraint ~0,23–0,30 ở mọi hệ – lỗi còn lại chung. "
    "[Nguồn: results/raw_metrics/runs/diagnostics/secondary_metrics_test.json]")
drop_body(s)
cd = CategoryChartData(); cd.categories = ["BM25", "Hybrid", "T1", "O3", "T2R"]
cd.add_series("Paired-flip accuracy", [0.056, 0.028, 0.083, 0.106, 0.206])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.15), Inches(6.4), Inches(5.0), cd)
ch = gf.chart; style_chart(ch, 13); ch.has_title = False
ch.value_axis.maximum_scale = 0.25; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.plots[0].gap_width = 60
color_points(ch.plots[0].series[0], [GREY, RED, GREY, NAVY, NAVY])
data_labels(ch.plots[0], 13)
text(s, 0.6, 6.15, 6.3, 0.5, "Paired-flip accuracy (strict), test, 180 document–pair items", size=12, color=QUIET)
table(s, 7.3, 1.35, 5.55, [
    ["Method", "Polarity mismatch@10 ↓", "Partial rate@10 ↓"],
    ["BM25", "0.224", "0.227"],
    ["Hybrid B4", "0.259", "0.274"],
    ["T1", "0.270", "0.282"],
    ["O3", "**0.192**", "0.288"],
    ["T2R", "0.224", "0.297"]], [1.45, 2.2, 1.9], size=13)
text(s, 7.3, 4.0, 5.55, 2.4, [
    "Topical strength alone **halves** polarity sensitivity (hybrid 0.028 vs BM25 0.056).",
    "Opinion reranking nearly **quadruples** it (T2R 0.206).",
    "Partial-satisfaction distractors stay at ≈0.23–0.30 for every system."], size=15)

# =============== 10. Transfer + parser ===============
s = new_slide("Training is brittle; reranking travels; parsing is the bottleneck",
    "Bên trái: adapter huấn luyện trên MAMS chuyển miền ÂM – laptop giảm từ 0,317 xuống 0,256, và cả rest16 cùng miền nhà hàng giảm từ 0,426 xuống 0,365. "
    "NLI rerank không cần huấn luyện nên không bị khớp riêng với MAMS (chưa thử trên ACOS). Bên phải: với 150 câu paraphrase do DeepSeek viết (teacher chỉ thấy ràng buộc, không thấy review), "
    "parser chỉ khớp chính xác 42%; dùng ràng buộc gold thì O3 tăng từ 0,221 lên 0,264. Parser là nút thắt lớn nhất.")
drop_body(s)
text(s, 0.6, 1.2, 6, 0.4, "Zero-shot transfer of the MAMS T1 adapter (test nDCG@10)", size=14, bold=True, color=NAVY)
table(s, 0.6, 1.7, 5.9, [
    ["Target", "Frozen 0.6B", "+ MAMS adapter", "Δ"],
    ["Laptop-ACOS", "**0.317**", "0.256", "−0.061"],
    ["Restaurant-ACOS", "**0.426**", "0.365", "−0.061"]], [2.0, 1.35, 1.65, 0.9], size=14, tints={1: BAD, 2: BAD})
text(s, 0.6, 3.15, 5.9, 2.5, [
    "Negative transfer even inside the restaurant domain.",
    "4B + T1 LoRA (0.253) also stays below the frozen 4B (0.269).",
    "The NLI reranker needs no training, so nothing in it is fitted to MAMS (not yet tested on ACOS)."], size=15)
text(s, 7.0, 1.2, 6, 0.4, "Teacher-paraphrase track (dev, 150 validated paraphrases)", size=14, bold=True, color=NAVY)
table(s, 7.0, 1.7, 5.85, [
    ["Track", "nDCG@10"],
    ["BM25 on paraphrases", "0.166"],
    ["O3 with own parser", "0.221"],
    ["O3 with gold constraints (analysis only)", "0.264"]], [4.35, 1.5], size=14)
text(s, 7.0, 3.6, 2.4, 1.0, "42%", size=54, bold=True, color=RED)
text(s, 9.3, 3.7, 3.55, 1.2, "exact constraint match on LLM-written queries (templates: all but 27 defective)", size=15)
text(s, 7.0, 4.9, 5.85, 1.2, "Teacher (DeepSeek, concurrency 1) sees only constraints and lexicon aliases, never reviews or qrels; 150 accepted, 48 rejected.",
     size=13, color=QUIET)

# =============== 10b. Evaluation design ===============
s = new_slide("Evaluation design: normal sizes, one known weakness",
    "Về cỡ mẫu: 99 nhu cầu test là bình thường – các track TREC thường dùng khoảng 50 topic. Kho 400 câu mỗi split là nhỏ theo chuẩn IR, "
    "nhưng đây là split chính thức của MAMS, phổ biến với benchmark dựng từ dữ liệu ABSA. Điểm yếu thật sự: nhu cầu được liệt kê riêng cho từng split, "
    "nên dev và test dùng chung 78/99 chữ ký; λ được chọn trên truy vấn gần như trùng với test. Em đã đo giới hạn này: trên 21 chữ ký chưa thấy, "
    "T2R chỉ hòa Qwen3-4B đóng băng (−0,001), trong khi trên chữ ký đã thấy hơn +0,053. Thiết kế chuẩn hơn là cross-validation 5-fold tách theo chữ ký, giống TREC: topic tuning và topic test tách rời "
    "trên cùng một kho lớn hơn. Ước tính khoảng 3–4 giờ GPU. [Nguồn: docs/report.md §3.2, §6.6; src/aspectir/benchmark/build.py]")
drop_body(s)
table(s, 0.6, 1.3, 7.3, [
    ["Aspect", "This project", "Common practice"],
    ["Test topics (needs)", "99", "TREC tracks: ~50"],
    ["Collection per eval split", "400 docs", "IR: thousands or more"],
    ["Tuning vs test topics", "**78/99 shared**", "Disjoint"],
    ["Unit of significance", "Need (paired bootstrap)", "Topic"]],
    [2.6, 2.3, 2.4], size=14, tints={1: GOOD, 2: BAD, 3: BAD, 4: GOOD})
text(s, 0.6, 3.55, 7.3, 1.2, [
    "Sizes are in the normal range for ABSA-derived benchmarks; topic overlap is the non-standard part."],
    size=14, color=QUIET, italic=True)
text(s, 8.3, 1.3, 4.6, 0.4, "How the weakness is bounded", size=15, bold=True, color=NAVY)
text(s, 8.3, 1.75, 2.2, 1.0, "−0.001", size=40, bold=True, color=RED)
text(s, 10.5, 1.85, 2.4, 1.0, "T2R − frozen 4B on 21 unseen needs", size=14)
text(s, 8.3, 2.75, 2.2, 1.0, "+0.053", size=40, bold=True, color=NAVY)
text(s, 10.5, 2.85, 2.4, 1.0, "on 78 seen needs (CI excludes 0)", size=14)
box(s, 0.6, 4.75, 12.3, 1.55, fill=TINT, line=None)
text(s, 0.85, 4.85, 11.8, 0.4, "The right design (planned, ~3–4 GPU hours)", size=15, bold=True, color=NAVY)
text(s, 0.85, 5.3, 11.8, 1.0, [
    "Pool dev + test into one ~800-document collection; split signatures into 5 folds.",
    "Per fold: tune λ and train adapters on the other folds only, then test once. Every signature is tested exactly once."],
    size=14)

# =============== 11. Limits ===============
s = new_slide("Honest limits: the 4B margin holds only on seen signatures",
    "Giới hạn trung thực. Dev và test dùng chung 78/99 chữ ký nhu cầu, nên em đánh giá riêng 21 nhu cầu chưa từng thấy (42 truy vấn). "
    "Ở đó mỗi truy vấn chỉ có trung bình 1,4 câu liên quan. Lợi thế của T2R so với Qwen3-4B đóng băng biến mất (−0,001; trên chữ ký đã thấy là +0,053). "
    "Mức tăng của NLI rerank so với pool của nó vẫn giữ độ lớn (+0,051 so với +0,046) nhưng với 21 nhu cầu thì chưa có ý nghĩa thống kê. "
    "Ngoài ra em phát hiện một lỗi template: mẫu thứ hai cho hai khía cạnh cùng cực luôn viết 'praising', kể cả khi nhu cầu là tiêu cực hay trung tính – "
    "27/198 truy vấn test. Bỏ các truy vấn này thì mọi kết quả chính vẫn giữ nguyên. [Nguồn: paper/aspectir/generated/signature_slices.json]")
drop_body(s)
table(s, 0.6, 1.3, 7.2, [
    ["System", "All 198 q", "Seen 156 q", "Unseen 42 q"],
    ["BM25", "0.167", "0.179", "0.122"],
    ["Qwen3-Emb-4B frozen", "0.269", "0.290", "0.190"],
    ["NLI on hybrid", "0.299", "0.319", "**0.224**"],
    ["T2R", "**0.310**", "**0.343**", "0.189"],
    ["T2R − frozen 4B", "+0.042", "+0.053*", "**−0.001**"],
    ["NLI − its hybrid pool", "+0.047", "+0.046*", "+0.051"]], [2.5, 1.5, 1.6, 1.6], size=14, tints={5: BAD})
text(s, 0.6, 4.25, 7.2, 1.0, "* 95% CI excludes 0. Unseen needs have 1.4 relevant sentences per query (seen: 25.0); with 21 needs no unseen difference is significant.",
     size=13, color=QUIET)
bullets_list = [
    "Template defect: 27/198 test queries say “praising” for negative or neutral needs; all primary results hold without them",
    "Dev/test share 78/99 signatures; λ was tuned on identical wordings",
    "Qrels come from labels; human audit not yet done",
    "99 needs detect differences of ≈0.05 nDCG@10",
    "rest16 replication is a single seed",
]
text(s, 8.2, 1.3, 4.7, 0.4, "Other limits", size=15, bold=True, color=NAVY)
tb = text(s, 8.2, 1.75, 4.7, 4.8, bullets_list, size=15)
for p in tb.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "228600"); pPr.set("indent", "-228600")
    bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
    p.space_after = Pt(8)

# =============== 12. Takeaways ===============
s = new_slide("Takeaways",
    "Ba thông điệp: một, chấm điểm ràng buộc tường minh lúc rerank quan trọng hơn kích thước backbone; hai, negative chủ đề tốt hơn negative gắn nhãn vi phạm, "
    "ít nhất trên MAMS; ba, fine-tune thì giòn, rerank thì bền.")
drop_body(s)
cards = [("1", "Right signal beats big model",
          "0.6B retriever + 0.14B NLI reranker: 0.310 vs frozen 4B 0.269 (CI excludes 0); the margin comes from seen signatures."),
         ("2", "Topical beats typed negatives",
          "Typed negatives lose by 0.081 on MAMS (3 seeds, 4B too) and collapse recall; reversed but n.s. on rest16."),
         ("3", "Training is brittle, reranking is robust",
          "The adapter transfers negatively (−0.061); the reranker needs no training. Parsing (42%) is the next bottleneck.")]
for i, (num, head, body_t) in enumerate(cards):
    x = 0.6 + i * 4.1
    box(s, x, 1.4, 3.8, 4.6, fill=TINT, line=None)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x + 0.3), Inches(1.7), Inches(0.8), Inches(0.8))
    c.fill.solid(); c.fill.fore_color.rgb = NAVY; c.line.fill.background(); c.shadow.inherit = False
    c.text_frame.text = num
    r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(24); r.font.bold = True; r.font.color.rgb = WHITE
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, x + 0.3, 2.75, 3.3, 1.0, head, size=20, bold=True, color=NAVY)
    text(s, x + 0.3, 3.8, 3.3, 2.1, body_t, size=15)

# =============== 13. Progress & next steps ===============
s = new_slide("Progress and next steps",
    "Tiến độ: phần lõi đã xong – benchmark, mười hệ so sánh, nghiên cứu negative ba seed, chuyển miền, track paraphrase, báo cáo và các số liệu có artifact. "
    "Việc còn lại: audit nhãn thủ công 30 phút để có hệ số kappa, sửa template 'praising' rồi chạy lại, đánh giá cross-validation 5-fold tách theo chữ ký, rồi các hướng mở rộng: "
    "parser mạnh hơn, rerank trên pool 4B, thêm seed cho rest16.")
drop_body(s)
text(s, 0.6, 1.2, 6, 0.45, "Done", size=20, bold=True, color=NAVY)
done = ["Deterministic, audited benchmark (MAMS + 2 ACOS corpora)",
        "10+ systems: BM25, dense, hybrid, generic and NLI rerankers",
        "Negative-sampling study: 3 seeds, ablations, 4B, 4× budget",
        "Transfer, paraphrase track, diagnostic metrics",
        "Offline two-machine pipeline, tests, cross-machine determinism",
        "ACL-style report; numbers recomputed from run files"]
remaining = ["Human qrel audit (30 min) → Cohen's kappa",
             "Fix the “praising” template and re-run",
             "Signature-disjoint 5-fold CV evaluation",
             "Robust or neural constraint parser",
             "NLI rerank on the 4B pool; more rest16 seeds"]
def checklist(x, items, mark, mc):
    yy = 1.75
    for it in items:
        c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(yy + 0.04), Inches(0.36), Inches(0.36))
        c.fill.solid(); c.fill.fore_color.rgb = mc; c.line.fill.background(); c.shadow.inherit = False
        c.text_frame.text = mark
        c.text_frame.margin_left = c.text_frame.margin_right = c.text_frame.margin_top = c.text_frame.margin_bottom = 0
        r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(12); r.font.bold = True; r.font.color.rgb = WHITE
        c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
        text(s, x + 0.5, yy, 5.4, 0.7, it, size=15, anchor=MSO_ANCHOR.TOP)
        yy += 0.75
checklist(0.6, done, "✓", RGBColor(0x2E, 0x7D, 0x32))
text(s, 7.0, 1.2, 6, 0.45, "Remaining", size=20, bold=True, color=RED)
checklist(7.0, remaining, "→", RED)

# ---- move thank-you slide to the end ----
sldIdLst.remove(thanks_id)
sldIdLst.append(thanks_id)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
