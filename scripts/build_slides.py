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
from pathlib import Path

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
FT = RGBColor(0x0B, 0x6E, 0x4F)      # fine-tuned NLI scorer (D-027)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
ROOT = Path(__file__).resolve().parents[1]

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
set_runs(t1, ["Aspect-sentiment opinion retrieval"])
set_runs(t2, ["Final presentation — Web Mining", "Group 1"])
slides[0].notes_slide.notes_text_frame.text = (
    "Hello everyone, we are Group 1. Our project is about searching reviews by opinion. Not just \"find reviews about food\", "
    "but \"find reviews that say the food is great and the service is poor\".")

# ---- contents slide ----
body = [sh for sh in slides[1].shapes if sh.is_placeholder and sh.placeholder_format.idx == 13][0]
items = ["The problem", "Benchmark, system and query parser", "Results and fine-tuning",
         "Limits", "Live demo on Apache Solr", "Takeaways and next steps"]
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
    "Here is the plan. I'll define the problem first. Then we'll show the benchmark and the system, the results, and the "
    "limits. After that I'll run the system live on Apache Solr, and finish with our takeaways.")

# ---- delete every other template slide except title, contents, thank-you ----
keep = {0, 1, 17}
sldIdLst = prs.slides._sldIdLst
for i, sldId in enumerate(list(sldIdLst)):
    if i not in keep:
        prs.part.drop_rel(sldId.rId)
        sldIdLst.remove(sldId)
thanks_id = list(sldIdLst)[-1]
# python-pptx names a new slide slide<N+1>.xml (N = current count); with more than 14
# new slides that would reuse the kept thank-you slide's name (slide18.xml), so move it
from pptx.opc.packuri import PackURI
prs.slides[2].part.partname = PackURI("/ppt/slides/slide99.xml")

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

# =============== 2a. General topic (placed right after the title) ===============
s = new_slide("The web is full of opinions, but search looks for topics",
    "Let's start with the bigger picture. People go to the web for facts, but also for other people's opinions. Before we choose a "
    "restaurant, we want to know if the service is good. Before we buy a laptop, we ask if the battery lasts. And a business wants to know "
    "what its customers complain about. The answers are already out there, in reviews. The hard part is finding them. "
    "Two areas of web mining each solve half of this. Information retrieval, the technology behind search engines, finds text about a "
    "topic, but it doesn't check what the text says about it. Opinion mining finds what people feel, but it labels text; it doesn't "
    "search. Our project is in the middle: opinion search. Let me show you why we need it.")
drop_body(s)
general_id = list(sldIdLst)[-1]
text(s, 0.6, 1.25, 5.6, 0.45, "People ask the web for opinions", size=20, bold=True, color=NAVY)
for i, (who, ask) in enumerate([("Choosing a restaurant", "“Is the service good?”"),
                                ("Buying a laptop", "“Does the battery last?”"),
                                ("Running a business", "“What do customers complain about?”")]):
    y = 1.95 + i * 1.4
    box(s, 0.6, y, 5.5, 1.2, fill=TINT, line=None)
    text(s, 0.8, y + 0.12, 5.1, 0.4, who, size=15, color=QUIET)
    text(s, 0.8, y + 0.52, 5.1, 0.55, ask, size=20, bold=True, color=NAVY)
def circle(x, color):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(1.75), Inches(3.9), Inches(3.9))
    c.fill.solid(); c.fill.fore_color.rgb = color; c.shadow.inherit = False
    c.line.color.rgb = color; c.line.width = Pt(1.5)
    clr = c.fill._xPr.find(qn("a:solidFill"))[0]
    etree.SubElement(clr, qn("a:alpha")).set("val", "22000")
circle(6.65, NAVY)
circle(9.0, FT)
text(s, 6.6, 1.25, 6.3, 0.45, "Two areas of web mining, half an answer each", size=20, bold=True, color=NAVY)
text(s, 6.85, 2.95, 2.15, 1.5, ["**Information retrieval**", "finds text about a topic"], size=16, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 10.6, 2.95, 2.15, 1.5, ["**Opinion mining**", "finds what people feel"], size=16, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 9.03, 2.95, 1.5, 1.5, "Opinion search", size=18, bold=True, color=RED, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
text(s, 6.6, 5.75, 6.3, 0.45, "Our project: find the sentences that say what you asked for", size=16, color=INK, align=PP_ALIGN.CENTER)

# =============== 2b. Why it matters (placed before the contents slide) ===============
s = new_slide("Keyword search finds the words, not the opinion",
    "Take the restaurant. Imagine you are choosing a restaurant for a client dinner. There are hundreds of reviews, and you care about two things:"
    " the food and the service. A star rating mixes everything into one number, so you search. This is a real result from our"
    " test reviews. We searched \"great food but poor service\" with BM25, the standard keyword ranking in Solr. The first "
    "result complains about the service but never praises the food. The second praises the decor. The third says the service "
    "was great, which is the opposite of what we asked. All three contain our words, and none of them is an answer. In the "
    "top ten, only one is right, although ten right answers exist. Keyword search finds the words, not the opinion. A "
    "restaurant owner has the same problem when looking for every complaint about service.")
drop_body(s)
why_id = list(sldIdLst)[-1]
box(s, 0.6, 1.3, 7.6, 0.75, fill=WHITE, line=NAVY, lw=1.5)
text(s, 0.75, 1.36, 7.3, 0.63, "Search:  “Great food but poor service”", size=20, bold=True, color=NAVY,
     anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 2.25, 7.6, 0.4, "Top 3 from Solr's BM25 on our test reviews", size=14, bold=True, color=QUIET)
top3 = [("Since the service was so poor, we asked if they could offer any concessions - complimentary drinks?",
         "✗ Poor service, but no praise for the food"),
        ("great decor, unfortunately the worst service possible.", "✗ Praises the decor, not the food"),
        ("He, however, gave great service even though he just brought our food since they didn't have a runner.",
         "✗ Praises the service")]
yy = 2.7
for sent, verdict in top3:
    box(s, 0.6, yy, 7.6, 1.15, fill=BAD, line=None)
    text(s, 0.75, yy + 0.05, 7.3, 0.65, sent, size=15)
    text(s, 0.75, yy + 0.73, 7.3, 0.38, verdict, size=14, bold=True, color=RED)
    yy += 1.27
text(s, 8.7, 1.2, 4.2, 1.1, "1 of 10", size=54, bold=True, color=RED)
text(s, 8.7, 2.25, 4.2, 0.8, "BM25 results in the top 10 are right, though 10 right answers exist", size=16)
for i, (head, rest) in enumerate([
        ("Reviews are mixed", "One sentence can praise the food and criticise the service."),
        ("Star ratings", "average those opinions into one number."),
        ("Keyword search", "matches “great” and “poor”, but not what they describe.")]):
    y = 3.3 + i * 1.08
    text(s, 8.7, y, 4.2, 1.0, ["**" + head + "**", rest], size=16)

# =============== 3. Problem ===============
s = new_slide("The problem: search by opinion, not by topic",
    "So this is our task. We read the query as a list of conditions: food positive, and service negative. A sentence is "
    "relevant only if every condition holds. The first example is right: it praises the food and criticises the service. The "
    "second is wrong, because the service is positive. The third is wrong, because it never mentions the food. We call these "
    "partial matches, and they still count as wrong. On the right are the five research questions, which we fixed before "
    "running the experiments. In short: where do existing search methods fail, does training on tricky wrong examples help, "
    "does checking each opinion explicitly help, and does it work on other review collections? To answer them we first needed"
    " a benchmark, and [name] will explain how we built it.")
drop_body(s)
text(s, 0.6, 1.2, 6.0, 0.4, "Query (illustrative)", size=13, color=QUIET, bold=True)
q = box(s, 0.6, 1.6, 6.0, 0.75, fill=TINT, line=NAVY, lw=1.5)
text(s, 0.75, 1.68, 5.7, 0.6, "“Great food but poor service”   →   food +  AND  service −",
     size=17, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
cands = [
    ("The food was delicious but the service was terrible.", "Relevant: both constraints hold", GOOD, RGBColor(0x2E, 0x7D, 0x32)),
    ("Great food and very attentive service.", "Not relevant: service is positive (partial)", BAD, RED),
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
    "There was no benchmark for this task, so we built one from the gold labels of MAMS-ACSA. Each information need is a set "
    "of constraints, for example food positive and service negative, and it becomes two template queries. A sentence is "
    "relevant only if every constraint holds. We froze the benchmark with a manifest and checksums before running the test "
    "set. The two ACOS collections are used for the transfer experiments. [Sources: docs/report.md section 3, "
    "docs/data_card.md]")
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
    "The system has two lanes. The training lane, on top: from the gold labels we build the benchmark and mine hard "
    "negatives. T1 takes topical negatives, sentences that do not mention the requested aspect; T2 takes one sentence per "
    "type of violation. We use them to fine-tune Qwen3-Embedding with LoRA. The query lane, below: BM25 and the dense "
    "retriever are merged with reciprocal rank fusion, which gives the top 100. The parser turns the query into constraints. "
    "A small NLI model scores one statement per constraint, such as 'The food was good.' Finally we mix the retrieval and "
    "opinion scores with a weight, lambda, chosen on dev.")
drop_body(s)
box(s, 0.45, 1.15, 12.45, 2.05, fill=RGBColor(0xF3, 0xF4, 0xF6), line=None)
text(s, 0.6, 1.2, 6, 0.35, "BENCHMARK AND TRAINING", size=12, bold=True, color=QUIET)
box(s, 0.45, 3.55, 12.45, 2.95, fill=RGBColor(0xF3, 0xF4, 0xF6), line=None)
text(s, 0.6, 3.6, 8, 0.35, "QUERY TIME", size=12, bold=True, color=QUIET)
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
    "This was an important design finding. Take the sentence 'The food was delicious but the service was terrible.' If we ask"
    " the model whether the reviewer has a negative opinion about food, it says yes with 0.993, which is wrong: the negative "
    "mood of the whole sentence leaks in. If we ask with a plain statement about the aspect, 'The food was bad.', the score "
    "falls to 0.006. We chose this wording on 120 dev sentences, where it raised pair F1 by 22 percent over the first "
    "version, and then froze it. NLI scores are cached per sentence, not per query and sentence. [Source: docs/report.md "
    "section 4.3]")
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

# =============== 6b. Query parser ===============
s = new_slide("How the query parser works: rules, no model",
    "The lecturer asked how the parser was built. It is a small rule-based program, about 120 lines, with no model and no training. "
    "Step one: find aspect words from a fixed lexicon of aliases, for example waiter, waitress and staff all mean the aspect staff. "
    "Step two: find sentiment words from three fixed lists, positive, negative and neutral. "
    "Step three: give each aspect the nearest sentiment word, at most 40 characters away. An aspect with no nearby sentiment word becomes "
    "an aspect-only constraint. A small rule handles 'both X and Y', so one sentiment word is shared by both aspects. "
    "Step four: if no aspect is found, we keep the BM25 order and record the failure; we never fall back to the gold constraints. "
    "It is exact on 171 of the 198 test queries; the other 27 are a template bug where the query says 'praising' for a negative need. "
    "On 150 paraphrases written by an LLM it is exact only 42% of the time, and gold constraints would add 0.044 nDCG. "
    "The red examples show typical failures: nearest-word binding mixes up 'delicious food but terrible service', and plurals or words "
    "outside the lists, like 'prices' or 'high', are not recognised. A learned parser is our first next step.")
drop_body(s)
steps = [("1. Aspect words", ["lexicon aliases:", "waiter, waitress → staff"]),
         ("2. Sentiment words", ["fixed lists: good, great …", "bad, rude … / okay …"]),
         ("3. Bind", ["nearest sentiment word", "within 40 characters"]),
         ("4. Output", ["constraints, or keep BM25", "order and log a failure"])]
x0, bw, gap = 0.6, 2.75, 0.47
for i, (n, ls) in enumerate(steps):
    label_box(s, x0 + i * (bw + gap), 1.3, bw, 1.15, n, ls, fill=(TINT if i == 2 else None),
              line=(NAVY if i == 2 else GREY), lw=(2 if i == 2 else 1.25))
    if i < 3:
        xa = x0 + i * (bw + gap) + bw
        arrow(s, [(xa + 0.05, 1.875), (xa + gap - 0.05, 1.875)])
examples = [
    ("“The waiter was rude.”", "staff −", True, ""),
    ("“great food but rude staff”", "food +, staff −", True, ""),
    ("“Reviews praising both food and service.”", "food +, service +", True, "“both … and” shares one sentiment word"),
    ("“delicious food but terrible service”", "food −, service +", False, "“terrible” is nearer to “food”"),
    ("“The prices were too high.”", "no aspect → BM25 order", False, "plural “prices”, “high” not in the lists"),
]
yy = 2.8
for q_, out, ok, why in examples:
    box(s, 0.6, yy, 7.6, 0.66, fill=(GOOD if ok else BAD), line=None)
    text(s, 0.75, yy + 0.04, 4.2, 0.6, q_, size=14, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 4.95, yy + 0.04, 3.2, 0.6, [("✓ " if ok else "✗ ") + out] + ([why] if why else []),
         size=(13 if why else 14), color=(GREEN if ok else RED), bold=False, anchor=MSO_ANCHOR.MIDDLE)
    yy += 0.76
text(s, 8.65, 2.8, 4.3, 0.4, "How well it works", size=15, bold=True, color=NAVY)
text(s, 8.65, 3.2, 2.1, 0.9, "171/198", size=34, bold=True, color=NAVY)
text(s, 10.75, 3.3, 2.2, 0.9, "test template queries exact (27 = template bug)", size=13)
text(s, 8.65, 4.2, 2.1, 0.9, "42%", size=34, bold=True, color=RED)
text(s, 10.75, 4.3, 2.2, 0.9, "exact on 150 LLM-written paraphrases (dev)", size=13)
text(s, 8.65, 5.2, 2.1, 0.9, "+0.044", size=34, bold=True, color=RED)
text(s, 10.75, 5.3, 2.2, 0.9, "nDCG@10 that gold constraints would add", size=13)

# =============== 7. Main result ===============
s = new_slide("Opinion reranking carries the gain: 0.167 → 0.310 → 0.495",
    "This is the MAMS test leaderboard; every number is one test run of a configuration chosen on dev. "
    "The blue bars use the off-the-shelf NLI reranker: hybrid plus NLI reaches 0.299, and T2R, our fine-tuned retriever plus NLI, 0.310, "
    "86% above BM25. T2R beats the frozen 4B embedding model by 0.042, but only on constraint combinations seen in dev. "
    "The green bars are new since the progress report: the same small NLI model, fine-tuned on the training labels, lifts the hybrid pipeline to 0.462 "
    "and the pipeline on our fine-tuned retriever to 0.495, the best result. "
    "The next two slides explain it. Red: the generic 4B reranker makes its own pool worse, and so do typed negatives. "
    "[Sources: paper Table 2; results/raw_metrics/runs*/]")
drop_body(s)
cats = ["T2 typed negatives", "Qwen3-Reranker-4B on hybrid", "BM25", "MiniLM dense", "Qwen3-Emb-0.6B frozen",
        "T1 topical negatives", "Hybrid BM25 + Qwen3 (RRF)", "Qwen3-Emb-4B frozen", "O3: hybrid + NLI rerank",
        "T2R: T1 + NLI rerank", "Hybrid + fine-tuned NLI", "T1 + fine-tuned NLI"]
vals = [0.1572, 0.1580, 0.1670, 0.2117, 0.2215, 0.2377, 0.2516, 0.2685, 0.2986, 0.3102, 0.4615, 0.4954721]
cols_ = [RED, RED, GREY, GREY, GREY, GREY, GREY, DARK, NAVY, NAVY, FT, FT]
cd = CategoryChartData(); cd.categories = cats; cd.add_series("Test nDCG@10", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.15), Inches(8.4), Inches(5.6), cd)
ch = gf.chart; style_chart(ch, 12)
ch.plots[0].gap_width = 45
ch.value_axis.maximum_scale = 0.55; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
color_points(ch.plots[0].series[0], cols_)
data_labels(ch.plots[0], 12)
ch.has_title = True
ch.chart_title.text_frame.text = "MAMS-ACSA test, nDCG@10 (single test passes)"
ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(13)
ch.chart_title.text_frame.paragraphs[0].runs[0].font.bold = False
ch.chart_title.text_frame.paragraphs[0].runs[0].font.color.rgb = QUIET
text(s, 9.2, 1.2, 3.7, 0.8, "+86%", size=40, bold=True, color=NAVY)
text(s, 9.2, 1.95, 3.7, 0.7, "T2R over BM25 with the off-the-shelf NLI (0.310 vs 0.167)", size=14)
text(s, 9.2, 2.7, 3.7, 0.8, "+0.042", size=40, bold=True, color=NAVY)
text(s, 9.2, 3.45, 3.7, 0.7, "T2R vs frozen 4B, CI [0.004, 0.077]; seen signatures only", size=14)
text(s, 9.2, 4.2, 3.7, 0.8, "0.495", size=40, bold=True, color=FT)
text(s, 9.2, 4.95, 3.7, 0.7, "T1 + NLI fine-tuned on train labels (+0.185 over T2R)", size=14)
text(s, 9.2, 5.75, 3.7, 0.9, "A generic 4B reranker scores below its own pool: “relevant-ish” is not “constraint-satisfying”", size=13, color=RED)

# =============== 7b. Fine-tuning the NLI reranker ===============
s = new_slide("Fine-tuning the NLI reranker: 0.310 → 0.495 nDCG@10",
    "The lecturer asked whether we trained the NLI model or changed the reranker. In the progress report the NLI model was used off the shelf. "
    "Since then we fine-tuned it, and only it: the formula and the parser are unchanged. "
    "The training data comes from the gold labels of the training split. Take this training sentence, labelled food positive and staff negative. "
    "Every positive wording about food, like 'The food was good.', becomes an entailment pair; the negative and neutral wordings about food "
    "become contradiction pairs; the same for staff. Aspects without a label, like price here, are never used, because a missing label does not "
    "prove the opinion is absent. That gives 99,260 pairs from 3,149 sentences. One epoch of training; 93.6% accuracy on held-out pairs. "
    "No dev or test label is used. "
    "Result on the right: on the hybrid pool, 0.299 becomes 0.462, plus 0.163 with a confidence interval from 0.115 to 0.214. "
    "On our fine-tuned retriever T1, 0.310 becomes 0.495. T1 finds more of the relevant sentences in its top 100, 72 against 67 percent, so the reranker "
    "has more to work with. If asked which one we would pick: every setting was chosen on dev, but dev puts the two pools about equal, hybrid 0.475 and T1 0.470, "
    "so T1 being better is something we see on test. "
    "On BM25, 0.286 becomes 0.414. And unlike the off-the-shelf model, the gain holds on the 21 needs never seen in dev. "
    "Caveat: the model now learns from the same kind of labels that define relevance, on different sentences, so this is in-domain supervision. "
    "[Sources: D-027, D-030; scripts/eval_nli_ft.py, scripts/eval_ft_pools.py; paper Section 6.3]")
drop_body(s)
text(s, 0.6, 1.2, 6.4, 0.4, "Training pairs from gold labels (train split only)", size=15, bold=True, color=NAVY)
box(s, 0.6, 1.65, 6.4, 0.95, fill=TINT, line=None)
text(s, 0.75, 1.68, 6.1, 0.5, "“The food was good but our waiters were pushy, rude and dumb.”", size=13, bold=True, color=NAVY)
text(s, 0.75, 2.2, 6.1, 0.35, "gold labels:  food +   staff −", size=12, color=QUIET)
pairs = [("ENTAIL", "“The food was good.” “… great.” “… delicious.”  ·  “The staff was rude.” “… terrible.” …", GOOD, GREEN),
         ("CONTRADICT", "“The food was bad.” “… okay.” …  ·  “The staff was friendly.” “… average.” …", BAD, RED),
         ("NEVER USED", "aspects without a label, e.g. price: a missing label is not proof of absence", RGBColor(0xEE, 0xF0, 0xF3), QUIET)]
yy = 2.75
for tag, body_t, fill, c in pairs:
    box(s, 0.6, yy, 6.4, 0.78, fill=fill, line=None)
    text(s, 0.75, yy + 0.04, 1.55, 0.7, tag, size=13, bold=True, color=c, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 2.3, yy + 0.04, 4.6, 0.7, body_t, size=13, color=INK, anchor=MSO_ANCHOR.MIDDLE)
    yy += 0.88
text(s, 0.6, 5.45, 6.4, 1.3, [
    "**99,260 pairs** from 3,149 sentences · 1 epoch · held-out accuracy 0.936",
    "Same 0.14B model, formula and parser; no dev or test label used"], size=14)
cd = CategoryChartData(); cd.categories = ["BM25 pool", "Hybrid pool", "T1 pool"]
cd.add_series("Off-the-shelf NLI", [0.2855, 0.2986, 0.3102])
cd.add_series("Fine-tuned NLI", [0.4144, 0.4615, 0.4954721])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.3), Inches(1.15), Inches(5.6), Inches(3.75), cd)
ch = gf.chart; style_chart(ch, 12)
ch.has_legend = True; ch.legend.include_in_layout = False
from pptx.enum.chart import XL_LEGEND_POSITION
ch.legend.position = XL_LEGEND_POSITION.TOP; ch.legend.font.size = Pt(12)
ch.value_axis.maximum_scale = 0.55; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.plots[0].gap_width = 70; ch.plots[0].overlap = 0
for ser, c in zip(ch.plots[0].series, [NAVY, FT]):
    ser.format.fill.solid(); ser.format.fill.fore_color.rgb = c
data_labels(ch.plots[0], 12)
text(s, 7.4, 4.95, 5.5, 0.4, "Test nDCG@10, 99 needs / 198 queries; settings chosen on dev", size=12, color=QUIET)
text(s, 7.4, 5.35, 2.4, 0.8, "+0.185", size=34, bold=True, color=FT)
text(s, 9.8, 5.42, 3.1, 0.8, "T1 pool, 95% CI [0.139, 0.234]", size=13)
text(s, 7.4, 6.05, 2.4, 0.8, "+0.198", size=34, bold=True, color=FT)
text(s, 9.8, 6.12, 3.1, 0.8, "on the 21 needs never seen in dev (CI above 0)", size=13)

# =============== 7c. What fine-tuning changed ===============
s = new_slide("What fine-tuning changed, and what it did not fix",
    "Left: what changed inside the NLI scorer. It now finds 85% of the gold opinions instead of 22%. But it also says yes too easily: "
    "for 98% of the aspects a sentence does not even mention, it still picks some polarity, because training never showed it a missing aspect. "
    "So as an opinion extractor its precision is still about 0.20. For ranking this matters less, because inside a pool a sentence with the "
    "requested polarity still scores higher than one with the opposite polarity. Wrong-polarity results in the top 10 drop from 0.149 to 0.086. "
    "What it did not fix: partial matches, sentences that satisfy only one of two constraints, rise to 0.369 of the top 10. "
    "Right: we also tried to fine-tune the generic reranker, Qwen3-Reranker-0.6B with LoRA, on the same training split, with two losses. "
    "Both got worse than the untrained model, which was already below its pool. The pairwise version gives almost every candidate a score "
    "above 0.99, so its top 10 is a tie. To be fair, its training groups had only topical negatives, so it never saw a wrong-polarity example; "
    "the comparison is not perfectly like-for-like, and it was run on dev only. "
    "[Sources: D-027, D-028; paper Table 3]")
drop_body(s)
text(s, 0.6, 1.2, 6.2, 0.4, "Inside the NLI scorer (test)", size=15, bold=True, color=NAVY)
table(s, 0.6, 1.65, 6.2, [
    ["", "Off the shelf", "Fine-tuned"],
    ["Gold opinions found (recall)", "22%", "**85%**"],
    ["Precision as an extractor", "21%", "20%"],
    ["Unmentioned aspects given a polarity", "16%", "**98%**"],
    ["Wrong-polarity results in top 10*", "0.149", "**0.086**"],
    ["Partial matches in top 10*", "0.286", "0.369"]], [3.3, 1.45, 1.45], size=13, tints={3: BAD, 5: BAD})
text(s, 0.6, 4.15, 6.2, 0.4, "* BM25 pool; BM25 alone: 0.224 wrong polarity, 0.227 partial", size=12, color=QUIET)
text(s, 0.6, 4.6, 6.2, 2.0, [
    "It finds far more opinions but also “sees” aspects that are not there.",
    "Ranking still works: the requested polarity scores above the opposite one.",
    "Still unsolved: sentences that satisfy only one constraint."], size=14)
text(s, 7.2, 1.2, 5.7, 0.4, "Fine-tuning the generic reranker instead", size=15, bold=True, color=RED)
cd = CategoryChartData(); cd.categories = ["Pool, no reranking", "Untrained", "LoRA, pointwise", "LoRA, pairwise"]
cd.add_series("dev nDCG@10", [0.2272, 0.2139, 0.1936, 0.1368])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(7.2), Inches(1.6), Inches(5.7), Inches(3.3), cd)
ch = gf.chart; style_chart(ch, 12); ch.has_title = False
ch.value_axis.maximum_scale = 0.30; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.plots[0].gap_width = 60
color_points(ch.plots[0].series[0], [GREY, RED, RED, RED])
data_labels(ch.plots[0], 12)
text(s, 7.2, 4.95, 5.7, 0.4, "Qwen3-Reranker-0.6B on the hybrid pool, dev nDCG@10", size=12, color=QUIET)
text(s, 7.2, 5.35, 5.7, 1.4, [
    "Pairwise training: 60% of candidates score ≥ 0.99, so the top 10 is a tie.",
    "Its training groups had no wrong-polarity examples: not a like-for-like test."], size=13)

# =============== 8. RQ2 ===============
s = new_slide("RQ2: typed hard negatives lose at matched budget",
    "Our main hypothesis was rejected, and we report that as it is. Both models get the same queries, the same positives, 64 "
    "steps and four negatives. T1 uses the four highest-scoring topical negatives, sentences that mention none of the "
    "requested aspects. T2 uses one negative per type of violation: flipped polarity, partial match, another aspect, and so "
    "on. T1 wins on all three seeds, by 0.081, with an interval from 0.049 to 0.113. Four times more training and a 4B "
    "backbone keep the gap, and dropping one negative type recovers only a little. T2 also pulls Recall at 100 down to 0.51, "
    "below the untrained model at 0.64. The most likely reason: a negative for one need is often relevant to a neighbouring "
    "need. A partial match for food positive and service negative is a right answer for food positive alone. On the second "
    "restaurant corpus the order reverses, but the difference is not significant, and that is one seed. [Source: "
    "paper/aspectir/generated/stats.md]")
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
    "Paired-flip asks: when the query's polarity flips, does the sentence follow? A sentence that fits only one of the two flipped queries must be in "
    "the top 10 of that one and not of the other. The hybrid is stronger on topic than BM25 but worse here: 0.028 against 0.056. "
    "The off-the-shelf NLI brings it to 0.206 on T1. The fine-tuned NLI brings it to 0.667, twelve times BM25, and wrong-polarity results in the "
    "top 10 fall from 0.224 to 0.088. What grows is partial matches: 0.387. With polarity mostly solved, sentences that satisfy only one of the two "
    "constraints are the main error left. If asked: part of the jump comes from the fusion setting; the off-the-shelf NLI with the same setting "
    "reaches 0.300 on the hybrid pool, against 0.622 fine-tuned. "
    "[Sources: scripts/eval_ft_pools.py; paper Table 5]")
drop_body(s)
cd = CategoryChartData(); cd.categories = ["BM25", "Hybrid", "T1", "O3", "T2R", "Hybrid + FT", "T1 + FT"]
cd.add_series("Paired-flip accuracy", [0.056, 0.028, 0.083, 0.106, 0.206, 0.622, 0.667])
gf = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.5), Inches(1.15), Inches(6.4), Inches(5.0), cd)
ch = gf.chart; style_chart(ch, 13); ch.has_title = False
ch.value_axis.maximum_scale = 0.8; ch.value_axis.minimum_scale = 0
ch.value_axis.tick_labels.number_format = '0.00'; ch.value_axis.tick_labels.number_format_is_linked = False
ch.plots[0].gap_width = 60
color_points(ch.plots[0].series[0], [GREY, RED, GREY, NAVY, NAVY, FT, FT])
data_labels(ch.plots[0], 13)
text(s, 0.6, 6.15, 6.3, 0.5, "Paired-flip accuracy (strict), test, 180 document–pair items. FT = fine-tuned NLI", size=12, color=QUIET)
table(s, 7.3, 1.35, 5.55, [
    ["Method", "Polarity mismatch@10 ↓", "Partial rate@10 ↓"],
    ["BM25", "0.224", "0.227"],
    ["Hybrid B4", "0.259", "0.274"],
    ["T1", "0.270", "0.282"],
    ["O3", "0.192", "0.288"],
    ["T2R", "0.224", "0.297"],
    ["Hybrid + FT", "**0.087**", "0.356"],
    ["T1 + FT", "**0.088**", "0.387"]], [1.45, 2.2, 1.9], size=13)
text(s, 7.3, 4.75, 5.55, 2.0, [
    "Topical strength alone **halves** polarity sensitivity (hybrid 0.028 vs BM25 0.056).",
    "The fine-tuned NLI raises it to **0.667**, 12× BM25.",
    "Partial matches rise to 0.39: the main error left."], size=15)

# =============== 10. Transfer + parser ===============
s = new_slide("Training is brittle; reranking travels; parsing is the bottleneck",
    "Left, two other review corpora, with nothing tuned on them. The retriever we trained on MAMS gets worse on both, minus 0.061, even on the other "
    "restaurant corpus. The off-the-shelf NLI reranker works on both: 0.175 to 0.461 on restaurants and 0.211 to 0.320 on laptops, over BM25. "
    "Is the fine-tuned NLI just learning MAMS? Its extra gain is: on these corpora it is no better than the off-the-shelf model, 0.409 and 0.319; "
    "neither difference is significant. So fine-tune per domain, and use the off-the-shelf model on a new one. "
    "Right: on 150 paraphrases written by an LLM, which saw only the constraints, the parser recovers 42 percent exactly. With gold constraints O3 rises "
    "from 0.221 to 0.264, so parsing is the next thing to fix. [Sources: paper Table 6; scripts/eval_ft_pools.py; D-016, D-020, D-030]")
drop_body(s)
text(s, 0.6, 1.2, 6, 0.4, "Retriever trained on MAMS (test nDCG@10)", size=14, bold=True, color=NAVY)
table(s, 0.6, 1.7, 5.9, [
    ["Target", "Frozen 0.6B", "+ MAMS adapter", "Δ"],
    ["Laptop-ACOS", "**0.317**", "0.256", "−0.061"],
    ["Restaurant-ACOS", "**0.426**", "0.365", "−0.061"]], [2.0, 1.35, 1.65, 0.9], size=14, tints={1: BAD, 2: BAD})
text(s, 0.6, 3.2, 6, 0.4, "NLI reranking of BM25, tuned on MAMS only (test nDCG@10)", size=14, bold=True, color=NAVY)
table(s, 0.6, 3.65, 5.9, [
    ["Target", "BM25", "Off-the-shelf NLI", "Fine-tuned NLI"],
    ["Laptop-ACOS", "0.211", "**0.320**", "0.319"],
    ["Restaurant-ACOS", "0.175", "**0.461**", "0.409"]], [1.8, 0.9, 1.7, 1.5], size=14, tints={1: GOOD, 2: GOOD})
text(s, 0.6, 5.1, 5.9, 1.5, [
    "Trained retriever: worse on both corpora.",
    "Off-the-shelf NLI: transfers well.",
    "Fine-tuned NLI: no extra gain outside MAMS."], size=15)
text(s, 7.0, 1.2, 6, 0.4, "Teacher-paraphrase track (dev, 150 validated paraphrases)", size=14, bold=True, color=NAVY)
table(s, 7.0, 1.7, 5.85, [
    ["Track", "nDCG@10"],
    ["BM25 on paraphrases", "0.166"],
    ["O3 with own parser", "0.221"],
    ["O3 with gold constraints (analysis only)", "0.264"]], [4.35, 1.5], size=14)
text(s, 7.0, 3.6, 2.4, 1.0, "42%", size=54, bold=True, color=RED)
text(s, 9.3, 3.7, 3.55, 1.2, "exact constraint match on LLM-written queries (templates: all but 27 defective)", size=15)
text(s, 7.0, 4.9, 5.85, 1.2, "The LLM teacher sees only constraints and lexicon aliases, never reviews or qrels; 150 accepted, 48 rejected.",
     size=13, color=QUIET)

# =============== 10b. Evaluation design ===============
s = new_slide("Evaluation design: normal sizes, one known weakness",
    "Is the test set too small? 99 test needs is normal: TREC tracks often use about 50 topics. 400 sentences per split is "
    "small for information retrieval, but it is the official MAMS split. The real weakness is overlap: dev and test share 78 "
    "of 99 constraint combinations, so lambda was chosen on queries very similar to the test ones. We measured the effect. On"
    " the 21 unseen combinations, T2R only ties the frozen 4B model, minus 0.001; on the seen ones it leads by 0.053. A "
    "better design is 5-fold cross-validation split by constraint combination, on one larger collection. We estimate 3 to 4 "
    "GPU hours. [Sources: docs/report.md sections 3.2 and 6.7; src/aspectir/benchmark/build.py]")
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
s = new_slide("Honest limits: seen and unseen constraint combinations",
    "Dev and test share 78 of 99 needs, so we score the 21 needs never seen in dev separately, 42 queries with only 1.4 relevant sentences each. "
    "With the off-the-shelf NLI, T2R's lead over the frozen 4B model disappears there: minus 0.001, against plus 0.053 on seen needs. "
    "The fine-tuned NLI keeps its lead on unseen needs: plus 0.196 over the 4B model, with an interval above zero. Its training pairs are per "
    "aspect and polarity, so a new combination of known aspect-polarity pairs is not new to it. "
    "Other limits: a template bug in 27 test queries (all main results hold without them); relevance comes from labels, and MAMS itself has some "
    "reversed labels; the fine-tuned model learns from the same kind of labels; 99 needs detect differences of about 0.05. "
    "[Sources: paper Table 7 and Section 6.7]")
drop_body(s)
table(s, 0.6, 1.3, 7.2, [
    ["System", "All 198 q", "Seen 156 q", "Unseen 42 q"],
    ["BM25", "0.167", "0.179", "0.122"],
    ["Qwen3-Emb-4B frozen", "0.269", "0.290", "0.190"],
    ["NLI on hybrid", "0.299", "0.319", "0.224"],
    ["T2R", "0.310", "0.343", "0.189"],
    ["Fine-tuned NLI on hybrid", "0.462", "0.486", "0.369"],
    ["Fine-tuned NLI on T1", "**0.495**", "**0.525**", "**0.386**"],
    ["T2R − frozen 4B", "+0.042", "+0.053*", "**−0.001**"],
    ["Fine-tuned on T1 − frozen 4B", "+0.227", "+0.235*", "**+0.196***"]], [2.5, 1.5, 1.6, 1.6], size=14,
    tints={6: GOOD, 7: BAD, 8: GOOD})
text(s, 0.6, 5.2, 7.2, 1.0, "* 95% CI excludes 0. Unseen needs have 1.4 relevant sentences per query (seen: 25.0). With the off-the-shelf NLI no unseen difference is significant; with the fine-tuned NLI, its lead over the frozen 4B is.",
     size=13, color=QUIET)
bullets_list = [
    "Template defect: 27/198 test queries say “praising” for negative or neutral needs; all primary results hold without them",
    "Relevance comes from labels (some MAMS labels are reversed); human audit not yet done",
    "The fine-tuned NLI learns from the same kind of labels; its extra gain disappears on other corpora",
    "Dev/test share 78/99 signatures; 99 needs detect differences of ≈0.05",
    "Dev did not predict that T1 beats the hybrid pool (0.470 vs 0.475)",
]
text(s, 8.2, 1.3, 4.7, 0.4, "Other limits", size=15, bold=True, color=NAVY)
tb = text(s, 8.2, 1.75, 4.7, 4.8, bullets_list, size=15)
for p in tb.text_frame.paragraphs:
    pPr = p._p.get_or_add_pPr()
    pPr.set("marL", "228600"); pPr.set("indent", "-228600")
    bu = etree.SubElement(pPr, qn("a:buChar")); bu.set("char", "•")
    p.space_after = Pt(8)

# =============== 11b. Demo guide, then Solr results ===============
s = new_slide("Live demo: four ways to search the same reviews",
    "Now let me show it running. The whole pipeline runs inside Apache Solr. We search the same test reviews in four ways. "
    "Keyword AND needs every query word in one sentence. BM25 ranks by matching words. The last two take BM25's top 100 and "
    "re-rank them by opinion, first with the original NLI model, then with the one we fine-tuned. We will try two queries. A "
    "green tick means the sentence satisfies every condition, according to the gold labels. [Switch to the browser: "
    "http://127.0.0.1:8000. The full demo script is in the presentation script document.]")
drop_body(s)
modes = [("Keyword AND", ["every query word", "must appear"], None, GREY),
         ("BM25", ["ranks by", "matching words"], None, GREY),
         ("BM25 + original NLI", ["re-ranks the top 100", "by opinion"], TINT, NAVY),
         ("BM25 + fine-tuned NLI", ["same, with the model", "we trained"], GOOD, FT)]
for i, (n, ls, fill, line) in enumerate(modes):
    label_box(s, 0.6 + i * 3.1, 1.35, 2.85, 1.5, n, ls, fill=fill, line=line, lw=1.75, name_size=17, size=15)
for i, (tag, q_, cond, watch) in enumerate([
        ("1", "“Great food but poor service.”", "food +  AND  service −", "Two conditions: does the sentence satisfy both?"),
        ("2", "“The waiter was rude.”", "staff −", "One condition: does the ranking find it in other words?")]):
    y = 3.3 + i * 1.45
    box(s, 0.6, y, 12.15, 1.2, fill=ROW, line=None)
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(0.85), Inches(y + 0.25), Inches(0.7), Inches(0.7))
    c.fill.solid(); c.fill.fore_color.rgb = NAVY; c.line.fill.background(); c.shadow.inherit = False
    c.text_frame.text = tag
    r = c.text_frame.paragraphs[0].runs[0]; r.font.size = Pt(20); r.font.bold = True; r.font.color.rgb = WHITE
    c.text_frame.paragraphs[0].alignment = PP_ALIGN.CENTER
    text(s, 1.85, y + 0.12, 5.3, 0.5, q_, size=20, bold=True, color=NAVY)
    text(s, 1.85, y + 0.65, 5.3, 0.45, cond, size=16, color=QUIET)
    text(s, 7.4, y, 5.2, 1.2, watch, size=17, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 6.25, 12.15, 0.45, "On the page:  ✓ = the gold labels satisfy every condition   ·   ✗ = at least one condition fails",
     size=15, color=QUIET)

s = new_slide("Apache Solr demo: keyword AND vs BM25 vs opinion re-rank",
    "That was two queries. This is the whole test set, 198 queries. Keyword AND scores zero, BM25 0.141, the original NLI "
    "0.301, and the fine-tuned one 0.423. No model runs at search time: each sentence is stored in Solr with its opinion "
    "scores already computed, 54 numbers per sentence, and Solr's own re-rank query uses them. It returns the same top ten as"
    " our Python code on all 198 queries. These numbers are lower than our best result, 0.495, because the demo starts from "
    "Solr's BM25, not from our fine-tuned retriever. [If the live demo fails, tell the story from the screenshot. Sources: "
    "demo/solr/, D-026, D-029]")
drop_body(s)
pic = s.shapes.add_picture(str(ROOT / "demo" / "solr" / "screenshot_waiter.png"), Inches(0.5), Inches(1.2), width=Inches(7.6))
pic.line.color.rgb = GREY; pic.line.width = Pt(0.75)
text(s, 0.5, 1.2 + 7.6 * 900 / 1600 + 0.08, 7.6, 0.6,
     ["Relevant in the top 10 (BM25 · off-the-shelf NLI · fine-tuned NLI):",
      "“The waiter was rude.”  **4 · 7 · 10**      “Great food but poor service.”  **1 · 6 · 6**"],
     size=13, color=QUIET)
text(s, 8.45, 1.2, 4.45, 0.4, "Solr-backed evaluation (test)", size=15, bold=True, color=NAVY)
table(s, 8.45, 1.65, 4.45, [
    ["Solr mode", "nDCG@10"],
    ["Keyword AND (mm=100%)", "0.000"],
    ["BM25 (q.op=OR)", "0.141"],
    ["+ off-the-shelf NLI (rq)", "0.301"],
    ["+ fine-tuned NLI (rq)", "**0.423**"]], [3.15, 1.3], size=13, tints={1: BAD, 4: GOOD})
text(s, 8.45, 3.85, 4.45, 3.0, [
    "800 sentences; NLI scores stored as 54 float fields, so no model runs at query time",
    "Re-rank inside Solr: rq={!rerank reRankDocs=100} + a function query over the fields",
    "Same top 10 as our Python fusion on 198/198 queries",
    "Aggregation and λ chosen on dev, test run once"], size=13)

# =============== 12. Takeaways ===============
s = new_slide("Takeaways",
    "Let me finish with three takeaways. One: the right signal beats a big model. A small retriever plus a small opinion "
    "checker scores 0.310, against 0.269 for a 4-billion-parameter model. With the checker fine-tuned, it reaches 0.495. Two:"
    " for training the retriever, simple wrong examples worked better than tricky ones. We expected the opposite. Three: "
    "train the checker, not the retriever. Fine-tuning the retriever added only 0.020, which is not significant. Fine-tuning "
    "the checker added 0.185. That extra gain holds on MAMS but not on the two other collections; there, the off-the-shelf "
    "checker is the one to use. So, back to our first query, \"great food but poor service\": keyword search found one right "
    "answer in the top ten. Checking each opinion found six.")
drop_body(s)
cards = [("1", "Right signal beats big model",
          "0.6B retriever + 0.14B NLI reranker: 0.310 vs frozen 4B 0.269; with the NLI fine-tuned, 0.495."),
         ("2", "Topical beats typed negatives",
          "Tricky wrong examples lose by 0.081 on MAMS (3 seeds, 4B too) and hurt recall. Reversed, but not significant, on a second restaurant corpus."),
         ("3", "Train the checker, not the retriever",
          "Retriever fine-tuning: +0.020 and negative transfer. NLI fine-tuning: +0.185 on MAMS, no extra gain elsewhere. Generic reranker fine-tuning: worse.")]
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

text(s, 0.6, 6.15, 12.15, 0.6, "“Great food but poor service”, right answers in Solr's top 10:  keyword ranking **1**  →  opinion check **6**",
     size=18, color=NAVY, align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)

# =============== 13. Progress & next steps ===============
s = new_slide("What we did and what comes next",
    "On the left is what we finished: the benchmark, more than ten systems, the training study, the fine-tuned checker, the "
    "Solr demo and the report. On the right is what is missing. The first item is the most important: a learned query parser."
    " Our rules get only 42 percent of freely worded queries exactly right. Second, the checker should learn to say \"this "
    "aspect is not mentioned\". Third, we want to train it on more than one domain. And our relevance comes from dataset "
    "labels, so a human check is still to do.")
drop_body(s)
text(s, 0.6, 1.2, 6, 0.45, "Done", size=20, bold=True, color=NAVY)
done = ["Audited benchmark (MAMS + 2 ACOS corpora)",
        "10+ systems: BM25, dense, hybrid, generic and NLI rerankers",
        "Negative-sampling study: 3 seeds, ablations, 4B, 4× budget",
        "NLI reranker fine-tuned (0.495) and tested on ACOS",
        "Apache Solr demo with a Solr-backed evaluation",
        "ACL-style report; every number from a run file"]
remaining = ["Learned query parser (42% on free wording)",
             "Teach the NLI model when an aspect is absent",
             "Fine-tune the NLI model on several domains",
             "Human qrel audit (30 min) → Cohen's kappa",
             "Fix the “praising” template and re-run",
             "Signature-disjoint 5-fold CV evaluation"]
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
text(s, 7.0, 1.2, 6, 0.45, "Next", size=20, bold=True, color=NAVY)
checklist(7.0, remaining, "→", NAVY)

# ---- general topic, then the "why" slide, before the contents ----
sldIdLst.remove(why_id)
sldIdLst.insert(1, why_id)
sldIdLst.remove(general_id)
sldIdLst.insert(1, general_id)

# ---- move thank-you slide to the end ----
[sl for sl in prs.slides if sl.slide_id == thanks_id.id][0].notes_slide.notes_text_frame.text = (
    "That's the end of our presentation. Thank you for listening. The code and the report are on GitHub, and we're happy to take your questions.")
sldIdLst.remove(thanks_id)
sldIdLst.append(thanks_id)
prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
