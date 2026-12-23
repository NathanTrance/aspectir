"""Build the 5-minute progress-update deck from the slide template.

Usage: python scripts/build_slides_short.py TEMPLATE.pptx OUT.pptx

Slides: title, task + benchmark, approach, results, Solr demo, learned + next, thanks,
then two appendix slides.
Numbers match paper/aspectir (MAMS-ACSA test, nDCG@10). Template setup and
drawing helpers follow scripts/build_slides.py.
"""
import copy, re, sys
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.chart.data import CategoryChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION
from pptx.oxml.ns import qn
from lxml import etree

SRC, OUT = sys.argv[1], sys.argv[2]

NAVY = RGBColor(0x00, 0x37, 0x6F)
INK = RGBColor(0x22, 0x22, 0x22)
QUIET = RGBColor(0x5F, 0x67, 0x73)
RED = RGBColor(0xC0, 0x00, 0x00)
GREEN = RGBColor(0x2E, 0x7D, 0x32)
GREY = RGBColor(0xA6, 0xAE, 0xB8)
DARK = RGBColor(0x40, 0x40, 0x40)
GOOD = RGBColor(0xE2, 0xEF, 0xDA)
BAD = RGBColor(0xFC, 0xE4, 0xE4)
TINT = RGBColor(0xE8, 0xEE, 0xF6)
HDR = RGBColor(0x1F, 0x38, 0x64)
ROW = RGBColor(0xF2, 0xF5, 0xFA)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FT = RGBColor(0x0B, 0x6E, 0x4F)      # fine-tuned opinion check (D-027)
import pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]

prs = Presentation(SRC)
slides = list(prs.slides)
layout = slides[1].slide_layout                      # "Section Header": navy title band + body
sldnum_xml = None
for sh in slides[1].shapes:
    if sh.is_placeholder and sh.placeholder_format.idx == 12:
        sldnum_xml = copy.deepcopy(sh._element)


def set_runs(shape, lines):
    paras = shape.text_frame.paragraphs
    for p, line in zip(paras, lines):
        p.runs[0].text = line
        for r in p.runs[1:]:
            r._r.getparent().remove(r._r)
    for p in paras[len(lines):]:
        p._p.getparent().remove(p._p)


# ---- title slide (keep template art, swap words) ----
t1, t2 = [sh for sh in slides[0].shapes if sh.has_text_frame and sh.text_frame.text.strip()][:2]
set_runs(t1, ["Aspect-sentiment opinion retrieval"])
set_runs(t2, ["Web Mining — short presentation", "Group 1"])
slides[0].notes_slide.notes_text_frame.text = (
    "Em chào thầy và các bạn. Em xin cập nhật nhanh tiến độ đồ án Web Mining: tìm câu review "
    "theo ràng buộc khía cạnh – cảm xúc.")

# ---- keep only the title and thank-you slides from the template ----
keep = {0, 17}
sldIdLst = prs.slides._sldIdLst
for i, sldId in enumerate(list(sldIdLst)):
    if i not in keep:
        prs.part.drop_rel(sldId.rId)
        sldIdLst.remove(sldId)
thanks_id = list(sldIdLst)[-1]
list(prs.slides)[-1].notes_slide.notes_text_frame.text = "Em xin cảm ơn thầy và các bạn đã lắng nghe."


# ---------------- helpers ----------------
def new_slide(title, notes):
    s = prs.slides.add_slide(layout)
    s.shapes.title.text = title
    if sldnum_xml is not None:
        s.shapes._spTree.append(copy.deepcopy(sldnum_xml))
    s.notes_slide.notes_text_frame.text = notes
    for ph in [p for p in s.placeholders if p.placeholder_format.idx == 13]:
        ph._element.getparent().remove(ph._element)
    return s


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
        for k, part in enumerate(line.split("**")):
            if not part:
                continue
            r = p.add_run()
            r.text = part
            r.font.size = Pt(size)
            r.font.bold = bold or (k % 2 == 1)
            r.font.italic = italic
            r.font.color.rgb = color
    return tb


def box(s, x, y, w, h, fill=None, line=GREY, lw=1.25):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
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


def label_box(s, x, y, w, h, name, lines, fill=None, line=GREY, lw=1.25, name_size=16, size=14):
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
            te = etree.SubElement(c.line._get_or_add_ln(), qn("a:tailEnd"))
            te.set("type", "triangle"); te.set("w", "med"); te.set("len", "med")


def dot(s, x, y, d, label, fill, size=14):
    c = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(d), Inches(d))
    c.fill.solid(); c.fill.fore_color.rgb = fill; c.line.fill.background(); c.shadow.inherit = False
    tf = c.text_frame
    tf.text = label
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.runs[0]; r.font.size = Pt(size); r.font.bold = True; r.font.color.rgb = WHITE
    return c


# =============== 2. Motivation + task + benchmark ===============
s = new_slide("Why: people search reviews for opinions, not topics",
    "Trước hết là động lực. Khi chọn một nhà hàng hay một chiếc laptop, mình thường đọc review, nhưng mỗi nơi có hàng trăm review, "
    "và người đọc chỉ quan tâm vài khía cạnh cụ thể: ví dụ đi ăn với khách quan trọng thì cần biết phục vụ có tốt không. "
    "Khó ở chỗ review thường lẫn lộn: cùng một câu có thể khen khía cạnh này và chê khía cạnh khác. Điểm sao trung bình gộp hết các ý kiến đó lại, "
    "còn tìm kiếm theo từ khóa chỉ khớp từ, không phân biệt khen hay chê. Nhu cầu này có ở cả người dùng lẫn chủ cửa hàng, "
    "ví dụ nhà hàng muốn tìm mọi review chê phục vụ để biết cần cải thiện gì. Về mặt nghiên cứu, mô hình truy hồi được huấn luyện cho độ liên quan chủ đề, "
    "còn mô hình phân tích cảm xúc theo khía cạnh thì phân loại từng câu chứ không tìm kiếm; bài toán của em nằm giữa hai mảng đó. "
    "Ví dụ với truy vấn 'great food but poor service': chỉ câu đầu thỏa cả hai ràng buộc; câu thứ hai khen luôn phục vụ, câu thứ ba không nhắc đồ ăn, "
    "nhưng chúng chứa đúng các từ khóa nên dễ bị xếp cao. Vì chưa có benchmark sẵn, em tự dựng từ nhãn gold của bộ MAMS: tập test có 99 nhu cầu, "
    "198 truy vấn và 400 câu review; một câu chỉ được tính là liên quan khi thỏa mọi ràng buộc.")
why = [("Reviews are many and mixed:", "one sentence can praise one aspect and criticise another"),
       ("Star ratings", "average these opinions away"),
       ("Keyword search", "matches words, not opinions")]
cw = (12.25 - 2 * 0.25) / 3
for i, (head, rest) in enumerate(why):
    x = 0.6 + i * (cw + 0.25)
    box(s, x, 1.2, cw, 0.78, fill=TINT, line=None)
    text(s, x + 0.15, 1.2, cw - 0.3, 0.78, "**" + head + "** " + rest, size=14, anchor=MSO_ANCHOR.MIDDLE)
text(s, 0.6, 2.15, 7.0, 0.35, "Example query", size=13, color=QUIET, bold=True)
box(s, 0.6, 2.5, 7.0, 0.65, fill=WHITE, line=NAVY, lw=1.5)
text(s, 0.75, 2.53, 6.7, 0.6, "“Great food but poor service”   →   food +  AND  service −",
     size=17, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
cands = [
    ("The food was delicious but the service was terrible.", "Relevant: both hold", GOOD, GREEN),
    ("Great food and very attentive service.", "Not relevant: service is positive", BAD, RED),
    ("Poor service, but the music was great.", "Not relevant: food is not mentioned", BAD, RED),
]
yy = 3.3
for sent, verdict, fill, vc in cands:
    box(s, 0.6, yy, 7.0, 0.86, fill=fill, line=None)
    text(s, 0.75, yy + 0.05, 6.7, 0.4, sent, size=15)
    text(s, 0.75, yy + 0.45, 6.7, 0.36, verdict, size=13, color=vc, bold=True)
    yy += 0.96
box(s, 8.1, 2.15, 4.75, 4.07, fill=TINT, line=None)
text(s, 8.35, 2.25, 4.3, 0.42, "Our benchmark", size=18, bold=True, color=NAVY)
text(s, 8.35, 2.65, 4.3, 0.6, "built from the gold aspect–sentiment labels of MAMS", size=13, color=QUIET)
for k, (num, lab) in enumerate([("99", "test information needs"), ("198", "test queries"),
                                ("400", "review sentences to search")]):
    y = 3.25 + k * 0.68
    text(s, 8.35, y, 1.5, 0.62, num, size=28, bold=True, color=NAVY, anchor=MSO_ANCHOR.MIDDLE)
    text(s, 9.55, y, 3.2, 0.62, lab, size=15, anchor=MSO_ANCHOR.MIDDLE)
text(s, 8.35, 5.4, 4.3, 0.7, "A sentence counts only if **every** constraint holds.", size=14)

# =============== 3. Approach ===============
s = new_slide("Approach: retrieve by topic, then check each opinion",
    "Cách làm có hai bước. Bước một lấy 100 câu ứng viên theo chủ đề bằng BM25 kết hợp dense retriever. "
    "Bước hai tách truy vấn thành ràng buộc, rồi dùng một mô hình NLI nhỏ có sẵn kiểm tra từng ràng buộc, "
    "ví dụ câu 'The service was bad.' có suy ra được từ review hay không. Cuối cùng trộn điểm chủ đề với điểm ý kiến. "
    "Ngoài ra, em còn fine-tune retriever 0,6 tỷ tham số ở bước một bằng LoRA, trên tập train, để trả lời câu hỏi nghiên cứu chính: nếu huấn luyện với hard negative chọn theo đúng ràng buộc bị vi phạm, ví dụ câu chê đồ ăn khi truy vấn cần khen, thì retriever có tự học được ràng buộc không? Em so sánh với negative theo chủ đề đơn giản, cùng ngân sách huấn luyện; kết quả em sẽ nói ở phần bài học.")
bw, bh, gap, x0, y0 = 2.75, 1.35, 0.45, 0.6, 1.55
xs = [x0 + i * (bw + gap) for i in range(4)]
label_box(s, xs[0], y0, bw, bh, "Query", ["“great food but", "poor service”"])
label_box(s, xs[1], y0, bw, bh, "1. Find candidates", ["BM25 + dense retriever", "top-100 by topic"])
label_box(s, xs[2], y0, bw, bh, "2. Check each opinion", ["“The food was good.”", "“The service was bad.”"],
          fill=TINT, line=NAVY, lw=2)
label_box(s, xs[3], y0, bw, bh, "3. Final ranking", ["topic score", "+ opinion score"])
for i in range(3):
    arrow(s, [(xs[i] + bw + 0.04, y0 + bh / 2), (xs[i + 1] - 0.04, y0 + bh / 2)])
py = 3.45
label_box(s, xs[0], py, bw, 1.15, "Query parser", ["food +, service −"])
arrow(s, [(xs[0] + bw / 2, y0 + bh), (xs[0] + bw / 2, py)])
mid2 = xs[2] + bw / 2
arrow(s, [(xs[0] + bw, py + 0.575), (mid2, py + 0.575), (mid2, y0 + bh)])
text(s, xs[1] + 0.15, py + 0.17, 2.6, 0.35, "constraints", size=13, color=QUIET)
box(s, 0.6, 5.0, 12.15, 1.15, fill=TINT, line=None)
text(s, 0.8, 5.08, 11.8, 1.0, [
    "**Opinion check:** a small NLI model (0.14B) asks whether each statement follows from the review (later fine-tuned).",
    "**Fine-tuning experiment:** we also fine-tuned the 0.6B retriever (LoRA) to test whether training with "
    "negatives typed by the violated constraint teaches it opinions, against simple topical negatives."], size=15)

# =============== 4. Results ===============
s = new_slide("Results: the opinion check gives the biggest gain",
    "Kết quả trên tập test của MAMS, thước đo nDCG@10. BM25 đạt 0,167. Thêm bước kiểm tra ý kiến bằng NLI "
    "đưa hybrid từ 0,252 lên 0,299, và trên retriever 0,6B đã fine-tune đạt 0,310, hơn BM25 khoảng 86%. "
    "Pipeline nhỏ này vượt mô hình embedding 4B đóng băng (0,269), nhưng lợi thế đó đến từ các loại truy vấn "
    "đã gặp khi tinh chỉnh; trên loại truy vấn mới thì hai bên ngang nhau.")
cats = ["BM25", "Dense retriever (0.6B)", "Hybrid (BM25 + dense)", "Frozen 4B embedding model",
        "Hybrid + opinion check", "Fine-tuned 0.6B + opinion check", "Hybrid + fine-tuned check",
        "Fine-tuned 0.6B + fine-tuned check"]
vals = [0.1670, 0.2215, 0.2516, 0.2685, 0.2986, 0.3102, 0.4615, 0.4954721]
cd = CategoryChartData(); cd.categories = cats; cd.add_series("Test nDCG@10", vals)
gf = s.shapes.add_chart(XL_CHART_TYPE.BAR_CLUSTERED, Inches(0.5), Inches(1.2), Inches(8.2), Inches(5.0), cd)
ch = gf.chart
ch.font.size = Pt(13); ch.font.color.rgb = INK; ch.has_legend = False; ch.has_title = False
va = ch.value_axis
va.has_major_gridlines = True
va.major_gridlines.format.line.color.rgb = RGBColor(0xE3, 0xE6, 0xEA)
va.format.line.fill.background()
va.tick_labels.font.color.rgb = QUIET; va.tick_labels.font.size = Pt(12)
va.maximum_scale = 0.55; va.minimum_scale = 0
va.tick_labels.number_format = '0.00'; va.tick_labels.number_format_is_linked = False
ca = ch.category_axis
ca.format.line.color.rgb = GREY; ca.tick_labels.font.size = Pt(13); ca.has_major_gridlines = False
plot = ch.plots[0]
plot.gap_width = 55
for i, c in enumerate([GREY, GREY, GREY, DARK, NAVY, NAVY, FT, FT]):
    pt = plot.series[0].points[i]
    pt.format.fill.solid(); pt.format.fill.fore_color.rgb = c; pt.format.line.fill.background()
plot.has_data_labels = True
dl = plot.data_labels
dl.number_format = '0.000'; dl.number_format_is_linked = False
dl.font.size = Pt(13); dl.font.color.rgb = INK; dl.position = XL_LABEL_POSITION.OUTSIDE_END
text(s, 0.6, 6.25, 8.0, 0.4, "MAMS test set, nDCG@10 (higher is better)", size=13, color=QUIET)
text(s, 9.1, 1.3, 3.8, 0.9, "+86%", size=44, bold=True, color=NAVY)
text(s, 9.1, 2.15, 3.8, 0.8, "off-the-shelf check on the fine-tuned retriever, over BM25 (0.310 vs 0.167)", size=15)
text(s, 9.1, 3.1, 3.8, 0.9, "0.495", size=44, bold=True, color=FT)
text(s, 9.1, 3.95, 3.8, 1.1, "after also fine-tuning the check on the training labels: +0.185, also on new query types*", size=15)
text(s, 9.1, 5.15, 3.8, 1.0, "Both beat a frozen 4B embedding model (0.269) that is 5× larger", size=15)
text(s, 9.1, 6.05, 3.8, 0.6, "* same kind of labels that define relevance; no extra gain on two other corpora", size=12, color=QUIET, italic=True)

# =============== 5. Solr demo ===============
s = new_slide("Live demo on Apache Solr", "")
pic = s.shapes.add_picture(str(ROOT / "demo" / "solr" / "screenshot_waiter.png"), Inches(0.5), Inches(1.2), width=Inches(8.0))
pic.line.color.rgb = GREY; pic.line.width = Pt(0.75)
text(s, 0.5, 1.2 + 8.0 * 900 / 1600 + 0.1, 8.0, 0.5,
     "“The waiter was rude.”  Relevant in the top 10: BM25 4 · original check 7 · fine-tuned check 10",
     size=13, color=QUIET)
text(s, 8.85, 1.2, 4.05, 0.45, "Inside Solr", size=20, bold=True, color=NAVY)
text(s, 8.85, 1.75, 4.05, 2.4, [
    "800 review sentences, each with its opinion scores stored as fields",
    "Solr's BM25 finds candidates; Solr's re-rank query re-orders the top 100 by the opinion fields",
    "No model runs at search time"], size=15)
text(s, 8.85, 4.2, 4.05, 0.45, "Test nDCG@10 in Solr", size=15, bold=True, color=NAVY)
text(s, 8.85, 4.6, 4.05, 2.0, [
    "Keyword AND: **0.000** (no results)",
    "BM25: **0.141**",
    "+ original check: **0.301**",
    "+ fine-tuned check: **0.423**"], size=15)

# =============== 6. Learned + next ===============
s = new_slide("What we learned and what we did next",
    "Bài học: kiểm tra từng ràng buộc quan trọng hơn kích thước mô hình. Hard negative chọn theo ràng buộc bị vi phạm "
    "lại không giúp; negative chủ đề đơn giản huấn luyện tốt hơn. Giới hạn hiện tại: truy vấn sinh từ template, "
    "nhãn liên quan lấy từ nhãn ABSA, và loại truy vấn mới khó hơn. Việc tiếp theo: kiểm tra nhãn thủ công, "
    "sửa một template truy vấn rồi chạy lại, đánh giá trên loại truy vấn chưa gặp, và làm parser truy vấn tốt hơn.")
text(s, 0.6, 1.2, 6.2, 0.45, "What we learned", size=20, bold=True, color=NAVY)
learned = [("1", "Checking each constraint matters more than model size."),
           ("2", "Constraint-typed negatives did not teach the retriever opinions; simple topical negatives trained better."),
           ("3", "Training the opinion check worked (+0.185); training a generic reranker made it worse.")]
yy = 1.8
for num, body in learned:
    dot(s, 0.6, yy, 0.55, num, NAVY, size=16)
    text(s, 1.35, yy - 0.15, 5.3, 0.85, body, size=16, anchor=MSO_ANCHOR.MIDDLE)
    yy += 1.3
text(s, 7.2, 1.2, 5.6, 0.45, "Since the progress update", size=20, bold=True, color=NAVY)
done_ = ["Fine-tuned the NLI check: 0.310 → 0.495", "Apache Solr demo with a Solr-backed evaluation"]
yy = 1.8
for item in done_:
    dot(s, 7.2, yy + 0.065, 0.42, "✓", GREEN, size=13)
    text(s, 7.8, yy - 0.15, 5.0, 0.75, item, size=16, anchor=MSO_ANCHOR.MIDDLE)
    yy += 0.8
text(s, 7.2, 3.55, 5.6, 0.45, "Next steps", size=20, bold=True, color=NAVY)
nxt = ["A learned query parser (42% exact on free wording)",
       "Teach the check when an aspect is absent; train it on more domains",
       "Human check of the relevance labels"]
yy = 4.15
for item in nxt:
    dot(s, 7.2, yy + 0.065, 0.42, "→", DARK, size=13)
    text(s, 7.8, yy - 0.15, 5.0, 0.75, item, size=16, anchor=MSO_ANCHOR.MIDDLE)
    yy += 0.8


# ---- move thank-you slide to the end ----
sldIdLst.remove(thanks_id)
sldIdLst.append(thanks_id)

# =============== Appendix (after thank-you): datasets ===============
s = new_slide("Appendix: datasets", "")
cards = [("MAMS-ACSA", "main benchmark + training",
          "Restaurant reviews (official splits). Every sentence mentions ≥ 2 aspects; 646 of 3,949 mix positive "
          "and negative. 8 categories (food, service, staff, …) × positive / neutral / negative."),
         ("Restaurant-ACOS", "replication",
          "A second restaurant corpus (SemEval-2016) with aspect–category–opinion–sentiment labels; "
          "used to re-run the training comparison."),
         ("Laptop-ACOS", "new domain, never trained on",
          "Laptop reviews with the same label format; tests whether a restaurant-trained model transfers.")]
for i, (name, role, desc) in enumerate(cards):
    y = 1.2 + i * 1.62
    box(s, 0.6, y, 5.2, 1.48, fill=TINT, line=None)
    text(s, 0.8, y + 0.08, 4.9, 0.4, "**" + name + "**  ·  " + role, size=15, color=NAVY)
    text(s, 0.8, y + 0.48, 4.9, 0.95, desc, size=13)
rows = [["Corpus", "Split", "Sentences", "Needs", "Queries", "Qrels"],
        ["MAMS-ACSA", "train", "3,149", "160", "320", "31,220"],
        ["", "dev", "400", "99", "198", "3,884"],
        ["", "test", "400", "99", "198", "3,958"],
        ["Rest.-ACOS", "train", "1,512", "53", "106", "8,192"],
        ["", "test", "580", "45", "90", "3,004"],
        ["Laptop-ACOS", "train", "2,894", "149", "298", "13,662"],
        ["", "test", "814", "93", "186", "3,794"]]
colw = [1.55, 0.8, 1.15, 0.85, 0.95, 1.05]
gf = s.shapes.add_table(len(rows), len(colw), Inches(6.2), Inches(1.2), Inches(sum(colw)), Inches(0.42 * len(rows)))
tbl = gf.table
for j, w in enumerate(colw):
    tbl.columns[j].width = Inches(w)
for i, row in enumerate(rows):
    tbl.rows[i].height = Inches(0.42)
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.margin_top = cell.margin_bottom = Emu(36576)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = HDR if i == 0 else (TINT if i in (1, 2, 3) else ROW)
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.RIGHT
        r = p.add_run(); r.text = val
        r.font.size = Pt(13); r.font.bold = (i == 0) or (j == 0 and val != "")
        r.font.color.rgb = WHITE if i == 0 else INK
text(s, 6.2, 4.75, 6.4, 1.5, [
    "**Need:** one aspect–sentiment combination, e.g. food + & service −.",
    "**Queries:** each need is written as 2 template queries.",
    "**Qrel:** a (query, relevant sentence) pair; relevant = every condition holds."], size=13)
text(s, 6.2, 6.2, 6.4, 0.4, "Systems rank the whole split; ACOS dev splits are used only for tuning.", size=12,
     color=QUIET, italic=True)
# =============== Appendix 2: how queries and labels are built ===============
s = new_slide("Appendix: how queries and relevance labels are built", "")
rows = [["Query type", "Example need", "Template 1", "Template 2"],
        ["Aspect only", "food", "Find reviews mentioning food.", "Reviews with opinions about food."],
        ["One aspect + sentiment", "food +", "Find reviews with positive opinions about food.", "positive food"],
        ["Two aspects, same", "food + & service +", "Find positive food and positive service.", "Reviews praising both food and service."],
        ["Two aspects, conflict", "food + & service −", "Great food but poor service.", "Find food praised while service is criticized."]]
colw = [2.3, 2.0, 4.0, 3.95]
gf = s.shapes.add_table(len(rows), len(colw), Inches(0.6), Inches(1.2), Inches(sum(colw)), Inches(0.5 * len(rows)))
tbl = gf.table
for j, w in enumerate(colw):
    tbl.columns[j].width = Inches(w)
for i, row in enumerate(rows):
    tbl.rows[i].height = Inches(0.5)
    for j, val in enumerate(row):
        cell = tbl.cell(i, j)
        cell.margin_top = cell.margin_bottom = Emu(36576)
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        cell.fill.solid()
        cell.fill.fore_color.rgb = HDR if i == 0 else ROW
        cell.text_frame.word_wrap = True
        r = cell.text_frame.paragraphs[0].add_run(); r.text = val
        r.font.size = Pt(13); r.font.bold = (i == 0) or j == 0
        r.font.color.rgb = WHITE if i == 0 else INK
text(s, 0.6, 3.95, 6.0, 0.4, "Worked example (MAMS test)", size=15, bold=True, color=NAVY)
box(s, 0.6, 4.35, 6.0, 1.3, fill=GOOD, line=None)
text(s, 0.75, 4.42, 5.7, 1.2, [
    "Query: “Great food but poor service.”  →  food + AND service −",
    "Relevant (1 of 10 in test): “The food was good, but it’s not worth the wait — or the lousy service.”",
    "Gold labels: food positive, service negative ✓"], size=13)
text(s, 6.95, 3.95, 5.9, 0.4, "Rules", size=15, bold=True, color=NAVY)
text(s, 6.95, 4.35, 5.9, 1.9, [
    "• Relevant only if **every** condition holds in the gold labels; a partial match is not relevant.",
    "• Same-aspect conflicts (food + & food −) are excluded.",
    "• Needs with no relevant sentence in a split are dropped.",
    "• Staff and service are separate categories."], size=13)

# ---- speaker notes: English, from docs/presentation_script_5min.md ----
import pathlib
_md = pathlib.Path(__file__).resolve().parents[1].joinpath("docs", "presentation_script_5min.md").read_text(encoding="utf-8")
_body = _md.split("## Likely questions")[0]
_parts = re.split(r"^## Slide \d+ — .*$", _body, flags=re.M)[1:]
_notes = [re.sub(r"\*\*|\*", "", t).replace("---", "").strip() for t in _parts]
for _sl, _n in zip(prs.slides, _notes):
    _sl.notes_slide.notes_text_frame.text = _n

prs.save(OUT)
print("saved", OUT, len(prs.slides), "slides")
