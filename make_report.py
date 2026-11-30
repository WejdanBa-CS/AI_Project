"""
Builds the submission material for the K-Means project from ONE run of the
program, so the report, the tables and the screenshots always agree:

    output.txt                  full console output of the program
    screenshots/*.png           terminal screenshots of every part of the output
    figures/*.png               charts used in the report
    Group3_KMeans_Customer_Segmentation_Report.pdf

Run:  .venv/bin/python make_report.py
"""

import contextlib
import io
import os
import platform
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "mpl"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image as PILImage, ImageDraw, ImageFont
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (Image, KeepTogether, PageBreak, Paragraph,
                                Preformatted, SimpleDocTemplate, Spacer, Table,
                                TableStyle)

import kmeans_customer_segmentation as km

ROOT = Path(__file__).resolve().parent
SCREENSHOTS = ROOT / "screenshots"
FIGURES = ROOT / "figures"
PDF_PATH = ROOT / "Group3_KMeans_Customer_Segmentation_Report.pdf"
PROGRAM = "kmeans_customer_segmentation.py"

STUDENTS = [
    ("445804653", "Sarah Fahad Akala"),
    ("445803604", "Afnan Hamdan"),
    ("444815625", "Rania Mohammed"),
    ("444820762", "Wejdan Bandar Alamri"),
    ("443806611", "Ruba Ali Al-asiri"),
]
GROUP = "3"
TOPIC = "Customer Segmentation using K-Means Clustering"

TEAL = colors.HexColor("#7cc6d4")
DARK = colors.HexColor("#1f3b57")
LIGHT = colors.HexColor("#eef7f9")
CLUSTER_COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                  "#8c564b", "#e377c2", "#7f7f7f"]

MPL_FONTS = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
MONO_FONT = "/System/Library/Fonts/Menlo.ttc"
if not Path(MONO_FONT).exists():
    MONO_FONT = str(MPL_FONTS / "DejaVuSansMono.ttf")


# ---------------------------------------------------------------------------
# 1) Run the program once and capture the output of every part
# ---------------------------------------------------------------------------

def capture(func, *args):
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        value = func(*args)
    return buffer.getvalue(), value


def run_program():
    api_key = km.get_api_key()
    text1, part1 = capture(km.part1_segment_customers)
    text2, k_rows = capture(km.part2_compare_k)
    text3, elbow = capture(km.part3_elbow_method)
    text4, scaling = capture(km.part4_scalability)
    text5, _ = capture(km.part5_analysis, k_rows, elbow, scaling)
    text6, ai = capture(km.part6_ai_insights, elbow, api_key)
    texts = [text1, text2, text3, text4, text5, text6]
    (ROOT / "output.txt").write_text(
        f"$ python3 {PROGRAM}\n" + "".join(texts), encoding="utf-8")
    return texts, {"part1": part1, "k_rows": k_rows, "elbow": elbow,
                   "scaling": scaling, "ai": ai}


# ---------------------------------------------------------------------------
# 2) Terminal screenshots
# ---------------------------------------------------------------------------

def render_terminal(text, path, show_command):
    lines = text.rstrip("\n").split("\n")
    if show_command:
        lines = [f"wejdan@MacBook project % python3 {PROGRAM}"] + lines

    font = ImageFont.truetype(MONO_FONT, 26)
    char_w = font.getlength("M")
    line_h, pad, bar_h = 36, 34, 58
    cols = max(76, max(len(line) for line in lines))
    width = int(cols * char_w + 2 * pad)
    height = int(bar_h + len(lines) * line_h + 2 * pad)
    margin = 24

    img = PILImage.new("RGB", (width + 2 * margin, height + 2 * margin), "white")
    draw = ImageDraw.Draw(img)
    box = (margin, margin, margin + width, margin + height)
    draw.rounded_rectangle(box, radius=18, fill="#1e1e1e", outline="#9a9a9a", width=2)
    draw.rounded_rectangle((margin, margin, margin + width, margin + bar_h),
                           radius=18, fill="#3a3a3c")
    draw.rectangle((margin, margin + bar_h - 18, margin + width, margin + bar_h),
                   fill="#3a3a3c")
    for i, color in enumerate(["#ff5f57", "#febc2e", "#28c840"]):
        cx, cy = margin + 32 + i * 34, margin + bar_h // 2
        draw.ellipse((cx - 10, cy - 10, cx + 10, cy + 10), fill=color)
    title_font = ImageFont.truetype(MONO_FONT, 22)
    title = f"Terminal - python3 {PROGRAM}"
    tw = draw.textlength(title, font=title_font)
    draw.text((margin + (width - tw) / 2, margin + 16), title,
              fill="#d0d0d0", font=title_font)

    y = margin + bar_h + pad
    for line in lines:
        if line.startswith("wejdan@"):
            color = "#9cdcfe"
        elif line.startswith("=") or line.startswith("PART"):
            color = "#4ec9b0"
        elif line.startswith("---"):
            color = "#dcdcaa"
        else:
            color = "#e0e0e0"
        draw.text((margin + pad, y), line, fill=color, font=font)
        y += line_h
    img.save(path)


def split_part1(text):
    """Split part 1 into one chunk per dataset size ('--- n customers' lines)."""
    chunks, current = [], []
    for line in text.split("\n"):
        if line.startswith("---") and any(l.startswith("---") for l in current):
            chunks.append("\n".join(current))
            current = []
        current.append(line)
    chunks.append("\n".join(current))
    return chunks


def make_screenshots(texts):
    SCREENSHOTS.mkdir(exist_ok=True)
    for old in SCREENSHOTS.glob("*.png"):
        old.unlink()

    names = [f"part1_{n}_customers" for n in km.DATASET_SIZES]
    chunks = split_part1(texts[0])
    items = list(zip(names, chunks))
    items += [("part2_effect_of_k", texts[1]), ("part3_elbow_method", texts[2]),
              ("part4_scalability", texts[3]), ("part5_analysis", texts[4]),
              ("part6_gemini_ai_insights", texts[5])]

    captions = {
        "part1": "Part 1 - segmentation with K = {k} for {n} customers",
        "part2_effect_of_k": "Part 2 - effect of the number of clusters K",
        "part3_elbow_method": "Part 3 - elbow method and final customer segments",
        "part4_scalability": "Part 4 - execution time as the number of customers grows",
        "part5_analysis": "Part 5 - automatic analysis printed by the program",
        "part6_gemini_ai_insights": "Part 6 - AI marketing insights "
                                    "(Gemini API feature)",
    }
    shots = []
    for i, (name, text) in enumerate(items, start=1):
        path = SCREENSHOTS / f"{i:02d}_{name}.png"
        render_terminal(text, path, show_command=(i == 1))
        if name.startswith("part1"):
            n = name.split("_")[1]
            caption = captions["part1"].format(k=km.DEFAULT_K, n=n)
        else:
            caption = captions[name]
        shots.append((path, caption))
    return shots


# ---------------------------------------------------------------------------
# 3) Charts
# ---------------------------------------------------------------------------

def scatter_clusters(ax, customers, result, title, names=False):
    for c, label in zip(customers, result["labels"]):
        ax.scatter(c["income"], c["score"], s=55, color=CLUSTER_COLORS[label],
                   edgecolor="white", linewidth=0.8, zorder=3)
    for j, (x, y) in enumerate(result["centroids"]):
        ax.scatter(x, y, marker="X", s=190, color=CLUSTER_COLORS[j],
                   edgecolor="black", linewidth=1.2, zorder=4)
        if names:
            ax.annotate(km.segment_name((x, y)).replace(" / ", "\n"), (x, y),
                        textcoords="offset points", xytext=(0, -30),
                        ha="center", fontsize=7.5, color=CLUSTER_COLORS[j],
                        fontweight="bold")
    ax.set_xlim(0, 105)
    ax.set_ylim(-8, 105)
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.set_title(title, fontsize=11)
    ax.grid(alpha=0.3)


def make_figures(data):
    FIGURES.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False})
    figs = {}

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, n in zip(axes, km.DATASET_SIZES):
        customers, result = data["part1"][n]
        scatter_clusters(ax, customers, result,
                         f"{n} customers, K = {km.DEFAULT_K}")
    fig.tight_layout()
    figs["clusters"] = FIGURES / "clusters_k3_5_10_20.png"
    fig.savefig(figs["clusters"], dpi=200)
    plt.close(fig)

    elbow = data["elbow"]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    ax.plot(elbow["ks"], elbow["inertias"], "o-", color=CLUSTER_COLORS[0])
    best = elbow["best_k"]
    ax.plot(best, elbow["inertias"][elbow["ks"].index(best)], "o", ms=14,
            mfc="none", mec="#d62728", mew=2)
    ax.annotate(f"Elbow: K = {best}", (best, elbow["inertias"][best - 1]),
                xytext=(25, 40), textcoords="offset points", color="#d62728",
                arrowprops={"arrowstyle": "->", "color": "#d62728"})
    ax.set_xlabel("Number of clusters K")
    ax.set_ylabel("Inertia (WCSS)")
    ax.set_title(f"Elbow method - {km.DATASET_SIZES[-1]} customers")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    figs["elbow"] = FIGURES / "elbow_method.png"
    fig.savefig(figs["elbow"], dpi=200)
    plt.close(fig)

    n = km.DATASET_SIZES[-1]
    customers = km.generate_customers(n)
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    scatter_clusters(ax, customers, elbow["final"],
                     f"Final segments: {n} customers, K = {best}", names=True)
    fig.tight_layout()
    figs["segments"] = FIGURES / "final_segments.png"
    fig.savefig(figs["segments"], dpi=200)
    plt.close(fig)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    for i, n in enumerate(km.DATASET_SIZES):
        rows = [r for r in data["k_rows"] if r["n"] == n]
        ks = [r["k"] for r in rows]
        ax1.plot(ks, [r["inertia"] for r in rows], "o-", label=f"{n} customers",
                 color=CLUSTER_COLORS[i])
        ax2.plot(ks, [r["time_ms"] for r in rows], "o-", label=f"{n} customers",
                 color=CLUSTER_COLORS[i])
    ax1.set(xlabel="K", ylabel="Inertia (WCSS)", title="Inertia vs K")
    ax2.set(xlabel="K", ylabel="Time (ms)", title="Execution time vs K")
    for ax in (ax1, ax2):
        ax.set_xticks(km.K_VALUES)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    figs["k_effect"] = FIGURES / "effect_of_k.png"
    fig.savefig(figs["k_effect"], dpi=200)
    plt.close(fig)

    scaling = data["scaling"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    ns = [r["n"] for r in scaling]
    ax1.loglog(ns, [r["time_ms"] for r in scaling], "o-", color=CLUSTER_COLORS[0],
               label="Total time")
    ax1.loglog(ns, [r["time_ms"] / r["iterations"] for r in scaling], "s--",
               color=CLUSTER_COLORS[1], label="Time per iteration")
    ax1.set(xlabel="Number of customers n (log)", ylabel="Time (ms, log)",
            title=f"Execution time vs n (K = {km.DEFAULT_K})")
    ax1.legend()
    ax1.grid(alpha=0.3, which="both")
    ax2.bar([str(n) for n in ns], [r["iterations"] for r in scaling],
            color=CLUSTER_COLORS[2])
    ax2.set(xlabel="Number of customers n", ylabel="Iterations",
            title="Iterations until convergence")
    ax2.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    figs["scaling"] = FIGURES / "scalability.png"
    fig.savefig(figs["scaling"], dpi=200)
    plt.close(fig)

    formulas = {
        "wcss": r"$J=\sum_{j=1}^{K}\ \sum_{x\in C_j}\ \|x-\mu_j\|^2$",
        "distance": r"$d(x,\mu_j)=\sqrt{(x_{income}-\mu_{j,income})^2"
                    r"+(x_{score}-\mu_{j,score})^2}$",
        "update": r"$\mu_j=\frac{1}{|C_j|}\sum_{x\in C_j}x$",
    }
    for name, tex in formulas.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=15)
        figs[name] = FIGURES / f"formula_{name}.png"
        fig.savefig(figs[name], dpi=300, bbox_inches="tight", pad_inches=0.04,
                    transparent=True)
        plt.close(fig)
    return figs


# ---------------------------------------------------------------------------
# 4) PDF report
# ---------------------------------------------------------------------------

pdfmetrics.registerFont(TTFont("DejaVu", str(MPL_FONTS / "DejaVuSans.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Bold", str(MPL_FONTS / "DejaVuSans-Bold.ttf")))
pdfmetrics.registerFont(TTFont("DejaVu-Oblique", str(MPL_FONTS / "DejaVuSans-Oblique.ttf")))
pdfmetrics.registerFont(TTFont("DejaVuMono", str(MPL_FONTS / "DejaVuSansMono.ttf")))
pdfmetrics.registerFontFamily("DejaVu", normal="DejaVu", bold="DejaVu-Bold",
                              italic="DejaVu-Oblique", boldItalic="DejaVu-Bold")

STYLES = {
    "title": ParagraphStyle("title", fontName="DejaVu-Bold", fontSize=22,
                            leading=28, alignment=TA_CENTER, textColor=DARK),
    "subtitle": ParagraphStyle("subtitle", fontName="DejaVu", fontSize=12,
                               leading=17, alignment=TA_CENTER),
    "h1": ParagraphStyle("h1", fontName="DejaVu-Bold", fontSize=15, leading=20,
                         textColor=DARK, spaceBefore=6, spaceAfter=8),
    "h2": ParagraphStyle("h2", fontName="DejaVu-Bold", fontSize=11.5,
                         leading=16, textColor=DARK, spaceBefore=8, spaceAfter=4),
    "body": ParagraphStyle("body", fontName="DejaVu", fontSize=9.8, leading=14.5,
                           alignment=TA_JUSTIFY, spaceAfter=6),
    "bodyleft": ParagraphStyle("bodyleft", fontName="DejaVu", fontSize=9.8,
                               leading=14.5, spaceAfter=6),
    "bullet": ParagraphStyle("bullet", fontName="DejaVu", fontSize=9.8,
                             leading=14, leftIndent=16, bulletIndent=4,
                             spaceAfter=2),
    "caption": ParagraphStyle("caption", fontName="DejaVu-Oblique", fontSize=8.5,
                              leading=11, alignment=TA_CENTER,
                              textColor=colors.HexColor("#444444"), spaceAfter=10),
    "cell": ParagraphStyle("cell", fontName="DejaVu", fontSize=8.6, leading=11),
    "cellb": ParagraphStyle("cellb", fontName="DejaVu-Bold", fontSize=8.6,
                            leading=11),
    "code": ParagraphStyle("code", fontName="DejaVuMono", fontSize=6.9,
                           leading=8.6),
}

PAGE_W, PAGE_H = A4
MARGIN = 2 * cm
FRAME_W = PAGE_W - 2 * MARGIN
FRAME_H = PAGE_H - 2 * MARGIN - 1 * cm


def p(text, style="body"):
    return Paragraph(text, STYLES[style])


def bullets(items):
    return [Paragraph(text, STYLES["bullet"], bulletText="•") for text in items]


def image(path, max_w=FRAME_W, max_h=FRAME_H * 0.9, dpi=None):
    with PILImage.open(path) as im:
        w, h = im.size
    if dpi:
        w, h = w * 72 / dpi, h * 72 / dpi
    scale = min(max_w / w, max_h / h, 1 if dpi else max_w / w)
    return Image(str(path), width=w * scale, height=h * scale)


def figure(path, caption, max_w=FRAME_W, max_h=FRAME_H * 0.85):
    return KeepTogether([image(path, max_w, max_h), Spacer(1, 3),
                         p(caption, "caption")])


def formula(path):
    return KeepTogether([Spacer(1, 2), image(path, dpi=300), Spacer(1, 6)])


def table(rows, col_widths, header=True, align_right_from=None):
    data = [[c if isinstance(c, Paragraph) else
             p(escape(str(c)), "cellb" if header and r == 0 else "cell")
             for c in row] for r, row in enumerate(rows)]
    t = Table(data, colWidths=col_widths, repeatRows=1 if header else 0)
    style = [
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#8aa4b1")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    if header:
        style += [("BACKGROUND", (0, 0), (-1, 0), TEAL)]
        style += [("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT])]
    t.setStyle(TableStyle(style))
    return t


def footer(canvas, doc):
    canvas.saveState()
    canvas.setFont("DejaVu", 8)
    canvas.setFillColor(colors.HexColor("#666666"))
    canvas.drawString(MARGIN, 1.2 * cm,
                      f"Group {GROUP} - {TOPIC}  |  361 CCS-3 Artificial Intelligence")
    canvas.drawRightString(PAGE_W - MARGIN, 1.2 * cm, f"Page {doc.page}")
    canvas.setStrokeColor(TEAL)
    canvas.line(MARGIN, 1.6 * cm, PAGE_W - MARGIN, 1.6 * cm)
    canvas.restoreState()


def cover_page():
    story = [
        Spacer(1, 1.2 * cm),
        p("KING KHALID UNIVERSITY", "title"),
        Spacer(1, 4),
        p("College of Computer Science - Department of Computer Science", "subtitle"),
        p("Artificial Intelligence (361 CCS-3) - Student Lab Mini Project", "subtitle"),
        p("1st Semester 1448 H", "subtitle"),
        Spacer(1, 2.2 * cm),
        Paragraph(TOPIC, ParagraphStyle("big", parent=STYLES["title"], fontSize=24,
                                        leading=32)),
        Spacer(1, 0.4 * cm),
        p("Overview, computational complexity, data structures and a Python "
          "implementation with performance analysis", "subtitle"),
        Spacer(1, 2 * cm),
    ]
    rows = [["No.", "Student ID", "Student Name"]]
    rows += [[str(i), sid, name] for i, (sid, name) in enumerate(STUDENTS, 1)]
    t = table(rows, [1.6 * cm, 4.2 * cm, 8 * cm])
    story += [p(f"<b>Group {GROUP}</b>", "subtitle"), Spacer(1, 6), t,
              Spacer(1, 2 * cm),
              table([["Instructor", "Dr. Sangita Babu"],
                     ["Subject Coordinator", "Dr. Sangita Babu"],
                     ["Submission deadline", "Thursday, 3 December 2026"]],
                    [5 * cm, 8.8 * cm], header=False),
              PageBreak()]
    return story


def section_overview(figs):
    s = [p("1. Overview of the Algorithm and its Relevance to AI", "h1")]
    s.append(p("1.1 The problem: customer segmentation", "h2"))
    s.append(p(
        "Companies have thousands of customers who behave differently. Sending "
        "the same offer to everyone wastes money, while personalised marketing "
        "for every single customer is impossible. <b>Customer segmentation</b> "
        "solves this by dividing customers into a small number of groups "
        "(segments) whose members behave similarly. In this project every "
        "customer is described by two features: <b>Annual Income (k$)</b> and "
        "<b>Spending Score (1-100)</b>. No labels are given in advance - nobody "
        "tells the computer which customer belongs to which group - so the "
        "groups must be discovered automatically from the data."))
    s.append(p("1.2 What is K-Means?", "h2"))
    s.append(p(
        "<b>K-Means</b> is an <b>unsupervised machine learning</b> algorithm "
        "that partitions <i>n</i> data points into <i>K</i> clusters. Every "
        "cluster is represented by its <b>centroid</b> (the mean of its points), "
        "and every point belongs to the cluster with the nearest centroid. The "
        "algorithm was proposed by Stuart Lloyd (1957, published 1982) and the "
        "name \"k-means\" was introduced by MacQueen (1967). It is one of the "
        "most widely used clustering algorithms because it is simple, fast and "
        "easy to interpret."))
    s.append(p("1.3 Goal (objective function)", "h2"))
    s.append(p(
        "K-Means looks for the clusters that minimise the <b>Within-Cluster Sum "
        "of Squares (WCSS)</b>, also called <b>inertia</b>: the total squared "
        "distance between every point and the centroid of its cluster. A small "
        "WCSS means that customers inside the same segment are very similar."))
    s.append(formula(figs["wcss"]))
    s.append(p("where <i>C<sub>j</sub></i> is the set of points in cluster "
               "<i>j</i> and <i>μ<sub>j</sub></i> is its centroid."))
    s.append(p("1.4 How does it work?", "h2"))
    s += bullets([
        "<b>Step 1 - Choose K</b>, the number of segments (we use the elbow "
        "method to choose it, see Part 3 of the implementation).",
        "<b>Step 2 - Initialise the centroids</b> with <b>K-Means++</b>: the "
        "first centroid is a random customer, and each next centroid is chosen "
        "with a probability proportional to its squared distance from the "
        "nearest existing centroid, so the initial centroids are well spread.",
        "<b>Step 3 - Assignment step:</b> assign every customer to the nearest "
        "centroid using the Euclidean distance:",
    ])
    s.append(formula(figs["distance"]))
    s += bullets([
        "<b>Step 4 - Update step:</b> move every centroid to the mean of the "
        "customers assigned to it:",
    ])
    s.append(formula(figs["update"]))
    s += bullets([
        "<b>Step 5 - Repeat</b> steps 3 and 4 until the centroids stop moving "
        f"(shift ≤ {km.TOLERANCE}) or a maximum of {km.MAX_ITERATIONS} "
        "iterations is reached.",
    ])
    s.append(p(
        "Each assignment step and each update step can only decrease (or keep) "
        "the WCSS, and there is a finite number of ways to partition the data, "
        "so the algorithm always <b>converges</b> - but to a <i>local</i> "
        "minimum, which is why a good initialisation such as K-Means++ is "
        "important."))
    s.append(p("1.5 Relevance in Artificial Intelligence", "h2"))
    s.append(p(
        "Machine learning is a core branch of AI, and K-Means is a fundamental "
        "algorithm of <b>unsupervised learning</b>, where an intelligent system "
        "must discover structure in data without a teacher. It is used in many "
        "AI applications:"))
    s += bullets([
        "<b>Marketing and recommender systems:</b> customer segmentation, "
        "targeted advertising and grouping similar users or products.",
        "<b>Computer vision:</b> image segmentation, colour quantisation and the "
        "\"bag of visual words\" model for image classification.",
        "<b>Natural language processing:</b> grouping documents and news "
        "articles by topic.",
        "<b>Anomaly detection:</b> points that are far from every centroid can "
        "indicate fraud or faulty sensors.",
        "<b>Speech and signal processing:</b> vector quantisation (codebooks).",
        "<b>Data preparation for other models:</b> initialising Gaussian Mixture "
        "Models and RBF networks, or creating new features for supervised "
        "learning.",
    ])
    s.append(PageBreak())
    return s


def section_complexity(data):
    k_rows, scaling = data["k_rows"], data["scaling"]
    s = [p("2. Computational Complexity", "h1")]
    s.append(p("Notation: <i>n</i> = number of customers, <i>K</i> = number of "
               "clusters, <i>d</i> = number of features (here <i>d</i> = 2), "
               "<i>i</i> = number of iterations until convergence."))
    s.append(p("2.1 Time complexity of each step", "h2"))
    s.append(table([
        ["Step", "What it does", "Time"],
        ["K-Means++ initialisation", "For each new centroid, compute every "
         "point's distance to the chosen centroids", "O(n · K² · d) in our code "
         "(O(n · K · d) if the minimum distances are cached)"],
        ["Assignment step", "Distance from each of the n points to each of the "
         "K centroids", "O(n · K · d) per iteration"],
        ["Update step", "Average the points of every cluster", "O(n · d) per "
         "iteration"],
        ["Convergence check", "How far each centroid moved", "O(K · d) per "
         "iteration"],
        ["Total (Lloyd's algorithm)", "i iterations of assignment + update",
         "O(n · K · d · i)"],
    ], [3.6 * cm, 7 * cm, 6.4 * cm]))
    s.append(Spacer(1, 6))
    s.append(p(
        "The assignment step dominates, so the running time is "
        "<b>O(n · K · d · i)</b>. Because K, d and i are usually small compared "
        "with n, K-Means is in practice <b>linear in the number of customers</b>, "
        "which is why it scales to very large datasets."))
    s.append(p("2.2 Space complexity", "h2"))
    s.append(p(
        "The program stores the points (<b>O(n · d)</b>), the label of every "
        "point (<b>O(n)</b>), the centroids (<b>O(K · d)</b>) and the clusters "
        "dictionary, which holds references to the n points (<b>O(n)</b>). The "
        "total memory is therefore <b>O((n + K) · d)</b>, i.e. linear in the size "
        "of the data. No distance matrix is stored, so memory does not grow as "
        "n², unlike hierarchical clustering."))
    s.append(p("2.3 Known theoretical bounds", "h2"))
    s += bullets([
        "<b>Finding the optimal clustering is NP-hard.</b> Minimising the WCSS "
        "exactly is NP-hard even for K = 2 in general dimension (Aloise et al., "
        "2009) and for general K even in the plane, d = 2 (Mahajan, Nimbhorkar "
        "and Varadarajan, 2012). An exact algorithm exists with running time "
        "O(n<super>dK+1</super>) (Inaba, Katoh and Imai, 1994), which is "
        "impractical. Lloyd's algorithm is therefore a <b>heuristic</b> that "
        "finds a local optimum.",
        "<b>Worst case number of iterations.</b> Since no partition can repeat, "
        "i is at most O(n<super>K·d</super>). Arthur and Vassilvitskii (2006) "
        "built inputs needing 2<super>Ω(√n)</super> iterations, and Vattani "
        "(2011) showed exponentially many iterations are possible even in the "
        "plane.",
        "<b>Smoothed / practical behaviour.</b> With a small random perturbation "
        "of the input, the expected number of iterations is polynomial (Arthur, "
        "Manthey and Röglin, 2011). This explains why, in practice, K-Means "
        "converges in only a few iterations.",
        "<b>Quality of K-Means++.</b> K-Means++ seeding is O(log K)-competitive: "
        "the expected WCSS is at most 8(ln K + 2) times the optimal WCSS "
        "(Arthur and Vassilvitskii, 2007).",
    ])
    iters = [r["iterations"] for r in k_rows + scaling]
    mid, large = scaling[-2], scaling[-1]
    per_mid = mid["time_ms"] / mid["iterations"]
    per_large = large["time_ms"] / large["iterations"]
    rows = [["Customers n", "K", "Iterations i", "Time (ms)",
             "Time per iteration (ms)", "Time / (n·K·i) (µs)"]]
    for r in scaling:
        rows.append([r["n"], km.DEFAULT_K, r["iterations"], f"{r['time_ms']:.4f}",
                     f"{r['time_ms'] / r['iterations']:.4f}",
                     f"{r['unit_us']:.3f}"])
    s.append(KeepTogether([
        p("2.4 Empirical observations from our implementation", "h2"),
        table(rows, [2.6 * cm, 1.2 * cm, 2.4 * cm, 2.6 * cm, 4 * cm, 4.2 * cm]),
    ]))
    s.append(Spacer(1, 6))
    s += bullets([
        f"In all our experiments K-Means converged in only {min(iters)} to "
        f"{max(iters)} iterations, far below the theoretical worst case.",
        f"When n grew from {mid['n']} to {large['n']} (×{large['n'] // mid['n']}), "
        f"the time per iteration grew ×{per_large / per_mid:.1f}, close to the "
        "×10 predicted by the O(n · K · d) cost of one iteration.",
        f"The total time grew ×{large['time_ms'] / mid['time_ms']:.1f} because "
        f"larger data also needed more iterations ({mid['iterations']} → "
        f"{large['iterations']}), which shows the effect of the factor i.",
        "The time per (customer × cluster × iteration) is higher for very small "
        "inputs because fixed costs (function calls, initialisation) dominate; "
        "it becomes almost constant for larger n, confirming linear behaviour.",
    ])
    s.append(PageBreak())
    return s


def section_data_structures():
    s = [p("3. Data Structures Used", "h1")]
    s.append(p(
        "The algorithm is implemented with Python's built-in data structures "
        "only. The table below lists each structure, where it is used and why "
        "it was chosen."))
    s.append(table([
        ["Data structure", "Variable(s)", "Used for", "Why we chose it"],
        ["List of dictionaries", "customers", "The dataset: each customer is "
         "{\"id\", \"income\", \"score\"}", "Named fields make records readable; "
         "the list keeps the customers in order with O(1) access by index."],
        ["Tuple", "a point (income, score), a centroid",
         "One feature vector", "Fixed length and immutable, so a point cannot be "
         "changed by mistake; zip(*points) averages tuples easily."],
        ["List of tuples", "points, centroids", "All feature vectors and the K "
         "centroids", "Sequential iteration is exactly what the assignment step "
         "needs (every point against every centroid)."],
        ["List of integers", "labels", "The cluster number of every customer",
         "labels[i] belongs to customers[i]; O(1) read/write by index; O(n) "
         "memory."],
        ["Dictionary of lists", "clusters", "Cluster number → points in that "
         "cluster", "O(1) lookup and append per point, so grouping the points "
         "for the update step costs only O(n)."],
        ["Dictionary with tuple keys", "STRATEGIES", "(income level, spending "
         "level) → marketing strategy", "O(1) lookup turns a centroid into a "
         "business action."],
        ["Dictionary", "result", "Returns centroids, labels, sizes, inertia and "
         "iterations together", "One clear object instead of many return "
         "values; easy to extend (e.g. adding time_ms)."],
        ["Dictionary (mapping)", "new_index", "Old cluster number → new number",
         "Renumbers clusters by centroid so that the output is easy to read."],
        ["JSON (nested dictionaries and lists)", "request body, API response",
         "Talking to the Gemini API", "JSON is the format of the REST API; "
         "Python dicts/lists convert to and from it with the json module."],
        ["Dictionary", "insights", "Cluster number → (persona, action) from "
         "Gemini", "O(1) lookup when printing each cluster; missing keys show "
         "that the AI answer was incomplete."],
    ], [3.3 * cm, 3 * cm, 4.6 * cm, 6.1 * cm]))
    s.append(Spacer(1, 8))
    s.append(p(
        "Conceptually, K-Means works with a <b>set of K centroid vectors</b> "
        "that split the feature space into regions (a Voronoi partition): every "
        "region contains the points closest to one centroid. Lists of tuples "
        "are a natural way to represent these vectors. No queue, stack or "
        "priority queue is needed, because K-Means is not a search algorithm: "
        "it repeatedly scans all points instead of exploring states one at a "
        "time."))
    s.append(PageBreak())
    return s


def section_implementation():
    s = [p("4. Python Implementation", "h1")]
    s.append(p(
        f"The complete program is in <b>{PROGRAM}</b>. K-Means is implemented "
        "<b>from scratch</b> (no scikit-learn or NumPy), so every step of the "
        "algorithm is visible. It only uses the Python standard library and "
        f"was run with Python {platform.python_version()} on macOS."))
    s.append(p("<b>How to run:</b> <font face='DejaVuMono'>python3 "
               f"{PROGRAM}</font>"))
    s.append(p("4.1 Program structure", "h2"))
    s.append(table([
        ["Function", "Purpose"],
        ["generate_customers(n)", "Creates n realistic customers (income, "
         f"spending score) around {len(km.SEGMENT_PROFILES)} typical customer "
         f"profiles with a fixed random seed ({km.SEED}) so results are "
         "reproducible."],
        ["init_centroids()", "K-Means++ initialisation."],
        ["kmeans(points, k)", "The algorithm: assignment and update steps until "
         "convergence; returns centroids, labels, sizes, inertia, iterations."],
        ["segment_name(), strategy()", "Interpret each centroid as a business "
         "segment and suggest a marketing strategy."],
        ["timed_kmeans()", "Measures execution time like Python's timeit: best "
         "average of several batches with the garbage collector paused."],
        ["find_elbow()", f"Chooses K: the smallest K after which one more "
         f"cluster removes less than {km.ELBOW_THRESHOLD:.0%} of the total "
         "inertia."],
        ["get_api_key()", "Reads the Gemini API key from the GEMINI_API_KEY "
         "environment variable, or asks for it with hidden input."],
        ["build_prompt(), ask_gemini(), parse_insights()", "Describe the "
         "segments to Gemini, send the HTTPS request and read the answer."],
        ["part1 ... part6", "The experiments, the automatic analysis and the "
         "AI insights."],
    ], [5 * cm, 12 * cm]))
    s.append(p("4.2 Experiments (varying input sizes and parameters)", "h2"))
    s += bullets([
        f"<b>Part 1 - input size:</b> segment 5, 10 and 20 customers with "
        f"K = {km.DEFAULT_K}.",
        "<b>Part 2 - parameter K:</b> K = "
        f"{', '.join(map(str, km.K_VALUES))} for every input size; compare "
        "inertia, iterations and time.",
        f"<b>Part 3 - elbow method:</b> K = {km.ELBOW_K_RANGE.start} to "
        f"{km.ELBOW_K_RANGE.stop - 1} for {km.DATASET_SIZES[-1]} customers to "
        "choose the best K, then show the final segments and strategies.",
        "<b>Part 4 - scalability:</b> n = "
        f"{', '.join(map(str, km.SCALING_SIZES))} customers to check the "
        "time complexity experimentally.",
        "<b>Part 5 - analysis:</b> the program summarises the results itself.",
        "<b>Part 6 - AI insights:</b> the final segments are sent to Google "
        "Gemini using an API key (Section 4.3).",
    ])
    s += section_api_feature()
    s.append(p("4.4 Complete source code", "h2"))
    code = (ROOT / PROGRAM).read_text(encoding="utf-8").rstrip("\n").split("\n")
    numbered = "\n".join(f"{i:>3}  {line}" for i, line in enumerate(code, 1))
    s.append(Preformatted(numbered, STYLES["code"]))
    s.append(PageBreak())
    return s


def section_api_feature():
    s = [p("4.3 Extra feature: AI insights with the Google Gemini API key", "h2")]
    s.append(p(
        "K-Means tells us <i>which</i> customers belong together, but a manager "
        "still has to interpret every segment. To automate this step, the "
        "program connects to <b>Google Gemini</b>, a large language model, "
        "through its REST API. Gemini receives the summary of each segment and "
        "returns a customer persona and a marketing action. The project "
        "therefore combines two branches of AI: <b>unsupervised machine "
        "learning</b> (K-Means finds the segments) and <b>generative AI</b> "
        "(Gemini explains them in natural language)."))
    s += bullets([
        "<b>Step 1:</b> K-Means produces the final segments (Part 3).",
        "<b>Step 2:</b> build_prompt() writes one line per segment: size, "
        "average income and average spending score.",
        f"<b>Step 3:</b> ask_gemini() sends an HTTPS POST request with Python's "
        f"built-in urllib to the model <b>{km.GEMINI_MODEL}</b>; the API key is "
        "sent in the <font face='DejaVuMono'>x-goog-api-key</font> header.",
        "<b>Step 4:</b> parse_insights() reads the answer "
        "(<font face='DejaVuMono'>Cluster N | persona | action</font>) and the "
        "program prints it next to each segment.",
    ])
    s.append(p("<b>Security and reliability of the API key:</b>", "bodyleft"))
    s += bullets([
        "The key is <b>never written in the code</b>: it is read from the "
        "<font face='DejaVuMono'>GEMINI_API_KEY</font> environment variable, "
        "from a <font face='DejaVuMono'>.env</font> file, or typed with hidden "
        "input (getpass). The <font face='DejaVuMono'>.env</font> file is listed "
        "in <font face='DejaVuMono'>.gitignore</font>, so the code can be "
        "submitted and shared on GitHub safely. The key is never printed.",
        "Only averages of each segment are sent - no individual customer data.",
        f"If the main model is busy (HTTP 429, 500 or 503), the program "
        f"automatically retries with the backup model "
        f"<b>{km.GEMINI_BACKUP_MODEL}</b>.",
        "If there is no key, no internet connection or an invalid key, the "
        "program does not crash: it prints the reason and falls back to its "
        "built-in rule-based strategies.",
        "The API call is not included in the time measurements of K-Means, "
        "because network latency (about seconds) has nothing to do with the "
        "algorithm's complexity.",
    ])
    s.append(p("<b>How to use it:</b> get a free key from "
               "<font face='DejaVuMono'>aistudio.google.com/apikey</font>, save "
               "it in a file named <font face='DejaVuMono'>.env</font> in the "
               "project folder, then run the program:", "bodyleft"))
    s.append(Preformatted(f'# .env\nGEMINI_API_KEY=your-key\n\npython3 {PROGRAM}',
                          ParagraphStyle("cmd", parent=STYLES["code"],
                                         fontSize=8.5, leading=11,
                                         leftIndent=16, spaceAfter=8)))
    return s


def section_screenshots(shots):
    s = [p("5. Output Screenshots", "h1")]
    s.append(p(f"The screenshots below show the output of running "
               f"<font face='DejaVuMono'>python3 {PROGRAM}</font>. The same "
               "output is saved in <b>output.txt</b> and the images in the "
               "<b>screenshots</b> folder.", "bodyleft"))
    for i, (path, caption) in enumerate(shots, 1):
        s.append(figure(path, f"Screenshot {i}: {caption}", max_h=FRAME_H * 0.8))
    s.append(PageBreak())
    return s


def section_results(data, figs):
    k_rows, elbow, scaling = data["k_rows"], data["elbow"], data["scaling"]
    s = [p("6. Results and Performance Analysis", "h1")]

    s.append(p("6.1 Effect of the input size (5, 10 and 20 customers)", "h2"))
    s.append(figure(figs["clusters"], "Figure 1: clusters found with K = "
                    f"{km.DEFAULT_K} (X = centroid)"))
    rows = [["Customers", "Iterations", "Inertia (WCSS)", "Time (ms)", "Segments"]]
    for n in km.DATASET_SIZES:
        _, r = data["part1"][n]
        rows.append([n, r["iterations"], f"{r['inertia']:.2f}", f"{r['time_ms']:.4f}",
                     ", ".join(f"{size}" for size in r["sizes"]) + " customers"])
    s.append(table(rows, [2.5 * cm, 2.3 * cm, 3.2 * cm, 2.6 * cm, 6.4 * cm]))
    t5, t20 = data["part1"][km.DATASET_SIZES[0]][1], data["part1"][km.DATASET_SIZES[-1]][1]
    s.append(Spacer(1, 6))
    s.append(p(
        f"With the same K = {km.DEFAULT_K}, the execution time grew from "
        f"{t5['time_ms']:.4f} ms (5 customers) to {t20['time_ms']:.4f} ms "
        f"(20 customers). The inertia also grows with n because there are more "
        "points contributing distances. With only 3 clusters, some different "
        "customer types are merged into one segment (the large middle cluster), "
        "which motivates choosing K more carefully."))

    s.append(p("6.2 Effect of the parameter K", "h2"))
    s.append(figure(figs["k_effect"], "Figure 2: inertia and execution time "
                    "for different K"))
    rows = [["Customers", "K", "Iterations", "Inertia (WCSS)",
             "Avg distance to centroid", "Time (ms)"]]
    for r in k_rows:
        rows.append([r["n"], r["k"], r["iterations"], f"{r['inertia']:.2f}",
                     f"{r['avg_dist']:.2f}", f"{r['time_ms']:.4f}"])
    s.append(table(rows, [2.4 * cm, 1.2 * cm, 2.4 * cm, 3.2 * cm, 4.4 * cm,
                          2.6 * cm]))
    big = [r for r in k_rows if r["n"] == km.DATASET_SIZES[-1]]
    s.append(Spacer(1, 6))
    s += bullets([
        f"For {big[0]['n']} customers, increasing K from {big[0]['k']} to "
        f"{big[-1]['k']} reduced the inertia from {big[0]['inertia']:.2f} to "
        f"{big[-1]['inertia']:.2f} "
        f"({(1 - big[-1]['inertia'] / big[0]['inertia']) * 100:.1f}% lower): "
        "more clusters mean customers are closer to their centroid.",
        f"The time increased from {big[0]['time_ms']:.4f} ms to "
        f"{big[-1]['time_ms']:.4f} ms, because each iteration computes K "
        "distances per customer - time grows with K as O(n · K · d · i) predicts.",
        "When K equals n (5 customers, K = 5), every customer is its own "
        "cluster and the inertia is 0 - a perfect but useless segmentation. A "
        "lower inertia is therefore not always better.",
    ])

    s.append(p("6.3 Choosing K with the elbow method", "h2"))
    s.append(figure(figs["elbow"], "Figure 3: elbow curve", max_w=FRAME_W * 0.75))
    s.append(p(
        f"The inertia drops sharply until K = {elbow['best_k']} and then "
        "becomes almost flat, so adding more clusters gives little improvement. "
        f"The program therefore chose <b>K = {elbow['best_k']}</b>, which "
        + ("exactly matches" if elbow["best_k"] == len(km.SEGMENT_PROFILES)
           else "differs from")
        + f" the {len(km.SEGMENT_PROFILES)} customer profiles used to generate "
        "the data, showing that K-Means discovered the hidden structure "
        "without any labels."))
    s.append(figure(figs["segments"], "Figure 4: final customer segments",
                    max_w=FRAME_W * 0.75))
    rows = [["Cluster", "Size", "Centroid (income, score)", "Segment",
             "Suggested strategy"]]
    for j, c in enumerate(elbow["final"]["centroids"]):
        rows.append([j + 1, elbow["final"]["sizes"][j], f"({c[0]:.1f}, {c[1]:.1f})",
                     km.segment_name(c), km.strategy(c)])
    s.append(table(rows, [1.8 * cm, 1.2 * cm, 3.4 * cm, 5 * cm, 5.6 * cm]))

    s.append(p("6.4 Scalability", "h2"))
    s.append(figure(figs["scaling"], "Figure 5: execution time and iterations "
                    "as n grows (log-log scale on the left)"))
    s.append(p(
        "On the log-log chart, the time per iteration follows an almost "
        "straight line with slope ≈ 1, i.e. linear growth in n, as expected "
        "from the complexity analysis in Section 2. The total time grows "
        "slightly faster because larger datasets need more iterations."))

    ai = data["ai"]
    s.append(p("6.5 AI insights from the Gemini API", "h2"))
    if ai["use_ai"]:
        s.append(p(
            f"Gemini ({ai['model']}) answered in {ai['seconds']:.1f} seconds and "
            "produced the following persona and marketing action for each "
            "segment found by K-Means:"))
    else:
        reason = (f"the request failed ({escape(ai['error'])})" if ai["has_key"]
                  else "no API key was provided")
        s.append(p(
            f"In this run {reason}, so the program used its built-in rule-based "
            "strategies, shown below. When a valid key is set, the same table "
            "is filled with Gemini's answer."))
    rows = [["Cluster", "Size", "Segment", "Persona", "Marketing action"]]
    rows += [[r["cluster"], r["size"], r["segment"], r["persona"], r["action"]]
             for r in ai["rows"]]
    s.append(table(rows, [1.8 * cm, 1.2 * cm, 4.4 * cm, 3.6 * cm, 6 * cm]))
    s.append(PageBreak())
    return s


def section_conclusion(data):
    elbow = data["elbow"]
    s = [p("7. Conclusion", "h1")]
    s.append(p(
        "We implemented K-Means clustering from scratch in Python and applied "
        "it to customer segmentation. The algorithm grouped customers by income "
        f"and spending behaviour, and the elbow method selected K = "
        f"{elbow['best_k']} segments, each linked to a clear marketing "
        "strategy. Using a Google Gemini API key, the program can also ask a "
        "large language model to describe every segment, combining machine "
        "learning with generative AI. The experiments confirmed the theory: one iteration costs "
        "O(n · K · d), the total time is O(n · K · d · i), memory is linear, and "
        "in practice the algorithm converges in very few iterations even though "
        "the worst case is exponential and the exact problem is NP-hard. "
        "Increasing K always lowers the inertia but increases the running time "
        "and can make the segments less useful, so K must be chosen carefully."))
    s.append(p("References", "h1"))
    refs = [
        "Lloyd, S. (1982). Least squares quantization in PCM. <i>IEEE "
        "Transactions on Information Theory</i>, 28(2), 129-137.",
        "MacQueen, J. (1967). Some methods for classification and analysis of "
        "multivariate observations. <i>Proc. 5th Berkeley Symposium on "
        "Mathematical Statistics and Probability</i>, 281-297.",
        "Arthur, D., and Vassilvitskii, S. (2007). k-means++: The advantages of "
        "careful seeding. <i>Proc. ACM-SIAM SODA</i>, 1027-1035.",
        "Arthur, D., and Vassilvitskii, S. (2006). How slow is the k-means "
        "method? <i>Proc. Symposium on Computational Geometry</i>, 144-153.",
        "Arthur, D., Manthey, B., and Röglin, H. (2011). Smoothed analysis of "
        "the k-means method. <i>Journal of the ACM</i>, 58(5).",
        "Aloise, D., Deshpande, A., Hansen, P., and Popat, P. (2009). "
        "NP-hardness of Euclidean sum-of-squares clustering. <i>Machine "
        "Learning</i>, 75(2), 245-248.",
        "Mahajan, M., Nimbhorkar, P., and Varadarajan, K. (2012). The planar "
        "k-means problem is NP-hard. <i>Theoretical Computer Science</i>, 442, "
        "13-21.",
        "Inaba, M., Katoh, N., and Imai, H. (1994). Applications of weighted "
        "Voronoi diagrams and randomization to variance-based k-clustering. "
        "<i>Proc. Symposium on Computational Geometry</i>, 332-339.",
        "Vattani, A. (2011). k-means requires exponentially many iterations "
        "even in the plane. <i>Discrete &amp; Computational Geometry</i>, 45(4), "
        "596-616.",
        "Russell, S., and Norvig, P. (2021). <i>Artificial Intelligence: A "
        "Modern Approach</i> (4th ed.). Pearson.",
    ]
    s += [Paragraph(r, STYLES["bullet"], bulletText=f"[{i}]")
          for i, r in enumerate(refs, 1)]
    return s


def build_pdf(data, figs, shots):
    doc = SimpleDocTemplate(str(PDF_PATH), pagesize=A4, leftMargin=MARGIN,
                            rightMargin=MARGIN, topMargin=MARGIN,
                            bottomMargin=MARGIN + 0.6 * cm,
                            title=f"Group {GROUP} - {TOPIC}",
                            author=", ".join(name for _, name in STUDENTS))
    story = (cover_page() + section_overview(figs) + section_complexity(data)
             + section_data_structures() + section_implementation()
             + section_screenshots(shots) + section_results(data, figs)
             + section_conclusion(data))
    doc.build(story, onLaterPages=footer)


def main():
    print(f"Running {PROGRAM} ...")
    texts, data = run_program()
    print("Rendering screenshots ...")
    shots = make_screenshots(texts)
    print("Drawing figures ...")
    figs = make_figures(data)
    print("Building PDF ...")
    build_pdf(data, figs, shots)
    print(f"Done: {PDF_PATH.name}")


if __name__ == "__main__":
    main()
