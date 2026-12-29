"""Build docs/Teacher_Benchmark_Documentation.pdf from the result tables.

    python docs/build_documentation.py            (needs Google Chrome or Chromium to print the PDF)

Every number about our own models comes from results/*.csv, so the tables and charts follow the results.
"""
import csv
import html
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/abanoub-samy-farhan/cxr-teacher-benchmark"
SHA = subprocess.run(["git", "log", "-1", "--format=%H", "--", "teacher_benchmark.py", "exporters", "tests"],
                     cwd=ROOT, capture_output=True, text=True).stdout.strip() or "main"
NAMES = {"biovilt": "BioViL-T", "cxrclip": "CXR-CLIP", "convirt_crop": "ConVIRT",
         "convirt_squash": "ConVIRT (squashed)", "embeddinggemma": "EmbeddingGemma",
         "embeddinggemma_document": "EmbeddingGemma (document)"}
# Exp2 student, Stage 1, validation block printed by the Phase I notebook (gallery of 1,716 studies)
STUDENT = {"I2T_R@1": 16.38, "I2T_R@5": 41.78, "I2T_R@10": 53.15, "T2I_R@1": 16.90, "T2I_R@5": 41.14, "T2I_R@10": 53.15}
COLS = list(STUDENT)
INK, SOFT, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#a8a8a8"


# ------------------------------------------------------------------ data
def read(name):
    with open(ROOT / "results" / name) as f:
        rows = list(csv.DictReader(f))
    num = lambda v: float(v) if re.fullmatch(r"-?\d+(\.\d+)?", v or "") else v
    return {r["model"]: {k: num(v) for k, v in r.items()} for r in rows}


BIO, CLIP, GEM = (read(f"pairs_with_{n}.csv") for n in ("biovilt", "cxrclip", "embeddinggemma"))
SOLO = {k: BIO[k] for k in ("biovilt", "convirt_crop", "embeddinggemma", "cxrclip")}
PAIRS = [("biovilt", k, BIO[k]) for k in ("cxrclip", "embeddinggemma", "convirt_crop")]
PAIRS += [("cxrclip", k, CLIP[k]) for k in ("embeddinggemma", "convirt_crop")]
PAIRS += [("embeddinggemma", "convirt_crop", GEM["convirt_crop"])]
VARIANTS = [("biovilt", k, BIO[k]) for k in ("embeddinggemma_document", "convirt_squash")]   # rejected preparation choices
pair_name = lambda a, b: f"{NAMES[a]} + {NAMES[b]}"
student_mean = sum(STUDENT.values()) / 6


# ------------------------------------------------------------------ helpers
def code(path, needle, label=None):
    """Link to the lines of one function or statement at a fixed commit."""
    lines = (ROOT / path).read_text().splitlines()
    first = next(i for i, l in enumerate(lines) if needle in l)
    last = first
    if lines[first].lstrip().startswith(("def ", "class ")):
        indent = len(lines[first]) - len(lines[first].lstrip())
        for i in range(first + 1, len(lines)):
            if lines[i].strip() and len(lines[i]) - len(lines[i].lstrip()) <= indent and not lines[i].startswith(")"):
                break
            if lines[i].strip():
                last = i
    span = f"L{first + 1}" + (f"-L{last + 1}" if last > first else "")
    text = label or f"{path.split('/')[-1]}, " + ("lines " if last > first else "line ") + span.replace("L", "").replace("-", "–")
    return f'<a class="code" href="{REPO}/blob/{SHA}/{path}#{span}">{html.escape(text)}</a>'


def cite(*n):
    return "[" + ", ".join(f'<a href="#ref{i}">{i}</a>' for i in n) + "]"


def table(head, rows, caption=None, cls=""):
    cells = lambda tag, r: "".join(f"<{tag}>{c}</{tag}>" for c in r)
    cap = f"<caption>{caption}</caption>" if caption else ""
    return (f'<table class="{cls}">{cap}<thead><tr>{cells("th", head)}</tr></thead><tbody>'
            + "".join(f"<tr>{cells('td', r)}</tr>" for r in rows) + "</tbody></table>")


def text(x, y, s, size=11, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{html.escape(s)}</text>'


def hbar(x, y, w, h, fill):
    r = min(4, w / 2)
    return (f'<path d="M{x:.1f},{y:.1f}h{w - r:.1f}a{r},{r} 0 0 1 {r},{r}v{h - 2 * r:.1f}a{r},{r} 0 0 1 -{r},{r}h-{w - r:.1f}z" fill="{fill}"/>')


def axis(x0, x1, y0, y1, ticks, scale, fmt="{:g}"):
    out = "".join(f'<line x1="{scale(t):.1f}" x2="{scale(t):.1f}" y1="{y0}" y2="{y1}" stroke="{GRID}" stroke-width="1"/>'
                  + text(scale(t), y1 + 15, fmt.format(t), 10, SOFT, "middle") for t in ticks)
    return out


def figure(svg, w, h, caption):
    return f'<figure><svg viewBox="0 0 {w} {h}" role="img">{svg}</svg><figcaption>{caption}</figcaption></figure>'


def chart_solo():
    rows = sorted([(NAMES[k], v["mean_recall"], BLUE) for k, v in SOLO.items()]
                  + [("Exp2 student (Stage 1)", student_mean, GRAY)], key=lambda r: r[1])
    top = 10 * (int(max(r[1] for r in rows) // 10) + 1)
    sc = lambda v: 160 + v * 450 / top
    h = 26 + 32 * len(rows)
    out = axis(160, 610, 6, h - 18, range(0, top + 1, 10), sc)
    for i, (n, v, c) in enumerate(rows):
        y = 12 + 32 * i
        out += text(150, y + 15, n, 11.5, INK, "end") + hbar(160, y, sc(v) - 160, 20, c) + text(sc(v) + 6, y + 14.5, f"{v:.1f}", 11.5, INK, weight=600)
    return figure(out, 680, h + 4, "<b>Figure 2.</b> Mean recall (%) of each model alone on the 1,716 validation studies. Teachers in blue, our Phase I student in grey.")


def chart_mix():
    series = [("Better teacher alone", GRAY), ("Plain average of raw scores", ORANGE), ("Tuned mix", BLUE)]
    best = max(p[2]["pair_recall"] for p in PAIRS)
    top = 10 * (int(best // 10) + 1)
    sc = lambda v: 190 + v * 420 / top
    out, x = "", 190
    for n, c in series:
        out += f'<rect x="{x}" y="4" width="10" height="10" rx="2" fill="{c}"/>' + text(x + 15, 13, n, 10.5, SOFT)
        x += 32 + 6.0 * len(n)
    h = 30 + 66 * len(PAIRS)
    out += axis(190, 610, 26, h, range(0, top + 1, 10), sc)
    for i, (a, b, r) in enumerate(PAIRS):
        y = 34 + 66 * i
        vals = (r["pair_recall"] - r["synergy"], r["raw_average"], r["pair_recall"])
        out += text(180, y + 22, NAMES[a] + " +", 11.5, INK, "end") + text(180, y + 37, NAMES[b], 11.5, INK, "end")
        for j, (v, (_, c)) in enumerate(zip(vals, series)):
            out += hbar(190, y + 18 * j, sc(v) - 190, 16, c) + text(sc(v) + 6, y + 18 * j + 12, f"{v:.1f}", 10.5, INK, weight=600 if j == 2 else 400)
    return figure(out, 680, h + 22, "<b>Figure 3.</b> Mean recall (%) for each pair. Averaging the raw scores can fall below the better teacher. The tuned mix does not.")


def chart_synergy():
    hi = max(p[2]["synergy_hi"] for p in PAIRS)
    top = int(hi) + 1
    sc = lambda v: 210 + v * 390 / top
    h = 20 + 34 * len(PAIRS)
    step = 1 if top <= 6 else 2
    out = axis(210, 600, 6, h, range(0, top + 1, step), sc, "+{:g}")
    out += f'<line x1="210" x2="210" y1="6" y2="{h}" stroke="{SOFT}" stroke-width="1.5"/>'
    for i, (a, b, r) in enumerate(PAIRS):
        y = 26 + 34 * i
        out += text(198, y + 4, pair_name(a, b), 11.5, INK, "end")
        out += f'<line x1="{sc(r["synergy_lo"]):.1f}" x2="{sc(r["synergy_hi"]):.1f}" y1="{y}" y2="{y}" stroke="{BLUE}" stroke-width="2" stroke-linecap="round"/>'
        out += f'<circle cx="{sc(r["synergy"]):.1f}" cy="{y}" r="5" fill="{BLUE}" stroke="#fff" stroke-width="2"/>'
        out += text(sc(r["synergy_hi"]) + 9, y + 4, f"{r['synergy']:+.2f}", 11, INK, weight=600)
    return figure(out, 680, h + 22, "<b>Figure 4.</b> Synergy: percentage points gained over the better teacher alone. Lines show the 95% bootstrap interval.")


def pipeline():
    steps = [("Export", "Each teacher turns the same images and reports into embeddings"),
             ("Score alone", "Similarity matrix, ranks, recall"),
             ("Same scale", "One temperature per teacher"),
             ("Mix", "Weighted average of log-probabilities"),
             ("Score the pair", "Recall, synergy, interval, rescue rate")]
    boxes = '<div class="arrow">→</div>'.join(f'<div class="step"><b>{i}. {a}</b><span>{b}</span></div>' for i, (a, b) in enumerate(steps, 1))
    return f'<figure><div class="pipeline">{boxes}</div><figcaption><b>Figure 1.</b> The benchmark. No model is trained at any point.</figcaption></figure>'


# ------------------------------------------------------------------ build
def main():
    body = (ROOT / "docs" / "documentation.html").read_text()
    scope = {k: v for k, v in globals().items() if not k.startswith("__")}
    page = re.sub(r"\{\{(.+?)\}\}", lambda m: str(eval(m.group(1), scope)), body, flags=re.S)
    built = ROOT / "docs" / "_built.html"
    built.write_text(page)
    chrome = next(c for c in map(shutil.which, ("google-chrome", "chromium", "chromium-browser", "chrome")) if c)
    out = ROOT / "docs" / "Teacher_Benchmark_Documentation.pdf"
    subprocess.run([chrome, "--headless", "--no-sandbox", "--disable-gpu", "--no-pdf-header-footer", "--generate-pdf-document-outline",
                    f"--print-to-pdf={out}", built.as_uri()], check=True, capture_output=True, timeout=100)
    built.unlink()
    print("saved", out)


if __name__ == "__main__":
    main()
