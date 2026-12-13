"""Rebuild the one-page A0 landscape draft with Matplotlib.

Run from any directory: python path/to/poster_landscape_draft.py
Figures use verified point estimates from the study analysis.
"""
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image
import segno

OUT = Path(__file__).resolve().parent
WIDTH, HEIGHT = 1189, 841  # mm
paper, white, ink = "#FFFFFF", "#FFFFFF", "#101E4F"
navy, blue, muted = "#000E78", "#1F4FBF", "#394975"
mid, pale, tint, grid = "#5B8DE0", "#F2F6FD", "#DDE7F8", "#BCCDEA"
repo = "https://github.com/PateIsReal/ML_health"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
fig = plt.figure(figsize=(WIDTH / 25.4, HEIGHT / 25.4), facecolor=paper)
ax = fig.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, WIDTH), ylim=(HEIGHT, 0))
ax.axis("off")


def box(x, y, w, h, color):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none"))


def line(x0, y0, x1, y1, color=grid, lw=2):
    ax.plot([x0, x1], [y0, y1], color=color, lw=lw, solid_capstyle="round")


def label(x, y, value, size=22, color=ink, bold=False, align="left"):
    return ax.text(x, y, value, fontsize=size, color=color, va="top", ha=align,
                   fontweight="bold" if bold else "normal", linespacing=1.19)


def paragraph(x, y, value, chars, size=22, color=ink):
    label(x, y, textwrap.fill(value, width=chars), size, color)


def panel(x, y, w, h, color=pale, edge=grid, radius=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=color, edgecolor=edge, linewidth=1.5))


def section(x, y, w, heading):
    panel(x, y, w, 23, navy, navy, 3)
    label(x + 9, y + 4, heading, 31, white, True)


box(0, 0, WIDTH, 129, navy)
logo = np.asarray(Image.open(OUT / "assets" / "logo_uc3m.png").convert("RGBA")).copy()
logo[..., :3] = 255
ax.imshow(logo, extent=(32, 267, 35, 11), aspect="auto", interpolation="antialiased", zorder=3)
label(32, 43, "Can Routine ICU Data Warn of Sepsis\n1–6 Hours Before Estimated Onset?", 60, white, True)
label(33, 100, "Nutdaya Tipdubpai  ·  Machine Learning for Healthcare  ·  Project 3", 23, white)
line(674, 40, 674, 97, mid, 2)
label(692, 43, "The threshold changed who was warned", 29, "#C9DCFF", True)
paragraph(692, 61, "48% at a matched alert limit on Hospital B and 33% with the cutoff carried over from Hospital A.", 49, 25, white)
qr = np.array(list(segno.make(repo, error="m").matrix_iter(scale=1, border=4)), dtype=float)
ax.imshow(qr, extent=(1084, 1157, 92, 19), aspect="auto", cmap=ListedColormap([white, navy]),
          interpolation="nearest", zorder=3)
label(1120.5, 96, "Code & methods", 17, white, True, "center")

findings = [
    ("0.089 vs 0.036", "Recording history mattered",
     "AUROC loss after shuffling recording history versus shuffling measured values in one fitted model."),
    ("81 vs 109", "Better hourly ranking, fewer timely alerts",
     "Stays flagged by rolling LightGBM versus the reference forest out of 228, at the same alert limit on B."),
    ("46 hours", "First notifications could come much earlier",
     "Median lead among 73 later-onset stays under alert in time with the every-hour rule."),
]
for x, (number, heading, detail) in zip((32, 413, 794), findings):
    panel(x, 142, 363, 79, tint, tint)
    label(x + 11, 149, number, 47, blue, True)
    label(x + 11, 172, heading, 29, ink, True)
    paragraph(x + 11, 190, detail, 79, 24, muted)

L, C, R = 32, 372, 796
for x, w in [(L, 312), (C, 395), (R, 361)]:
    panel(x - 9, 235, w + 18, 535)
section(L, 242, 312, "Question & methodology")
section(C, 242, 395, "Results on Hospital B")
section(R, 242, 361, "Interpretation & ICU use")

label(L, 274, "Could an hourly score prompt earlier review?", 25, ink, True)
paragraph(L, 288, "Hourly vitals and irregular labs from PhysioNet/CinC 2019. The task was to warn 1–6 hours before estimated onset.", 72, 21)

label(L, 316, "Any lab result recorded (% of ICU hours)", 22, ink, True)
for x, name, pct in [(L, "Hospital A", 22.4), (L + 154, "Hospital B", 24.8)]:
    label(x, 329, name, 18, muted)
    box(x, 341, 103, 7, tint)
    box(x, 341, pct / 30 * 103, 7, blue)
    label(x + 107, 339, f"{pct:.1f}%", 19, navy, True)

stages = [
    ("Audit the label and split by stay", "A: 20,336 development stays. Hold out 4,000 on B (228 with sepsis).", False),
    ("Build features using past and current data", "Compare clinical bins, missingness flags and time since measurement.", False),
    ("Train and compare model families", "Trees and additive models, GRUs and attention, VAE and diffusion.", False),
    ("Test transfer and prediction horizons", "Compare A → B and B → A. Tune the primary alert cutoffs on A.", False),
    ("Count warnings and simulate alarms", "Score B on timely detection, false-alert stays and repeat notifications.", True),
]
for i, (heading, detail, highlight) in enumerate(stages):
    y = 368 + i * 41
    if i:
        ax.annotate("", (L + 156, y - 2), (L + 156, y - 12),
                    arrowprops={"arrowstyle": "-|>", "color": blue, "lw": 3})
    panel(L, y, 312, 31, navy if highlight else white, grid, 3)
    label(L + 8, y + 4, heading, 23, white if highlight else navy, True)
    label(L + 8, y + 17, detail, 17, "#C9DCFF" if highlight else muted)

label(L, 571, "What counts as a timely warning?", 22, ink, True)
box(L + 51, 589, 150, 17, tint)
line(L + 12, 598, L + 274, 598, grid, 2.5)
for i in range(6):
    ax.scatter(L + 62 + i * 25, 598, color=blue, s=75, zorder=4)
ax.scatter(L + 215, 598, color=navy, s=110, marker="D", zorder=4)
for x, text in [(L + 62, "−6 h"), (L + 187, "−1 h"), (L + 229, "Estimated onset")]:
    label(x, 607, text, 16, muted, align="center")
paragraph(L, 622, "One alert in the blue window counts. Estimated onset is the first positive challenge label plus six hours.", 74, 19, muted)

label(L, 647, "Original challenge-task baselines", 23, ink, True)
columns = (L + 3, L + 141, L + 207, L + 259)
for x, head in zip(columns, ("Model", "AUROC", "AP", "Utility")):
    label(x, 662, head, 17, blue, True)
for y, values in ((675, ("Logistic regression", "0.708", "0.040", "0.119")),
                  (689, ("LightGBM", "0.721", "0.041", "0.133"))):
    line(L, y - 3, L + 312, y - 3)
    for x, value in zip(columns, values):
        label(x, y, value, 18)
paragraph(L, 706, "A-selected utility cutoffs. LightGBM ECE on B: 0.003. On matched hours, AUROC was 0.584 for the qSOFA proxy and 0.717 for LightGBM.", 80, 17, muted)
paragraph(L, 744, "Adapted Yu et al.’s rolling windows and undersampling to the six-hour target.", 80, 17, muted)

label(C, 272, "Timely warnings at a matched alert limit", 27, ink, True)
paragraph(C, 290, "Each model is evaluated at a threshold flagging at most 20% of non-sepsis stays on B. This is a retrospective benchmark.", 85, 22, muted)
models = [("Reference forest", 109), ("Diffusion forest + flags", 103),
          ("Rolling LightGBM ensemble", 81), ("Binary GRU", 80), ("Irregular-event attention", 63)]
chart_x, scale = C + 125, 220 / 55
for pct in (0, 10, 20, 30, 40, 50):
    xpos = chart_x + pct * scale
    line(xpos, 325, xpos, 469, grid, 1)
    label(xpos, 476, f"{pct}%", 19, muted, align="center")
for i, (name, count) in enumerate(models):
    y = 332 + 27 * i
    pct = 100 * count / 228
    label(chart_x - 8, y + 1, name, 21, ink, bold=i == 0, align="right")
    box(chart_x, y, pct * scale, 14, blue if i == 0 else "#A9C4F0")
    label(chart_x + pct * scale + 5, y + 1, f"{pct:.1f}%", 22, ink, True)
paragraph(C, 498, "Diffusion forest versus reference: −2.6 percentage points (paired 95% CI −4.8 to +1.3).", 87, 21, muted)

label(C, 526, "The same forest, two different thresholds", 25, ink, True)
label(C + 395, 543, "Non-sepsis stays alerted", 16, muted, align="right")
for i, (count, name, false_alert, color) in enumerate([
    (76, "Carried over from A", "12.2%", mid),
    (109, "Matched on B", "20.0%", navy),
]):
    y = 556 + i * 25
    label(C, y + 1, name, 19, ink)
    bar_x = C + 96
    box(bar_x, y, count * 1.40, 12, color)
    label(bar_x + count * 1.40 + 7, y, f"{count}/228", 20, navy, True)
    label(C + 395, y, false_alert, 20, muted, align="right")
paragraph(C, 605, "In separate validation comparisons, the AUROC loss across hospitals was 0.05–0.07.", 95, 19, muted)

label(C, 644, "First-hour-positive stays were often missed", 25, ink, True)
label(C, 663, "Share missed by all nine tested variants", 20, muted)
for i, (name, count, n, color) in enumerate([
    ("Positive in ICU hour 1", 26, 42, navy),
    ("Later first positive", 67, 186, mid),
]):
    y = 685 + i * 26
    label(C, y + 1, name, 20, ink)
    bar_x = C + 121
    box(bar_x, y, 260 * count / n, 13, color)
    label(bar_x + 260 * count / n + 7, y, f"{count/n:.0%}  ({count}/{n})", 20, navy, True)

label(R, 275, "What information drove the score?", 25, ink, True)
label(R, 293, "AUROC drop after shuffling each input group", 19, muted)
for i, (name, value, color) in enumerate([
    ("Recording history", .089, navy),
    ("Measured values", .036, mid),
]):
    y = 311 + i * 19
    label(R, y, name, 19, ink)
    bar_x = R + 105
    box(bar_x, y, value * 2100, 10, color)
    label(bar_x + value * 2100 + 5, y - 1, f"{value:.3f}", 19, navy, True)
paragraph(R, 355, "SHAP attributed 36% of summed absolute contributions to recording history. In one true-positive example, recently charted FiO2 and temperature of 38 °C increased the score.", 87, 19, muted)
paragraph(R, 383, "The lactate association changed when measurement age was taken into account.", 86, 18, muted)

label(R, 417, "What changes when scores become alarms?", 24, ink, True)
label(R, 432, "Simulated notifications per 100 patient-days", 21, muted)
start, stretch = R + 7, 1.24
for index, (name, before, after, color) in enumerate([
    ("Every-hour rule", 173.528, 29.734, blue),
    ("Two-hour persistence", 238.292, 34.355, mid),
]):
    y = 459 + 30 * index
    label(R, y - 10, name, 20, ink, True)
    a, b = start + after * stretch, start + before * stretch
    line(a, y + 6, b, y + 6, grid, 4)
    ax.scatter(a, y + 6, s=100, color=color, zorder=4)
    ax.scatter(b, y + 6, s=100, facecolor=white, edgecolor=color, linewidths=3, zorder=4)
    label(a + 7, y + 8, f"{after:.0f} with snooze", 18, color)
    label(b + 7, y + 1, f"{before:.0f}", 20, color, True)
paragraph(R, 517, "Two-hour persistence means two consecutive hourly scores above its A-selected cutoff. It put 83/186 later-onset stays under alert in time, versus 73/186 with the one-hour rule.", 78, 21)
paragraph(R, 559, "An eight-hour snooze mutes repeat sounds. A muted stay can still count as under alert in the simulation.", 82, 20, muted)

label(R, 603, "Conclusion & limitations", 29, ink, True)
paragraph(R, 621, "A simple forest gives a useful reference for further evaluation. Coverage depends on the threshold and timing of onset. Recording patterns may differ by hospital. Onset was estimated and clinical benefit was unmeasured.", 79, 22)
label(R, 684, "Next step", 27, ink, True)
paragraph(R, 702, "Run a silent evaluation in a new ICU. Choose the threshold on local development data, then track calibration, missed cases and emitted notifications on later stays.", 79, 22)

box(0, 773, WIDTH, 68, navy)
label(32, 784, "Sources & reproducibility", 22, "#C9DCFF", True)
label(32, 798, "Reyna et al., Crit Care Med (2020) · Che et al., Sci Rep (2018) · Yu et al., Computing in Cardiology (2019)", 19, white)
label(32, 813, "Nazábal et al., Pattern Recognition (2020) · Shukla & Marlin, ICLR (2021) · PhysioNet/CinC Challenge 2019 data.", 17, white)
link = label(1156, 787, "github.com/PateIsReal/ML_health", 24, white, True, "right")
link.set_url(repo)
label(1156, 808, "Code and data preparation", 18, "#C9DCFF", align="right")

fig.savefig(OUT / "poster_landscape_draft.pdf",
            metadata={"Title": "Can Routine ICU Data Warn of Sepsis 1–6 Hours Before Estimated Onset?",
                      "Author": "Nutdaya Tipdubpai"})
plt.close(fig)
