"""A0 portrait poster (841 x 1189 mm), drawn with Matplotlib.

Run:  ~/ds_env/bin/python poster/poster_A0.py
Writes poster_A0.pdf and poster_A0_preview.png next to this file.
Text and numbers follow poster_text.md (checked against the notebooks and the raw data).
"""
from pathlib import Path
import textwrap

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle
import numpy as np
from PIL import Image
import segno

OUT = Path(__file__).resolve().parent
W, H = 841, 1189  # mm
white, ink, muted, soft = "#FFFFFF", "#101E4F", "#3F4F78", "#C9DCFF"
navy, blue, mid, pale_blue = "#000E78", "#1F4FBF", "#5B8DE0", "#A9C4F0"
pale, tint, grid = "#F2F6FD", "#DDE7F8", "#BCCDEA"
orange, teal, purple, green, grey = "#C0571A", "#0F7F86", "#7A5AA6", "#3E7D4F", "#9AA6BF"
repo = "https://github.com/PateIsReal/ML_health"
A_COL, B_COL = navy, orange  # hospital colours

plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "axes.edgecolor": grid,
                     "axes.labelcolor": muted, "xtick.color": muted, "ytick.color": muted,
                     "axes.spines.top": False, "axes.spines.right": False})
fig = plt.figure(figsize=(W / 25.4, H / 25.4), facecolor=white)
ax = fig.add_axes((0, 0, 1, 1))
ax.set(xlim=(0, W), ylim=(H, 0))
ax.axis("off")

PT = 0.3528  # mm per point
FS = 1.12    # global text scale


# ---------- helpers (coordinates in mm from the top-left corner) ----------
def box(x, y, w, h, color, z=1):
    ax.add_patch(Rectangle((x, y), w, h, facecolor=color, edgecolor="none", zorder=z))


def panel(x, y, w, h, color=pale, edge=grid, radius=4, lw=1.5, z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={radius}",
                                facecolor=color, edgecolor=edge, linewidth=lw, zorder=z))


def text(x, y, s, size=17, color=ink, bold=False, align="left", **kw):
    return ax.text(x, y, s, fontsize=size * FS, color=color, va="top", ha=align,
                   fontweight="bold" if bold else "normal", linespacing=1.25, zorder=5, **kw)


def para(x, y, s, width, size=17, color=ink, bold=False):
    """Wrap s to `width` mm; return the y just below it."""
    chars = max(10, int(width / ((0.62 if bold else 0.53) * size * FS * PT)))
    lines = textwrap.fill(s, chars).split("\n")
    text(x, y, "\n".join(lines), size, color, bold)
    return y + len(lines) * size * FS * PT * 1.25 + 2


def heading(x, y, s, size=19, color=ink):
    text(x, y, s, size, color, True)
    return y + size * FS * PT * 1.25 + 2


def section(x, y, w, title):
    panel(x, y, w, 20, navy, navy, 3, z=2)
    text(x + 7, y + 3.6, title, 24, white, True)
    return y + 27


def takeaway(x, y, w, s, size=15.5):
    """Highlighted 'what this means' line with a coloured bar on the left."""
    lines = textwrap.fill(s, int((w - 10) / (0.62 * size * FS * PT))).split("\n")
    h = len(lines) * size * FS * PT * 1.25 + 5
    box(x, y, w, h, tint, z=1.5)
    box(x, y, 2.5, h, blue, z=1.6)
    text(x + 6, y + 2.3, "\n".join(lines), size, navy, True)
    return y + h + 3


def inset(x, y, w, h):
    a = fig.add_axes((x / W, 1 - (y + h) / H, w / W, h / H))
    a.set_facecolor("none")
    a.tick_params(labelsize=15, length=0, pad=5)
    a.grid(axis="x", color=grid, lw=0.8)
    a.set_axisbelow(True)
    return a


def bar_labels(a, ys, vals, fmt, size=15, color=ink, dx=0.0):
    for yy, v in zip(ys, vals):
        a.text(v + dx, yy, fmt(v), va="center", fontsize=size, color=color, fontweight="bold")



# ---------- header ----------
HB = 170
box(0, 0, W, HB, navy)
logo = np.asarray(Image.open(OUT / "assets" / "logo_uc3m.png").convert("RGBA")).copy()
logo[..., :3] = 255
ax.imshow(logo, extent=(26, 243, 31, 9), aspect="auto", interpolation="antialiased", zorder=3)
text(26, 40, "Can Routine ICU Data Warn of Sepsis\n1–6 Hours Before Estimated Onset?", 46, white, True)
text(27, 95, "Nutdaya Tipdubpai  ·  Machine Learning for Healthcare  ·  Project 3  ·  UC3M 2026/27",
     19, soft)
qr = np.array(list(segno.make(repo, error="m").matrix_iter(scale=1, border=3)), dtype=float)
ax.imshow(qr, extent=(752, 815, 75, 12), aspect="auto", cmap=ListedColormap([white, navy]),
          interpolation="nearest", zorder=3)
text(783.5, 78, "Code & notebooks", 13, white, True, "center")
cards = [("48 of 100", "sepsis patients warned in time",
          "Our best model raised an alarm 1–6 h before sepsis for 109 of 228 patients in the test "
          "hospital."),
         ("2.5×", "doctors’ testing beats test results",
          "Hiding when tests were ordered hurt the model 2.5 times more than hiding the results."),
         ("1 in 3", "warnings lost in a new hospital",
          "With the alarm setting from hospital A, the same model warned 76 instead of 109 patients "
          "in hospital B.")]
cwid = (W - 52 - 2 * 12) / 3
for i, (num, head, detail) in enumerate(cards):
    cx = 26 + i * (cwid + 12)
    panel(cx, 110, cwid, 52, "#0B1D8C", "#2B3FA8", 3, z=2)
    text(cx + 8, 112.5, num, 29, "#FFD9B8", True)
    text(cx + 8, 128.5, head, 16.5, white, True)
    para(cx + 8, 137.5, detail, cwid - 16, 15, soft)

# ---------- three columns ----------
TOP = HB + 12
GAP = 18.5
CW = (W - 52 - 2 * GAP) / 3
X = [26 + i * (CW + GAP) for i in range(3)]
ends = []

# ===== column 1: sepsis, goal, what we want to find out; cohort =====
x = X[0]
y = section(x, TOP, CW, "1  Sepsis and our goal")
y = para(x, y, "Sepsis is life-threatening organ failure caused by the body’s own reaction to an "
         "infection (Sepsis-3) [2]. It is one of the leading causes of death in intensive care, "
         "and every hour of delayed treatment increases the risk of dying.", CW, 18)
y = para(x, y + 1.5, "ICU computers already record vital signs about every hour and blood tests "
         "whenever a doctor orders one. Could these routine data warn the team before sepsis "
         "starts? The data are messy: most values are missing, because tests are only done when "
         "someone is worried.", CW, 18)
y += 3
gy = y
end = para(x + 7, gy + 12.5, "Every hour, flag patients whose sepsis is likely to start in the next "
           "1–6 hours, without flooding staff with alarms.", CW - 14, 18, white, True)
panel(x, gy, CW, end - gy + 3, navy, navy, 3, z=2)
text(x + 7, gy + 3.5, "Our goal", 16, soft, True)
y = end + 8
y = heading(x, y, "To reach it, we want to find out:", 19)
rq = [("Missing data", "is the fact that a test was (not) done useful, and how should gaps be filled?"),
      ("Two hospitals", "does a model built in one hospital still work in another?"),
      ("Timing", "how far ahead can we warn, and should we count hours or patients?"),
      ("Alarms", "how do we turn a risk score into alarms staff can live with?"),
      ("Bedside score", "do the models beat the simple qSOFA score?"),
      ("Explanation", "does the model read the patient’s body or the doctors’ behaviour?")]
for head, body in rq:
    ax.scatter(x + 2.5, y + 3.8, s=55, color=blue, zorder=5)
    y = para(x + 8, y, f"{head}: {body}", CW - 8, 17) + 0.6

y = section(x, y + 4, CW, "2  Data: two US hospitals")
rows_d = [("ICU stays", "20,336", "20,000"), ("Developed sepsis", "8.8%", "5.7%"),
          ("Median age", "65 y", "62 y"), ("Median stay", "39 h", "38 h")]
text(x, y, "PhysioNet/CinC 2019 [1]", 16.5, blue, True)
text(x + 150, y, "A", 16.5, blue, True, "right"); text(x + CW, y, "B", 16.5, blue, True, "right")
y += 10
for lab, va_, vb in rows_d:
    ax.plot([x, x + CW], [y - 1.5, y - 1.5], color=grid, lw=1.2)
    text(x, y, lab, 17); text(x + 150, y, va_, 17, align="right"); text(x + CW, y, vb, 17, align="right")
    y += 10
y = para(x, y + 0.5, "Every model is built on hospital A and tested once on 4,000 unseen stays from "
     "hospital B (228 with sepsis).", CW, 16.5, muted)

# ===== column 2: data plots + definition of "warned in time" =====
y += 8
y = heading(x, y, "Both hospitals mix medical and surgical ICUs", 19)
a = inset(x + 12, y + 1, CW - 14, 34)
shares = {"A": [26.3, 26.9, 46.8], "B": [34.6, 34.9, 30.5]}
colors = [blue, teal, grey]
for k, (h, vals) in enumerate(shares.items()):
    left = 0
    for v, c, lab in zip(vals, colors, ["medical", "surgical", "unit not recorded"]):
        a.barh(1 - k, v, left=left, color=c, height=0.7, edgecolor="white", lw=2)
        a.text(left + v / 2, 1 - k, f"{lab} {v:.0f}%" if k == 0 else f"{v:.0f}%", ha="center",
               va="center", fontsize=14 if k == 0 else 16, color="white", fontweight="bold")
        left += v
a.set_yticks([1, 0], ["A", "B"], fontsize=18, color=ink, fontweight="bold")
a.set_xlim(0, 100); a.set_xticks([]); a.grid(False)
a.spines["bottom"].set_visible(False); a.spines["left"].set_visible(False)
y += 38
y = para(x, y, "Neither hospital is a single ICU type, and A leaves the unit blank for almost half "
         "of its stays.", CW, 16, muted)

y = heading(x, y + 4, "Vital signs every hour, blood tests rarely", 19)
y = para(x, y, "Average hours between two measurements (log scale).", CW, 16, muted)
rows = [("Heart rate", 1.08, 1.14), ("Blood pressure", 1.18, 1.16), ("Resp. rate", 1.11, 1.27),
        ("Temperature", 2.96, 2.95), ("Glucose", 8.2, 4.5), ("White cells", 13.3, 18.9),
        ("Creatinine", 15.2, 18.2), ("FiO2", 7.0, 43.5), ("pH", 8.7, 45.5),
        ("Lactate", 29.4, 52.6), ("Bicarbonate", 12.3, 500.0)]
a = inset(x + 50, y + 2, CW - 53, 132)
ypos = np.arange(len(rows))[::-1].astype(float)
ypos[4:] -= 0.6
for (name, va_, vb), yy in zip(rows, ypos):
    a.plot([va_, vb], [yy, yy], color=grid, lw=3.5, zorder=1)
    a.scatter([va_], [yy], s=120, color=A_COL, zorder=3)
    a.scatter([vb], [yy], s=120, color=B_COL, zorder=3)
a.set_yticks(ypos, [r[0] for r in rows], fontsize=16, color=ink)
a.tick_params(axis="x", labelsize=15.5)
a.set_xscale("log"); a.set_xlim(0.8, 800)
a.set_xticks([1, 3, 10, 30, 100, 500], ["1 h", "3 h", "10 h", "30 h", "100 h", "500 h"])
a.minorticks_off()
a.set_ylim(ypos.min() - 0.7, ypos.max() + 0.7)
a.axhline(ypos[3] - 0.8, color=grid, lw=1, ls="--")
a.text(0.83, ypos[0] + 0.45, "VITAL SIGNS", fontsize=13, color=muted, fontweight="bold")
a.text(0.83, ypos[4] + 0.45, "BLOOD TESTS", fontsize=13, color=muted, fontweight="bold")
a.scatter([], [], s=120, color=A_COL, label="Hospital A")
a.scatter([], [], s=120, color=B_COL, label="Hospital B")
a.legend(loc="upper right", fontsize=16, frameon=False, handletextpad=0.1, borderaxespad=0.1)
y += 144
y = takeaway(x, y, CW, "Hospital B almost never measures bicarbonate, pH or FiO2. A model that "
             "relies on these tests will struggle there.", 17)
ends.append(y)

# ===== column 3: methodology pipeline =====
x = X[1]
y = section(x, TOP, CW, "3  Methodology")
stages = [("Collect", "Hourly records of 40,336 ICU stays. Hospital A to build, hospital B kept "
           "aside for the final test. Patients never appear in both."),
          ("Prepare", "Fix units and impossible values. Onset = first sepsis label + 6 h [1], checked "
           "against Sepsis-3 [2, 3]. Carry each last value forward and add a “was it measured?” flag."),
          ("Train 27 models on A", "Simple: logistic regression, binned inputs [4], LightGBM, Random "
           "Forest. Longer history: rolling windows [5]. Smooth curves: KAAM [6], KAN [7]. Sequences: "
           "GRU [12, 13], attention [8, 9]. Gap filling: VAE [10], diffusion [11]."),
          ("Set the alarm on A", "Choose each model’s threshold on A so that at most 1 in 5 "
           "non-sepsis patients get an alarm. Try alarm rules: persistence and snooze."),
          ("Test once on B", "Per hour: AUROC, average precision, challenge utility. Per patient: "
           "warned in time? 95% intervals by resampling patients."),
          ("Explain", "SHAP values, scrambling test timing vs test values, and a look at the "
           "patients every model missed.")]
node_x = x + 10
for i, (head, body) in enumerate(stages):
    top = y
    text(x + 25, y + 0.3, head, 19.5, navy, True)
    end = para(x + 25, y + 10.5, body, CW - 27, 17, ink)
    ax.add_patch(Circle((node_x, top + 5.5), 8, facecolor=navy if i < 5 else teal, edgecolor="none",
                        zorder=4))
    text(node_x, top + 1.2, str(i + 1), 19, white, True, "center")
    if i < len(stages) - 1:
        ax.plot([node_x, node_x], [top + 14, end + 5], color=blue, lw=4, zorder=3)
        ax.annotate("", (node_x, end + 7), (node_x, end + 2),
                    arrowprops={"arrowstyle": "-|>", "color": blue, "lw": 3, "mutation_scale": 22},
                    zorder=3)
    y = end + 9
y = takeaway(x, y + 1, CW, "A is only used to build and tune; B is opened once, so the test "
             "result is honest.", 18)

y = heading(x, y + 4, "What counts as “warned in time”?", 19)
box(x + 50, y + 2, 150, 15, tint)
ax.plot([x + 6, x + CW - 6], [y + 9.5, y + 9.5], color=grid, lw=3)
for i in range(6):
    ax.scatter(x + 62 + i * 25, y + 9.5, color=blue, s=90, zorder=4)
ax.scatter(x + 216, y + 9.5, color=orange, s=150, marker="D", zorder=4)
for xx, s in [(x + 62, "6 h before"), (x + 187, "1 h before"), (x + 222, "sepsis")]:
    text(xx, y + 19, s, 15.5, orange if s == "sepsis" else muted, align="center")
y += 29
y = para(x, y + 1, "A sepsis patient counts as warned if at least one alarm sounds in the 6 hours "
         "before sepsis starts. To compare models fairly, every model may alarm on at most 1 in 5 "
         "patients who never develop sepsis.", CW, 16.5)
# ===== column 4: results 1 and 2 =====
y = section(x, y + 8, CW, "4  Results on hospital B")
y = heading(x, y, "① The best model: a simple forest", 19)
y = para(x, y, "Sepsis patients warned in time (of 228), every model at the same false-alarm level.",
         CW, 16, muted)
best = [("Random Forest + flags", 109, navy), ("Diffusion imputation + flags", 103, blue),
        ("Logistic regression", 95, pale_blue), ("LightGBM", 92, pale_blue),
        ("Rolling LightGBM ensemble", 81, pale_blue), ("GRU (sequence)", 80, pale_blue),
        ("Attention (sequence)", 63, pale_blue)]
a = inset(x + 82, y + 1, CW - 98, 86)
yy = np.arange(len(best))[::-1]
a.barh(yy, [b[1] for b in best], color=[b[2] for b in best], height=0.7)
a.set_yticks(yy, [b[0] for b in best], fontsize=16, color=ink)
a.get_yticklabels()[0].set_fontweight("bold")
a.tick_params(axis="x", labelsize=15.5)
a.set_xlim(0, 132); a.set_xticks([0, 50, 100])
bar_labels(a, yy, [b[1] for b in best], lambda v: f"{v}  ({v / 228:.0%})", 15.5, dx=2)
y += 97
y = takeaway(x, y, CW, "Best: a Random Forest given the latest value of 10 measurements plus a "
             "“was it measured?” flag for each. It warned 48% of sepsis patients 1–6 h early. "
             "Deep sequence models did not beat it.", 17)
y = para(x, y, "For reference, on the original challenge task LightGBM ranked hours with AUROC "
         "0.72 (0.5 = coin flip, 1 = perfect), the bedside qSOFA score only 0.58. Predictions "
         "were well calibrated (ECE 0.003). Warning 12 h ahead is harder than 3 h (0.76 vs 0.83).",
         CW, 15)
ends.append(y)


# ===== column 3: results 2–5 =====
x = X[2]
y = TOP
y += 4
y = heading(x, y, "② Good hourly scores ≠ more patients warned", 19)
y = para(x, y, "Standard metrics (AUROC, AP) grade every hour separately. A model can score well "
         "by being very sure about the same few patients hour after hour, while missing others. "
         "Example: 30 confident hours for one patient count 30 times, but warn only one person.",
         CW, 16.5)
a1 = inset(x + 2, y + 10, 112, 48)
a2 = inset(x + 134, y + 10, 112, 48)
for a_, vals, title, fmt, lim in [(a1, [0.0344, 0.0292], "Hourly score (AP)", lambda v: f"{v:.3f}", 0.045),
                                  (a2, [81, 109], "Patients warned", lambda v: f"{v:.0f}", 140)]:
    a_.barh([1, 0], vals, color=[orange, navy], height=0.64)
    a_.set_yticks([]); a_.set_xticks([]); a_.set_xlim(0, lim); a_.grid(False)
    a_.spines["bottom"].set_visible(False); a_.spines["left"].set_visible(False)
    a_.set_title(title, fontsize=16.5, color=ink, loc="left", fontweight="bold", pad=4)
    bar_labels(a_, [1, 0], vals, fmt, 16, dx=lim * 0.02)
text(x + 2, y + 61, "Rolling LightGBM ensemble", 15.5, orange, True)
text(x + 2, y + 68.5, "Random Forest + flags", 15.5, navy, True)
y += 79
y = takeaway(x, y, CW, "The ensemble had the best hourly score but warned 28 fewer patients. "
             "Judge an alarm system by patients warned, not by hours.", 17)
# ===== column 5: results 3, 4, 5 =====
y += 6
y = heading(x, y, "③ Knowing a test was done beats filling gaps", 19)
y = para(x, y, "A “was it measured?” flag is 1 when a new value arrived, 0 when it was copied "
         "forward. Patients warned (of 228) by the same forest, gaps filled three ways, "
         "without (○) and with (●) flags.", CW, 16, muted)
a = inset(x + 64, y + 4, CW - 68, 96)
rowsC = [("Carry last\nvalue forward", 70, 109), ("VAE\nfills gaps", 70, 96),
         ("Diffusion\nfills gaps", 61, 103)]
yc = np.array([2.2, 1.1, 0.0])
for (name, v0, v1), yy in zip(rowsC, yc):
    a.annotate("", (v1 - 2.2, yy), (v0 + 2.2, yy),
               arrowprops={"arrowstyle": "-|>", "color": blue, "lw": 3, "mutation_scale": 22})
    a.scatter([v0], [yy], s=170, facecolor="white", edgecolor=grey, lw=3, zorder=3)
    a.scatter([v1], [yy], s=170, color=navy, zorder=3)
    a.text(v0, yy + 0.3, str(v0), ha="center", fontsize=16, color=muted)
    a.text(v1, yy + 0.3, str(v1), ha="center", fontsize=16, color=navy, fontweight="bold")
a.set_yticks(yc, [r[0] for r in rowsC], fontsize=16, color=ink)
a.tick_params(axis="x", labelsize=15.5)
a.set_xlim(52, 118); a.set_ylim(-0.5, 2.75); a.set_xticks([60, 80, 100])
y += 110
y = takeaway(x, y, CW, "Smarter gap filling alone gave nothing (70 → 61–70). Adding the flag "
             "gained 26–42 patients every time: missing data carry information.", 17)

y += 3
y = heading(x, y, "④ Each hospital needs its own alarm setting", 19)
y = para(x, y, "The same forest on hospital B, with two alarm thresholds. Scores run lower in B, "
         "so the threshold from A fired less often there.", CW, 16, muted)
a = inset(x + 64, y + 2, CW - 68, 50)
a.barh([1, 0], [76, 109], color=[mid, navy], height=0.64)
a.set_yticks([1, 0], ["threshold\nfrom A", "threshold\nre-set on B"], fontsize=16, color=ink)
a.tick_params(axis="x", labelsize=15.5)
a.set_xlim(0, 215); a.set_xticks([0, 50, 100])
for k, v, fa in [(1, 76, "12%"), (0, 109, "20%")]:
    a.text(v + 2, k, f"{v} · {fa} false alarms", va="center", fontsize=15, color=ink,
           fontweight="bold")
y += 62
y = takeaway(x, y, CW, "Without re-tuning, the model lost a third of its warnings in the new "
             "hospital. Moving between hospitals also cost 0.05–0.07 AUROC.", 17)

y += 3
y = heading(x, y, "⑤ A snooze makes alarms bearable", 19)
y = para(x, y, "Snooze: after an alarm, stay silent for that patient for 8 h. Alarms per 100 "
         "patient-days (patients with sepsis after hour 1).", CW, 16, muted)
a = inset(x + 64, y + 8, CW - 68, 60)
rules = [("Two hours\nin a row", 238.3, 34.4, orange), ("Every\nhour", 173.5, 29.7, teal)]
for k, (name, before, after, col) in enumerate(rules):
    a.plot([after, before], [k, k], color=grid, lw=5, zorder=1, solid_capstyle="round")
    a.scatter([before], [k], s=170, facecolor="white", edgecolor=col, lw=3, zorder=3)
    a.scatter([after], [k], s=170, color=col, zorder=3)
    a.text(before, k + 0.32, f"{before:.0f}", ha="center", fontsize=16, color=col, fontweight="bold")
    a.text(after, k + 0.32, f"{after:.0f} with snooze", ha="left", fontsize=16, color=col,
           fontweight="bold")
a.set_yticks([0, 1], [r[0] for r in rules], fontsize=16, color=ink)
a.tick_params(axis="x", labelsize=15.5)
a.set(ylim=(-0.45, 1.8), xlim=(0, 265)); a.set_xticks([0, 100, 200])
y += 77
y = takeaway(x, y, CW, "An 8-hour snooze cut alarms about six-fold and still warned the same "
             "patients (73 of 186; 83 with the two-hours-in-a-row rule).", 17)

ends.append(y)


BOTTOM = max(ends) + 4
for x in X:
    panel(x - 7, TOP - 5, CW + 14, BOTTOM - TOP + 10, z=0.3)

# ---------- 5 interpretation band (2 x 2) ----------
IY = BOTTOM + 15
pw, pg = (W - 52 - 30) / 2, 30
section(26, IY, 330, "5  What did the model learn?")
para(366, IY + 1, "We opened the model to check whether it reads the patient or the way care is "
     "recorded.", W - 26 - 366, 17.5, navy, True)
ROWH = 76
PXY = [(26 + c * (pw + pg), IY + 30 + r * ROWH) for r in range(2) for c in range(2)]


def subpanel(i, title):
    px, py = PXY[i]
    text(px, py, title, 19.5, navy, True)
    return px, py


def side_text(px, py, s):
    para(px + 186, py + 12, s, pw - 186, 16.5)


# (i)
px, py = subpanel(0, "It watches the doctors, not only the patient")
a = inset(px + 66, py + 14, 105, 42)
a.barh([0, 1], [0.089, 0.036], color=[navy, pale_blue], height=0.62)
a.set_yticks([0, 1], ["test timing\nscrambled", "test values\nscrambled"], fontsize=15, color=ink)
a.set_xlim(0, 0.12); a.set_xticks([0, 0.05, 0.1]); a.invert_yaxis()
a.set_xlabel("drop in AUROC", fontsize=14)
bar_labels(a, [0, 1], [0.089, 0.036], lambda v: f"{v:.3f}", 15, dx=0.002)
side_text(px, py, "Scrambling when and how often tests were done hurt far more than scrambling the "
          "results. Doctors order tests when they are worried, and the model learns that worry.")

# (ii)
px, py = subpanel(1, "Time in the ICU was a trick")
a = inset(px + 66, py + 14, 105, 42)
a.barh([0, 1], [0.133, 0.248], color=[pale_blue, orange], height=0.62)
a.set_yticks([0, 1], ["without\nICU hour", "with\nICU hour"], fontsize=15, color=ink)
a.set_xlim(0, 0.33); a.set_xticks([0, 0.1, 0.2, 0.3])
a.set_xlabel("challenge utility score", fontsize=14)
bar_labels(a, [0, 1], [0.133, 0.248], lambda v: f"{v:.3f}", 15, dx=0.004)
side_text(px, py, "Adding “hours since admission” almost doubled the score, but only because long "
          "stays in this dataset are mostly sepsis stays: after hour 55 nearly every patient got an "
          "alarm. We removed it.")

# (iii)
px, py = subpanel(2, "Stale test results mislead")
a = inset(px + 66, py + 13, 108, 46)
a.axvline(1, color=muted, lw=1.2, ls="--")
a.errorbar([1.14], [0], xerr=[[0.14], [0.14]], fmt="o", color=navy, ms=9, capsize=5, lw=2.2)
a.scatter([0.84], [1], s=100, color=orange, zorder=3)
a.set_yticks([1, 0], ["last lactate,\ncopied\nforward", "lactate,\nage taken\ninto account"],
             fontsize=14, color=ink)
a.set_xscale("log"); a.set_xlim(0.7, 1.45)
a.set_xticks([0.8, 1, 1.2, 1.4], ["0.8", "1", "1.2", "1.4"]); a.minorticks_off()
a.text(0.84, 1.33, "lower risk?", ha="center", fontsize=14, color=orange, fontweight="bold")
a.text(1.14, 0.33, "higher risk", ha="center", fontsize=14, color=navy, fontweight="bold")
a.set_ylim(-0.6, 1.95)
a.set_xlabel("odds of sepsis per doubling", fontsize=14)
side_text(px, py, "Lactate is tested only every 1–2 days, so between tests we copy the last result "
          "forward and the model often sees a value many hours old. With those copies, high lactate "
          "oddly looked protective. Once each value’s age is taken into account, higher lactate "
          "means higher risk, as doctors expect.")

# (iv)
px, py = subpanel(3, "Who the model misses")
a = inset(px + 66, py + 14, 105, 42)
a.barh([0, 1], [20, 64.5], color=[orange, navy], height=0.62)
a.set_yticks([0, 1], ["missed\nby all", "caught\nby all"], fontsize=15, color=ink)
a.set_xlim(0, 85); a.set_xticks([0, 20, 40, 60, 80]); a.invert_yaxis()
a.set_xlabel("median ICU hour when sepsis starts", fontsize=14)
bar_labels(a, [0, 1], [20, 64.5], lambda v: f"h {v:g}", 15, dx=1)
side_text(px, py, "Missed patients get sepsis early, before much has been measured (lactate in 3% "
          "vs 48% of cases). 26 of the 42 patients already septic at admission were missed by every "
          "model.")
ax.plot([26 + pw + pg / 2] * 2, [IY + 30, IY + 30 + 2 * ROWH - 8], color=grid, lw=1.2)
ax.plot([26, W - 26], [IY + 30 + ROWH - 6] * 2, color=grid, lw=1.2)
IEND = IY + 30 + 2 * ROWH
panel(19, IY - 5, W - 38, IEND - IY + 5, z=0.3)

# ---------- conclusion row ----------
by = IEND + 10
bw = (W - 52 - 2 * 12) / 3
band = [("Conclusion", "Routine ICU data can warn about half of sepsis patients 1–6 hours early. A "
         "simple forest that knows which tests were done beat complex deep models. The alarm "
         "setting must be re-tuned in each hospital, and a snooze keeps the alarm load bearable."),
        ("Limitations", "Retrospective: built and tested on past patient records, never used live. "
         "Sepsis start is estimated from the challenge label, and the data cannot fully rebuild the "
         "clinical definition. Early cases with little data are often missed, and we cannot tell "
         "whether earlier alarms change treatment."),
        ("Next step", "Run the model silently in another ICU: set its alarm on local data first, then "
         "count patients warned in time, missed early cases and alarms per day before any "
         "clinical use [14].")]
BH = 62
for i, (head, body) in enumerate(band):
    bx = 26 + i * (bw + 12)
    panel(bx, by, bw, BH, navy if i == 2 else tint, navy if i == 2 else tint, 4)
    text(bx + 8, by + 4, head, 19, white if i == 2 else navy, True)
    para(bx + 8, by + 14, body, bw - 16, 16.5, white if i == 2 else ink)

# ---------- references footer ----------
RY = by + BH + 10
box(0, RY, W, H - RY, navy)
text(26, RY + 4, "References", 13, soft, True)
refs = [
    "[1] Reyna MA et al. Early prediction of sepsis from clinical data: the PhysioNet/CinC "
    "Challenge 2019. Crit Care Med 2020;48:210–7.",
    "[2] Singer M et al. The Third International Consensus Definitions for Sepsis and Septic Shock "
    "(Sepsis-3). JAMA 2016;315:801–810.",
    "[3] Rice TW et al. Comparison of the SpO2/FiO2 ratio and the PaO2/FiO2 ratio in patients with "
    "acute lung injury or ARDS. Chest 2007;132:410–417.",
    "[4] Fayyad UM, Irani KB. Multi-interval discretization of continuous-valued attributes for "
    "classification learning. IJCAI 1993.",
    "[5] Yu et al. Computing in Cardiology 2019, paper CinC2019-067 (rolling windows and undersampling).",
    "[6] Kolmogorov–Arnold additive model (KAAM). arXiv:2509.16750, 2025.",
    "[7] Liu Z et al. KAN: Kolmogorov–Arnold networks. arXiv:2404.19756, 2024.",
    "[8] Horn M et al. Set functions for time series (SeFT). ICML 2020.",
    "[9] Shukla SN, Marlin BM. Multi-time attention networks for irregularly sampled time series. "
    "ICLR 2021.",
    "[10] Nazábal A et al. Handling incomplete heterogeneous data using VAEs (HI-VAE). Pattern "
    "Recognit 2020;107:107501.",
    "[11] Tashiro Y et al. CSDI: conditional score-based diffusion models for probabilistic time "
    "series imputation. NeurIPS 2021.",
    "[12] Desai A et al. TimeVAE: a variational auto-encoder for multivariate time series generation. "
    "arXiv:2111.08095, 2021.",
    "[13] Apellániz PA, Parras J, Zazo S. An improved tabular data generator with VAE-GMM integration. "
    "EUSIPCO 2024:1886–1890.",
    "[14] Vasey B et al. Reporting guideline for early-stage clinical evaluation of AI decision "
    "support: DECIDE-AI. Nat Med 2022;28:924–33.",
    "Data: physionet.org/content/challenge-2019 (Goldberger AL et al., Circulation "
    "2000;101:e215–e220).",
]
colw = (W - 52) / 2
for i, r in enumerate(refs):
    col, row = divmod(i, 8)
    para(26 + col * colw, RY + 13 + row * 8, r, colw - 6, 9.5, white)

fig.savefig(OUT / "poster_A0.pdf",
            metadata={"Title": "Can Routine ICU Data Warn of Sepsis 1–6 Hours Before Estimated Onset?",
                      "Author": "Nutdaya Tipdubpai"})
fig.savefig(OUT / "poster_A0_preview.png", dpi=40)
plt.close(fig)
print("saved", OUT / "poster_A0.pdf")

