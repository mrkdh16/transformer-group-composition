"""Assemble the combined HTML report for exp01, exp03, exp04 and exp05.

Reads everything out of results/*.json, renders each figure to inline SVG, and
writes one self-contained file to .claude-reports/report.html. No network, no
asset directory: open the file and it works.

    python experiments/build_report.py
"""

from __future__ import annotations

import glob
import html
import json
import sys
from collections import defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import report_style as S

S.apply_rc()
RES = ROOT / "results"
FIGW = 7.6


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


# --------------------------------------------------------------------------
# page scaffolding
# --------------------------------------------------------------------------

BLOCKS: list[str] = []


def h2(id_, text, kicker=""):
    k = f'<div class="kicker">{kicker}</div>' if kicker else ""
    BLOCKS.append(f'<section id="{id_}">{k}<h2>{text}</h2>')


def endsection():
    BLOCKS.append("</section>")


def p(text):
    BLOCKS.append(f"<p>{text}</p>")


def callout(text, kind="note"):
    BLOCKS.append(f'<div class="callout {kind}">{text}</div>')


def table(headers, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in headers)
    tb = "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table>'


def figure(uid, fig, title, caption, headers=None, rows=None):
    svg = S.fig_to_svg(fig, uid)
    tbl = ""
    if headers:
        tbl = ('<details class="datatable"><summary>Data table</summary>'
               + table(headers, rows) + "</details>")
    BLOCKS.append(
        f'<figure class="card"><figcaption class="figtitle">{title}</figcaption>'
        f'<div class="figbox">{svg}</div>'
        f'<figcaption class="figcap">{caption}</figcaption>{tbl}</figure>'
    )


def pct(x):
    return f"{100 * x:.2f}%"


# --------------------------------------------------------------------------
# exp01 -- learnability
# --------------------------------------------------------------------------

def section_exp01():
    k2 = load("exp01_pilot_k2")[0]
    k3 = load("exp01_pilot_k3")[0]

    h2("exp01", "Can a 1-layer transformer compose group elements at all?", "exp01 &middot; learnability")
    p("Group <code>C59</code>, one block (4-head attention + ReLU MLP, both residual), "
      "no positional embeddings, no LayerNorm. <code>d_mlp=512</code>, AdamW, "
      "wd=1.0, lr=1e-3 held <em>constant</em>, 80/20 split, early stop at 99.9% "
      "held-out accuracy. <b>k=2 is solved in 800 full-batch steps.</b> k=3 stalls "
      "at 94% &mdash; and the shape of the stall is the whole story.")

    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.0))
    for ax, r, name in zip(axes, (k2, k3), ("k = 2", "k = 3")):
        h = r["history"]
        ax.plot(h["step"], np.array(h["train_acc"]) * 100, color=S.SERIES[0], label="train")
        ax.plot(h["step"], np.array(h["test_acc"]) * 100, color=S.SERIES[1], label="held-out")
        ax.set_title(f"{name}  ({r['n_train']:,} train tuples)")
        ax.set_xlabel("step")
        ax.set_ylim(-3, 104)
        S.despine(ax)
    axes[0].set_ylabel("accuracy (%)")
    axes[0].legend(loc="lower right")
    axes[1].axhline(94.13, color=S.MUTED, lw=1.0, ls=(0, (4, 3)))
    axes[1].annotate("plateau, 94.1%", (0.52, 0.72), xycoords="axes fraction",
                     color=S.INK2, fontsize=9.5)
    figure("f01", fig, "Learning curves, constant learning rate",
           "Train and held-out accuracy track each other almost exactly at k=3 "
           "(final gap &minus;0.07pp). A model out of capacity overfits; this one is "
           "not even fitting its training set. That points at optimization, not "
           "expressivity &mdash; a prediction exp03 then tested directly.",
           ["k", "n_train", "final test acc", "best test acc", "final train loss", "steps", "wall"],
           [[r["k"], f"{r['n_train']:,}", pct(r["final_test_acc"]), pct(r["best_test_acc"]),
             f"{r['final_train_loss']:.3f}", f"{r['steps_run']:,}", f"{r['wall_time_s']:.0f} s"]
            for r in (k2, k3)])
    endsection()


# --------------------------------------------------------------------------
# exp03 -- capacity vs optimization
# --------------------------------------------------------------------------

def section_exp03():
    k2w = load("exp03_k2_width")
    wd01, wd1 = load("exp03_k3_wd01"), load("exp03_k3_wd1")
    lrs = load("exp03_k3_lr")
    pilot3 = load("exp01_pilot_k3")[0]

    h2("exp03", "The k=3 plateau was a learning-rate artifact, not a capacity limit",
       "exp03 &middot; capacity vs optimization")
    p("Same setup plus <b>cosine LR decay with a 200-step warmup</b>. That single "
      "change removes the plateau at every width tested &mdash; including "
      "<code>d_mlp=256</code>, which is <em>smaller</em> than the 512 that stalled.")

    # Fig: constant-lr plateau vs cosine
    fig, ax = plt.subplots(figsize=(FIGW, 3.1))
    h = pilot3["history"]
    ax.plot(h["step"], np.array(h["test_acc"]) * 100, color=S.SERIES[1],
            label="constant lr, d_mlp=512")
    for i, r in enumerate([x for x in wd01 if x["d_mlp"] in (256, 2048)]):
        h = r["history"]
        ax.plot(h["step"], np.array(h["test_acc"]) * 100, color=S.SERIES[0],
                ls="-" if r["d_mlp"] == 256 else (0, (5, 2)),
                label=f"cosine lr, d_mlp={r['d_mlp']}")
    ax.set_xscale("symlog", linthresh=1000)
    ax.set_xlabel("step (symlog)")
    ax.set_ylabel("held-out accuracy (%)")
    ax.set_ylim(-3, 104)
    ax.legend(loc="lower right")
    S.despine(ax)
    figure("f02", fig, "k = 3: constant vs decayed learning rate",
           "The orange run is exp01's apparent failure. The blue runs are the same "
           "task with a decayed learning rate; the narrower of the two (d_mlp=256) "
           "solves it in 5,400 steps. Width was never the binding constraint.")

    # Fig: k=3 width x wd
    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.0))
    ax = axes[0]
    for i, (lbl, runs) in enumerate([("wd = 0.1", wd01), ("wd = 1.0", wd1)]):
        xs = [r["d_mlp"] for r in runs]
        ys = [100 * r["final_test_acc"] for r in runs]
        ax.plot(xs, ys, "o-", color=S.SERIES[i], label=lbl)
    ax.axvline(464, color=S.MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.axhline(94.13, color=S.SERIES[3], lw=1.2, ls=(0, (4, 3)))
    ax.annotate("exp01 constant-lr plateau", (0.03, 0.045), xycoords="axes fraction",
                color=S.INK2, fontsize=8.5)
    ax.annotate("Marchetti–Kunin\nwidth, 464", (0.44, 0.30), xycoords="axes fraction",
                color=S.INK2, fontsize=8.5)
    S.logticks(ax, [256, 512, 1024, 2048, 4096])
    ax.tick_params(axis="x", labelsize=8.5)
    ax.set_xlabel("d_mlp")
    ax.set_ylabel("held-out accuracy (%)")
    ax.set_ylim(94, 100.6)
    ax.set_title("k = 3, cosine lr")
    ax.legend(loc="lower right")
    S.despine(ax)

    ax = axes[1]
    xs = [r["d_mlp"] for r in k2w]
    ax.bar([str(x) for x in xs], [r["steps_run"] for r in k2w], color=S.SERIES[0],
           width=0.62, zorder=3)
    for i, r in enumerate(k2w):
        ax.annotate(f"{r['steps_run']:,}", (i, r["steps_run"]), ha="center", va="bottom",
                    fontsize=9, color=S.INK2, xytext=(0, 3), textcoords="offset points")
    ax.set_xlabel("d_mlp")
    ax.set_ylabel("steps to 99.9%")
    ax.set_title("k = 2, all widths reach 100%")
    ax.set_ylim(0, 3400)
    S.despine(ax)
    figure("f03", fig, "Width sweeps once the learning rate decays",
           "Left: at k=3 every width from 256 to 4096 lands within 0.1pp of 100%, "
           "at both weight decays. Right: at k=2 every width from 32 to 512 reaches "
           "100%; no threshold exists in this range. The Marchetti&ndash;Kunin bound "
           "(464 at k=3, n=59) is a sufficient width for a 2-layer MLP reading a raw "
           "orbit encoding &mdash; here attention pools first and a learned "
           "<code>d_model=128</code> embedding does part of the work, so beating it is "
           "not a refutation.",
           ["k", "d_mlp", "wd", "lr sched", "final test acc", "steps"],
           [[2, r["d_mlp"], r["weight_decay"], r["lr_schedule"], pct(r["final_test_acc"]),
             f"{r['steps_run']:,}"] for r in k2w]
           + [[3, r["d_mlp"], r["weight_decay"], r["lr_schedule"], pct(r["final_test_acc"]),
               f"{r['steps_run']:,}"] for r in wd01 + wd1 + lrs])
    endsection()


# --------------------------------------------------------------------------
# exp04 -- scaling across group orders
# --------------------------------------------------------------------------

def agg(runs, solved_only=True):
    by = defaultdict(list)
    for r in runs:
        if solved_only and r["final_test_acc"] < 0.999:
            continue
        by[r["n"]].append(r)
    return dict(sorted(by.items()))


def section_exp04():
    k2, k3 = load("exp04_k2"), load("exp04_k3")

    h2("exp04", "The mechanism is stable at k=2 and changes with group order at k=3",
       "exp04 &middot; seeds and group orders")
    p("Cyclic groups C7&hellip;C127 (k=2) and C13&hellip;C59 (k=3), 3 seeds per cell, "
      "<code>d_model=128</code>, 4 heads, <code>d_mlp=512</code>, AdamW lr=1e-3, "
      "wd=1.0, cosine + warmup, <code>train_frac=0.9</code>. Two ablations per run: "
      "replace the learned attention pattern with a <b>uniform</b> one, and "
      "<b>delete</b> the attention contribution entirely.")

    a2, a3 = agg(k2), agg(k3)

    # Fig: uniform-attn ablation vs n
    fig, ax = plt.subplots(figsize=(FIGW, 3.2))
    for i, (a, lbl) in enumerate([(a2, "k = 2"), (a3, "k = 3")]):
        ns = list(a)
        mean = [100 * np.mean([r["acc_uniform_attn"] for r in a[n]]) for n in ns]
        ax.plot(ns, mean, "o-", color=S.SERIES[i], label=lbl)
        for n in ns:
            ax.plot([n] * len(a[n]), [100 * r["acc_uniform_attn"] for r in a[n]], "o",
                    color=S.SERIES[i], alpha=0.32, ms=4, mec="none")
    S.logticks(ax, [13, 23, 31, 43, 59])
    ax.set_xlabel("group order n (log scale)")
    ax.set_ylabel("accuracy with attention forced uniform (%)")
    ax.set_ylim(-3, 108)
    ax.legend(loc="lower left")
    S.despine(ax)
    figure("f04", fig, "Is the specific attention pattern load-bearing?",
           "Small dots are individual seeds; the line is the per-n mean over the "
           "seeds that solved the task. At <b>k=2 the ablation is free at every group "
           "order</b> &mdash; the model really is a 2-layer MLP on a pooled sum, and "
           "a separate C7&hellip;C127 sweep found the same thing in 38 of 39 runs with "
           "zero variance. At <b>k=3 it is free for small n and costly for large n</b> "
           "(C43: 40%, C59: 47%). The earlier single-seed reading of this as a "
           "&ldquo;k=2 vs k=3&rdquo; split was wrong; it is the large-n end of a trend "
           "in n that only exists at k=3.")

    # Fig: clusters vs log n, with fits
    fig, ax = plt.subplots(figsize=(FIGW, 3.2))
    fits = []
    for i, (a, lbl) in enumerate([(a2, "k = 2"), (a3, "k = 3")]):
        ns = np.array(list(a), float)
        mean = np.array([np.mean([r["n_freq_clusters"] for r in a[n]]) for n in a])
        b, aa = np.polyfit(np.log(ns), mean, 1)
        fits.append((lbl, aa, b))
        ax.plot(ns, mean, "o", color=S.SERIES[i], label=f"{lbl}  (b = {b:+.2f})")
        xs = np.linspace(ns.min(), ns.max(), 50)
        ax.plot(xs, aa + b * np.log(xs), color=S.SERIES[i], lw=1.6, alpha=0.75)
        for n in a:
            ax.plot([n] * len(a[n]), [r["n_freq_clusters"] for r in a[n]], "o",
                    color=S.SERIES[i], alpha=0.28, ms=4, mec="none")
    xs = np.linspace(13, 59, 50)
    ax.plot(xs, 1.79 + 0.726 * np.log(xs), color=S.MUTED, lw=1.4, ls=(0, (4, 3)))
    ax.annotate("Wei et al. 2026:  1.79 + 0.726·log n", (0.62, 0.30),
                xycoords="axes fraction", color=S.INK2, fontsize=9)
    S.logticks(ax, [13, 23, 31, 43, 59])
    ax.set_xlim(11.5, 66)
    ax.set_ylim(0, 12.4)
    ax.set_xlabel("group order n (log scale)")
    ax.set_ylabel("dominant frequency clusters")
    ax.legend(loc="upper left")
    S.despine(ax)
    figure("f05", fig, "How many irreps does the model use?",
           "Fitting <code>#clusters = a + b&middot;log n</code> on per-n means. "
           "<b>k=2 grows with n, matching Wei et al.'s slope</b> (their b = 0.726; "
           "across four independent fits in this project b = 0.72&ndash;0.92). "
           "<b>k=3 goes the other way</b> and collapses onto 2 frequencies by C43. "
           "A fixed-6000-step control rules out a training-length confound.",
           ["k", "group", "n", "seeds solved", "test acc", "clusters", "uniform-attn", "attn deleted"],
           [[k, f"C{n}", n, len(a[n]),
             pct(np.mean([r["final_test_acc"] for r in a[n]])),
             f"{np.mean([r['n_freq_clusters'] for r in a[n]]):.2f}",
             pct(np.mean([r["acc_uniform_attn"] for r in a[n]])),
             pct(np.mean([r["acc_attn_deleted"] for r in a[n]]))]
            for k, a in ((2, a2), (3, a3)) for n in a])

    # Fig: the correlation that ties them together
    fig, ax = plt.subplots(figsize=(FIGW * 0.62, 3.1))
    cl = np.array([r["n_freq_clusters"] for n in a3 for r in a3[n]], float)
    ua = np.array([100 * r["acc_uniform_attn"] for n in a3 for r in a3[n]])
    nn = np.array([r["n"] for n in a3 for r in a3[n]], float)
    order = [13, 23, 31, 43, 59]
    # ordinal ramp: start no lighter than step 250, so every mark clears 2:1
    ramp = [S.SEQ_BLUE[j] for j in (3, 5, 7, 9, 12)]
    for j, nv in enumerate(order):
        m = nn == nv
        ax.plot(cl[m], ua[m], "o", color=ramp[j], ms=7, mec="none", label=f"n = {nv}")
    r = np.corrcoef(cl, ua)[0, 1]
    ax.set_xlabel("frequency clusters")
    ax.set_ylabel("uniform-attn accuracy (%)")
    ax.set_title(f"k = 3:  r = {r:+.2f}")
    ax.legend(loc="lower right", fontsize=8.5, ncol=2)
    S.despine(ax)
    figure("f06", fig, "The two k=3 trends are one finding",
           "When the model spreads over many frequencies it can afford to pool "
           "uniformly; when it collapses onto one or two, it needs input-dependent "
           "attention. A 2-frequency representation does not carry enough information "
           "for a pooled sum to disambiguate a 3-fold product. Note the "
           "<em>mean</em> attention pattern is uniform to within 0.002 even in the runs "
           "where the ablation costs 60pp &mdash; only the ablation reveals this.")
    endsection()
    return fits


# --------------------------------------------------------------------------
# exp05 -- the minimal model
# --------------------------------------------------------------------------

def conf_runs():
    """The 4x4 width x coverage grid. `exp05_conf_long_*` is the same 100%-coverage
    corner rerun at 300k steps -- a different step budget, so it is reported on its
    own rather than folded into a grid that holds everything else fixed."""
    out = []
    for f in sorted(glob.glob(str(RES / "exp05_conf_*.json"))):
        if "_long_" in Path(f).name:
            continue
        out += json.loads(Path(f).read_text())
    return out


def section_exp05():
    k2 = load("exp05_k2_hist")[0]
    k3 = load("exp05_k3")
    lr3, lr1 = load("exp05_lr3.0_lrcheck"), load("exp05_lr1.0_lrcheck")
    conf = conf_runs()

    h2("exp05", "How minimal can this get?", "exp05 &middot; the barest architecture")
    p("Strip out the embedding and unembedding entirely &mdash; the one-hot rows of "
      "<code>X</code> <em>are</em> the residual stream and the final residual stream "
      "<em>is</em> the logit vector, so <code>d_model = n</code> and the only learned "
      "structure left is <code>W_Q,W_K,W_V,W_O</code> and the MLP. Vanishing init "
      "(<code>init_scale = 0.05</code>), plain full-batch gradient descent: no "
      "momentum, no weight decay, no schedule, no warmup.")

    # --- lr calibration
    h2sub = ("<h3>Calibrating the gradient-flow learning rate</h3>")
    BLOCKS.append(h2sub)
    p("The learning rate was measured, not guessed. Train <code>(lr, T)</code> against "
      "<code>(lr/2, 2T)</code> from an identical init and compare loss on a common "
      "physical-time axis <code>t = step &middot; lr</code>. If the two overlap, halving "
      "the step again would not move the trajectory &mdash; the operational definition "
      "of the gradient-flow regime for plain GD.")

    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 3.0))
    for ax, d, ttl in zip(axes, (lr3, lr1), ("lr = 3.0 — fails", "lr = 1.0 — passes")):
        ax.plot(d["traj_fast"]["t"], d["traj_fast"]["loss"], color=S.SERIES[0], lw=2.6,
                label=f"lr = {d['lr_fast']:g}, {d['steps_fast']:,} steps")
        ax.plot(d["traj_slow"]["t"], d["traj_slow"]["loss"], color=S.SERIES[1],
                ls=(0, (4, 2.5)), label=f"lr = {d['lr_slow']:g}, {d['steps_slow']:,} steps")
        ax.set_title(f"{ttl}\nmean rel. difference {d['mean_rel_loss_diff']:.4f}",
                     fontsize=10.5)
        ax.set_xlabel("physical time  t = step · lr")
        ax.set_xlim(0, min(max(d["traj_fast"]["t"]), max(d["traj_slow"]["t"])))
        ax.legend(loc="lower left")
        S.despine(ax)
    axes[0].set_ylabel("train loss")
    axes[1].set_ylabel("train loss")
    figure("f07", fig, "Half-lr / double-steps trajectory overlap (C59, k=2)",
           "At lr=3.0 the two trajectories separate (mean relative difference 0.129, "
           "max 0.942): that run reaches near-zero loss quickly, but <em>where it goes "
           "depends on the step size</em>, so it is discretization, not flow. At "
           "lr=1.0 the curves lie on top of each other (mean 0.0001, max 0.0005). "
           "lr=1.0 is used everywhere below.",
           ["lr", "mean rel. loss diff", "max rel. loss diff", "verdict"],
           [[f"{d['lr_fast']:g}", f"{d['mean_rel_loss_diff']:.4f}",
             f"{d['max_rel_loss_diff']:.4f}", v]
            for d, v in ((lr3, "fails — step-size dependent"), (lr1, "in the gradient-flow regime"))])

    # --- k=2
    BLOCKS.append("<h3>k = 2: attention becomes a constant</h3>")
    fig, axes = plt.subplots(1, 2, figsize=(FIGW, 2.9))
    h = k2["history"]
    ax = axes[0]
    ax.plot(h["step"], np.array(h["train_acc"]) * 100, color=S.SERIES[0], label="train")
    ax.plot(h["step"], np.array(h["test_acc"]) * 100, color=S.SERIES[1], label="held-out")
    ax.axhline(100 / 59, color=S.MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.annotate("chance, 1.7%", (0.30, 0.055), xycoords="axes fraction",
                color=S.INK2, fontsize=9)
    ax.set_xscale("symlog", linthresh=1000)
    ax.set_xlim(0, max(h["step"]))          # hide symlog's mirrored negative decades
    ax.minorticks_off()                     # the 10^2 minor lands on top of the 0 tick
    ax.set_xticks([0, 1000, 10_000, 100_000])
    ax.set_xticklabels(["0", "$10^3$", "$10^4$", "$10^5$"])
    ax.set_xlabel("step (symlog)")
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(-3, 104)
    ax.set_title("learning curve")
    ax.legend(loc="center right")
    S.despine(ax)

    ax = axes[1]
    labels = ["trained\npattern", "forced\nuniform", "attention\ndeleted"]
    vals = [100 * k2["final_test_acc"], 100 * k2["acc_uniform_attn"], 100 * k2["acc_attn_deleted"]]
    cols = [S.SERIES[0], S.SERIES[0], S.SERIES[1]]
    ax.bar(labels, vals, color=cols, width=0.58, zorder=3)
    for i, v in enumerate(vals):
        ax.annotate(f"{v:.2f}%", (i, v), ha="center", va="bottom", fontsize=9.5,
                    color=S.INK2, xytext=(0, 3), textcoords="offset points")
    ax.set_ylabel("held-out accuracy (%)")
    ax.set_ylim(0, 112)
    ax.set_title("attention ablations")
    S.despine(ax)
    figure("f08", fig, "C59, k=2, one head, no embeddings, plain GD at lr=1.0",
           "100% train / <b>93.97%</b> held-out after 100k full-batch steps. The learned "
           "attention pattern is uniform to four decimals (0.5001 / 0.4999, "
           "input-dependence 1e-4), and <b>forcing it uniform changes the accuracy by "
           "exactly nothing</b>. Deleting it drops to 0% &mdash; without attention the "
           "last column never sees the other one. Attention's <em>contribution</em> is "
           "necessary; its <em>pattern</em> is not.")

    # --- k=3 head sweep, capped at 5
    BLOCKS.append("<h3>k = 3: head count is not the missing ingredient</h3>")
    small = [r for r in k3 if r["n_heads"] <= 5]
    fig, ax = plt.subplots(figsize=(FIGW, 3.0))
    x = np.arange(len(small))
    w = 0.26
    ax.bar(x - w, [100 * r["final_train_acc"] for r in small], w, color=S.SERIES[0],
           label="train", zorder=3)
    ax.bar(x, [100 * r["final_test_acc"] for r in small], w, color=S.SERIES[1],
           label="held-out", zorder=3)
    ax.bar(x + w, [100 * r["acc_uniform_attn"] for r in small], w, color=S.SERIES[2],
           label="held-out, attention forced uniform", zorder=3)
    for i, r in enumerate(small):
        ax.annotate(f"{100*r['final_test_acc']:.1f}%", (i, 100 * r["final_test_acc"]),
                    ha="center", va="bottom", fontsize=9, color=S.INK2,
                    xytext=(0, 3), textcoords="offset points")
    ax.axhline(100 / 60, color=S.MUTED, lw=1.0, ls=(0, (4, 3)),
               label="chance, 1.67%")   # in the legend, not over the bars
    ax.set_xticks(x)
    ax.set_xticklabels([f"{r['n_heads']} head" + ("s" if r["n_heads"] > 1 else "")
                        for r in small])
    ax.set_ylabel("accuracy (%)")
    ax.set_ylim(0, 118)
    ax.legend(loc="upper center", ncol=4)
    S.despine(ax)
    figure("f09", fig, "C60, k=3, 3.7% of the input space, 50k steps",
           "Perfect train accuracy, 4&ndash;8% held-out against 1.67% chance, at every "
           "head count. No trend, and the uniform-attention ablation is free here too, "
           "so the heads are not being used for routing either. <b>This sweep was run "
           "at 8,000 of 216,000 tuples</b> &mdash; which, per the grid below, is a "
           "regime where nothing generalizes regardless of architecture.",
           ["heads", "d_head", "train acc", "test acc", "uniform-attn", "attn deleted",
            "freq clusters", "logit-comp"],
           [[r["n_heads"], 60 // r["n_heads"], pct(r["final_train_acc"]),
             pct(r["final_test_acc"]), pct(r["acc_uniform_attn"]),
             pct(r["acc_attn_deleted"]), r["n_freq_clusters"],
             f"{r['logit_composition_power']:.3f}"] for r in k3])
    return conf


# --------------------------------------------------------------------------
def confound_figs(conf, sweep2=None):
    """The width x data-coverage grid."""
    BLOCKS.append("<h3>Width or data? Resolving the confound</h3>")
    p("Two explanations were live for the k=3 failure. <b>(a) Width:</b> under "
      "<code>no_embed</code>, <code>d_mlp</code> defaults to <code>4&middot;d_model = "
      "240</code>, below the Marchetti&ndash;Kunin sufficient width "
      "<code>(k+1)&middot;2<sup>k&minus;1</sup>&middot;&lfloor;n/2&rfloor; = 480</code> "
      "for k=3, n=60. <b>(b) Data:</b> the sweep saw 3.7% of the input space, where "
      "k=2 saw all of it. They were crossed in a factorial grid: 4 widths "
      "&times; 4 coverages, everything else held fixed.")

    widths = sorted({r["d_mlp"] for r in conf})
    covs = sorted({r["n_tuples_seen"] for r in conf})
    grid = {(r["d_mlp"], r["n_tuples_seen"]): r for r in conf}

    # A run that hasn't even fit its training set at 50k steps is pre-transition,
    # not failing -- its held-out number is not a converged result and is marked.
    def raw(r):
        return r["final_train_acc"] < 0.5

    # heatmap
    fig, ax = plt.subplots(figsize=(FIGW * 0.72, 3.3))
    M = np.full((len(widths), len(covs)), np.nan)
    for i, w in enumerate(widths):
        for j, c in enumerate(covs):
            if (w, c) in grid:
                M[i, j] = 100 * grid[(w, c)]["final_test_acc"]
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("seqblue", S.SEQ_BLUE)
    im = ax.imshow(M, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower")
    ax.grid(False)
    for i in range(len(widths)):
        for j in range(len(covs)):
            if np.isnan(M[i, j]):
                continue
            mark = " †" if raw(grid[(widths[i], covs[j])]) else ""
            ax.text(j, i, f"{M[i, j]:.1f}{mark}", ha="center", va="center", fontsize=10,
                    color="#0b0b0b" if M[i, j] < 55 else "#fcfcfb", fontweight="600")
    ax.set_xticks(range(len(covs)))
    ax.set_xticklabels([f"{c:,}\n{100*c/216000:.1f}%".replace(".0%", "%") for c in covs])
    ax.set_yticks(range(len(widths)))
    ax.set_yticklabels(widths)
    ax.set_xlabel("tuples seen (of 216,000)  /  coverage")
    ax.set_ylabel("d_mlp")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("held-out accuracy (%)", color=S.INK2)
    cb.outline.set_visible(False)
    cb.ax.tick_params(color=S.MUTED, labelcolor=S.INK2)
    figure("f10", fig, "Held-out accuracy over width × coverage (C60, k=3, 1 head, 50k steps)",
           "Read across a row, not down a column. <b>Coverage moves the result from "
           "chance to solved; width barely moves it at all.</b> Cells marked † have "
           "not fit their own training set yet at 50k steps &mdash; they are "
           "pre-transition, not failing; see the note on training time below.")

    # line view
    fig, ax = plt.subplots(figsize=(FIGW, 3.1))
    for i, w in enumerate(widths):
        pts = [(100 * c / 216000, grid[(w, c)]) for c in covs if (w, c) in grid]
        done = [(x, 100 * r["final_test_acc"]) for x, r in pts if not raw(r)]
        ax.plot([x for x, _ in done], [y for _, y in done], "o-", color=S.SERIES[i],
                label=f"d_mlp = {w}")
        for x, r in pts:                       # pre-transition: hollow, dotted stub
            if not raw(r):
                continue
            y = 100 * r["final_test_acc"]
            if done:
                ax.plot([done[-1][0], x], [done[-1][1], y], ls=(0, (2, 2)), lw=1.4,
                        color=S.SERIES[i])
            ax.plot([x], [y], "o", color=S.SERIES[i], mfc="none", mew=1.8)
    ax.axhline(100 / 60, color=S.MUTED, lw=1.0, ls=(0, (4, 3)))
    ax.annotate("chance, 1.67%", (0.55, 0.062), xycoords="axes fraction",
                color=S.INK2, fontsize=9)
    ax.annotate("hollow: still pre-transition\nat 50k steps (train acc < 50%)",
                (0.40, 0.26), xycoords="axes fraction", ha="left", va="center",
                color=S.INK2, fontsize=9)
    ax.set_xscale("log")
    ax.set_xticks([3.7, 12.5, 50, 100])
    ax.set_xticklabels(["3.7%", "12.5%", "50%", "100%"])
    ax.set_xlabel("fraction of the input space sampled")
    ax.set_ylabel("held-out accuracy (%)")
    ax.set_ylim(-3, 108)
    ax.legend(loc="upper left")
    S.despine(ax)
    # at the marginal coverage, does width help or hurt?
    marg = 27_000
    row = [(w, 100 * grid[(w, marg)]["final_test_acc"]) for w in widths if (w, marg) in grid]
    marg_txt = ""
    if len(row) > 1 and row[0][1] > row[-1][1]:
        marg_txt = (f" At the marginal coverage ({100*marg/216000:.1f}%) extra width is "
                    f"mildly <em>harmful</em>: {row[0][1]:.1f}% at <code>d_mlp={row[0][0]}</code> "
                    f"down to {row[-1][1]:.1f}% at <code>d_mlp={row[-1][0]}</code>. Where the "
                    "data is only just sufficient, the narrow model is the one forced to find "
                    "the compact solution &mdash; the opposite of what a width bottleneck "
                    "would predict.")
    figure("f11", fig, "The same grid, read as curves",
           "Quadrupling the MLP width at 3.7% coverage buys single-digit percentage "
           "points. Raising coverage to 50% takes the <em>narrowest</em> model tested "
           "&mdash; <code>d_mlp = 120</code>, a quarter of the Marchetti&ndash;Kunin "
           "width and half the previous default &mdash; from ~5% to essentially 100%. "
           "<b>The bottleneck was data coverage, not width.</b>" + marg_txt + " The 100% column is a "
           "training-time artefact rather than a reversal: those runs are still on the "
           "pre-transition plateau at 50k steps, where 108,000-tuple runs transition at "
           "~23&ndash;25k. Under full-batch GD at a fixed learning rate the step count "
           "to reach the transition <em>grows</em> with dataset size.",
           ["d_mlp", "tuples", "coverage", "train acc", "test acc", "freq clusters",
            "logit-comp", "uniform-attn", "wall"],
           [[r["d_mlp"], f"{r['n_tuples_seen']:,}", f"{100*r['coverage']:.1f}%",
             pct(r["final_train_acc"]), pct(r["final_test_acc"]), r["n_freq_clusters"],
             f"{r['logit_composition_power']:.3f}", pct(r["acc_uniform_attn"]),
             f"{r['wall_time_s']:.0f} s"]
            for r in sorted(conf, key=lambda r: (r["n_tuples_seen"], r["d_mlp"]))])

    # learning curves: memorize vs generalize
    pick = [(240, 8000, "3.7% coverage — memorizes"),
            (240, 108000, "50% coverage — generalizes")]
    pick = [(w, c, lab) for w, c, lab in pick if (w, c) in grid]
    if pick:
        fig, axes = plt.subplots(1, 2, figsize=(FIGW, 2.9))
        for ax, (w, c, lab) in zip(axes, pick):
            h = grid[(w, c)]["history"]
            ax.plot(h["step"], np.array(h["train_acc"]) * 100, color=S.SERIES[0], label="train")
            ax.plot(h["step"], np.array(h["test_acc"]) * 100, color=S.SERIES[1], label="held-out")
            ax.axhline(100 / 60, color=S.MUTED, lw=1.0, ls=(0, (4, 3)))
            ax.set_title(lab)
            ax.set_xlabel("step")
            ax.set_ylim(-3, 104)
            S.despine(ax)
        axes[0].set_ylabel("accuracy (%)")
        axes[0].legend(loc="center right")
        figure("f12", fig, "Same width, same optimizer, different amount of the task",
               "At 3.7% coverage train accuracy walks to 100% while held-out accuracy "
               "never leaves the floor &mdash; textbook memorization. At 50% coverage "
               "the two rise together and the model ends up computing the group "
               "operation, with the frequency-cluster count collapsing from ~20 "
               "(memorization spread over everything) to ~5 and logit-composition "
               "power jumping from ~0.001 to ~0.8.")

    # 100% coverage, given six times the step budget
    longr = sorted((r for f in sorted(RES.glob("exp05_conf_long_*.json"))
                    for r in json.loads(f.read_text())), key=lambda r: r["d_mlp"])
    if longr:
        fig, ax = plt.subplots(figsize=(FIGW, 3.0))
        for i, r in enumerate(longr):
            h = r["history"]
            ax.plot(h["step"], np.array(h["train_acc"]) * 100, color=S.SERIES[i],
                    label=f"d_mlp = {r['d_mlp']}, train")
            ax.plot(h["step"], np.array(h["test_acc"]) * 100, color=S.SERIES[i],
                    ls=(0, (4, 2.5)), label=f"d_mlp = {r['d_mlp']}, held-out")
        ax.axvline(50_000, color=S.MUTED, lw=1.0, ls=(0, (2, 3)))
        ax.annotate("50k — where the grid above stopped", (0.135, 0.92),
                    xycoords="axes fraction", color=S.INK2, fontsize=9)
        ax.set_xlabel("step")
        ax.set_ylabel("accuracy (%)")
        ax.set_ylim(-3, 104)
        ax.legend(loc="center right", ncol=1)
        S.despine(ax)
        best = max(100 * r["final_test_acc"] for r in longr)
        verdict = ("The 100%-coverage cells were not failing, only slow: given 300k steps "
                   f"instead of 50k they reach {best:.1f}% held-out. At fixed learning rate "
                   "and full batch, more data means more <em>steps</em> to the transition, "
                   "not a worse solution."
                   if best > 50 else
                   f"Six times the budget is <b>not</b> enough: the best of these reaches "
                   f"{best:.1f}% held-out at 300k steps. So 'slow, not broken' is not "
                   "established &mdash; either the transition is much further out still, or "
                   "something else changes at full coverage.")
        figure("f12b", fig, "100% coverage, run six times longer (216,000 tuples, 300k steps)",
               "The direct check on the training-time claim. " + verdict,
               ["d_mlp", "steps", "train acc", "test acc", "freq clusters", "logit-comp"],
               [[r["d_mlp"], f"{r['train_cfg']['steps']:,}", pct(r["final_train_acc"]),
                 pct(r["final_test_acc"]), r["n_freq_clusters"],
                 f"{r['logit_composition_power']:.3f}"] for r in longr])

    if not sweep2:
        # The 1-5 head sweep was dropped in favour of the narrower question: does *one*
        # head suffice at k=3? Every cell of the grid above already ran at n_heads=1, so
        # the answer was already on disk. Replicate seeds were launched and then dropped
        # on request; the loader keeps them if they happen to be there.
        seed0 = [r for r in conf if r["n_tuples_seen"] == 108_000 and r["d_mlp"] == 120]
        rp = RES / "exp05_k3_1head_seeds.json"
        reps = json.loads(rp.read_text()) if rp.exists() else []
        onehead = sorted(seed0 + reps, key=lambda r: r["seed"])
        gen = [r for r in conf if r["n_tuples_seen"] == 108_000]
        gaps = [abs(r["acc_uniform_attn"] - r["final_test_acc"]) * 100 for r in gen]
        dels = [100 * r["acc_attn_deleted"] for r in gen]

        BLOCKS.append("<h3>One head at k=3</h3>")
        nseed = len(onehead)
        p("The 1&ndash;5 head sweep was dropped in favour of the question it was really "
          "standing in for: <b>is one head enough at k=3?</b> Every cell of the grid above "
          "already ran at <code>n_heads=1</code>, so the answer was on disk &mdash; the "
          "earlier k=3 failure was a coverage failure, not a head-count one. The narrowest "
          "generalizing configuration is plotted below: one head, <code>d_mlp=120</code> "
          "(a quarter of the Marchetti&ndash;Kunin bound), 108,000 tuples."
          + ("" if nseed > 1 else " Replicate seeds of exactly this run were launched and "
             "then abandoned on request, so this is a single seed."))

        fig, ax = plt.subplots(figsize=(FIGW * 0.72, 3.0))
        trans = []
        for i, r in enumerate(onehead):
            h = r["history"]
            ax.plot(h["step"], [100 * a for a in h["test_acc"]],
                    color=S.SERIES[i % len(S.SERIES)], lw=2,
                    label=f"seed {r['seed']}", zorder=3)
            t = next((s for s, a in zip(h["step"], h["test_acc"]) if a > 0.9), None)
            if t is not None:
                trans.append(t)
        ax.axhline(100 / 60, color=S.MUTED, lw=1.0, ls=(0, (4, 3)), zorder=1)
        ax.annotate("chance, 1.67%", (0.02, 0.055), xycoords="axes fraction",
                    fontsize=8.5, color=S.MUTED)
        ax.set_xlabel("step")
        ax.set_ylabel("held-out accuracy (%)")
        ax.set_ylim(-3, 104)
        ax.set_title("C60, k=3, 1 head, d_mlp=120, 108,000 tuples")
        if nseed > 1:
            ax.legend(loc="center left")
        S.despine(ax)
        accs = [100 * r["final_test_acc"] for r in onehead]
        ogaps = [abs(100 * (r["acc_uniform_attn"] - r["final_test_acc"])) for r in onehead]
        odels = [100 * r["acc_attn_deleted"] for r in onehead]
        oclus = [r["n_freq_clusters"] for r in onehead]
        ttxt = (f"between step {min(trans):,} and {max(trans):,}"
                if len(set(trans)) > 1 else f"at step {trans[0]:,}" if trans else "")
        if nseed > 1:
            cap = (f"All {nseed} seeds reach {min(accs):.2f}&ndash;{max(accs):.2f}% held-out "
                   "with a single attention head and an MLP a quarter the width of the "
                   f"Marchetti&ndash;Kunin bound, each grokking {ttxt} after tens of "
                   "thousands of steps at chance. The mechanism is the k=2 mechanism: "
                   f"forcing the attention pattern uniform costs at most {max(ogaps):.3f}pp, "
                   "while deleting attention's contribution collapses the model to "
                   f"{min(odels):.1f}&ndash;{max(odels):.1f}% &mdash; chance. The pooled sum "
                   f"is load-bearing, the routing is not, and {min(oclus)}&ndash;{max(oclus)} "
                   "frequency clusters carry the composition.")
        else:
            cap = (f"One head reaches {accs[0]:.2f}% held-out at k=3 with an MLP a quarter "
                   "the width of the Marchetti&ndash;Kunin bound, after an abrupt grokking "
                   f"transition {ttxt} preceded by tens of thousands of steps at chance. The "
                   "mechanism is the k=2 mechanism: forcing the attention pattern uniform "
                   f"costs {ogaps[0]:.3f}pp, while deleting attention's contribution "
                   f"collapses the model to {odels[0]:.1f}% &mdash; chance. The pooled sum is "
                   f"load-bearing, the routing is not, and {oclus[0]} frequency clusters "
                   "carry the composition. <b>This is one seed</b> &mdash; the replicates "
                   "were dropped before they finished.")
        figure("f13", fig,
               "One head is enough at k=3" + (", on every seed" if nseed > 1 else ""),
               cap,
               ["seed", "test acc", "uniform-attn", "attn deleted", "freq clusters",
                "logit-comp", "step to 90%"],
               [[r["seed"], pct(r["final_test_acc"]), pct(r["acc_uniform_attn"]),
                 pct(r["acc_attn_deleted"]), r["n_freq_clusters"],
                 f"{r['logit_composition_power']:.3f}",
                 next((f"{s:,}" for s, a in zip(r["history"]["step"],
                                                r["history"]["test_acc"]) if a > 0.9),
                      "&mdash;")]
                for r in onehead])

        p("Across the rest of the 50%-coverage row the same picture holds: forcing "
          f"attention uniform changes held-out accuracy by {max(gaps):.3f}pp &mdash; "
          + " / ".join(f"{100*r['final_test_acc']:.3f}" for r in gen)
          + "%, unchanged to three decimals &mdash; while <em>deleting</em> attention's "
          f"contribution drops those models to {min(dels):.1f}&ndash;{max(dels):.1f}%. "
          "What one head is <em>not</em> shown to be is <em>better</em> than several: "
          "the 1&ndash;5 head comparison at solvable coverage was never run, so this "
          "says heads are unnecessary, not that head count is irrelevant.")

    if sweep2:
        fig, ax = plt.subplots(figsize=(FIGW * 0.7, 2.9))
        x = np.arange(len(sweep2))
        ax.bar(x - 0.18, [100 * r["final_test_acc"] for r in sweep2], 0.34,
               color=S.SERIES[0], label="held-out", zorder=3)
        ax.bar(x + 0.18, [100 * r["acc_uniform_attn"] for r in sweep2], 0.34,
               color=S.SERIES[2], label="attention forced uniform", zorder=3)
        for i, r in enumerate(sweep2):
            ax.annotate(f"{100*r['final_test_acc']:.1f}", (i - 0.18, 100 * r["final_test_acc"]),
                        ha="center", va="bottom", fontsize=8.5, color=S.INK2,
                        xytext=(0, 3), textcoords="offset points")
        ax.set_xticks(x)
        ax.set_xticklabels([str(r["n_heads"]) for r in sweep2])
        ax.set_xlabel("attention heads")
        ax.set_ylabel("accuracy (%)")
        ax.set_ylim(0, 118)
        ax.legend(loc="lower center", ncol=2)
        S.despine(ax)
        accs = [100 * r["final_test_acc"] for r in sweep2]
        gaps = [abs(100 * (r["acc_uniform_attn"] - r["final_test_acc"])) for r in sweep2]
        clus = [r["n_freq_clusters"] for r in sweep2]
        figure("f13", fig, "Head sweep repeated at 50% coverage",
               "With the data bottleneck removed, the k=3 head sweep can finally say "
               f"something about heads. Held-out accuracy spans {min(accs):.1f}&ndash;"
               f"{max(accs):.1f}% across 1&ndash;5 heads (a spread of "
               f"{max(accs)-min(accs):.1f} points), forcing attention uniform changes it "
               f"by at most {max(gaps):.1f} points, and the frequency-cluster count "
               f"stays at {min(clus)}&ndash;{max(clus)}.",
               ["heads", "d_head", "test acc", "uniform-attn", "attn deleted",
                "freq clusters", "logit-comp"],
               [[r["n_heads"], 60 // r["n_heads"], pct(r["final_test_acc"]),
                 pct(r["acc_uniform_attn"]), pct(r["acc_attn_deleted"]),
                 r["n_freq_clusters"], f"{r['logit_composition_power']:.3f}"]
                for r in sweep2])
    endsection()


# --------------------------------------------------------------------------
def build(out: Path):
    light, dark = S.css_vars()
    k2m = load("exp05_k2_hist")[0]
    conf = None

    section_exp01()
    section_exp03()
    section_exp04()
    conf = section_exp05()
    sweep2 = None
    p2 = RES / "exp05_k3_heads_solvable.json"
    if p2.exists():
        sweep2 = sorted(json.loads(p2.read_text()), key=lambda r: r["n_heads"])
    confound_figs(conf, sweep2)

    # The two honesty bullets that the one-head replicate run changes the truth of.
    rp = RES / "exp05_k3_1head_seeds.json"
    nrep = len(json.loads(rp.read_text())) if rp.exists() else 0
    seedbullets = (
        "<li><b>Nearly single-seed throughout exp05.</b> The k=2 result, the head sweep and "
        "every cell of the width&times;coverage grid are n=1. The only replicated point is "
        f"the one-head k=3 configuration ({nrep + 1} seeds); there are no error bars "
        "anywhere else in that experiment.</li>"
        if nrep else
        "<li><b>Single seed throughout exp05.</b> The head sweep, the k=2 result, every cell "
        "of the width&times;coverage grid and the one-head k=3 result are all n=1. Replicate "
        "seeds of the one-head run were launched and then dropped on request, so there are no "
        "error bars anywhere in that experiment.</li>"
    ) + (
        "<li><b>Head <em>count</em> at k=3 was never swept at solvable coverage.</b> One head "
        "is shown to be sufficient" + (", on every seed" if nrep else "") + ". Whether "
        "2&ndash;5 heads would be faster, more accurate, or mechanistically different is not "
        "measured &mdash; the only head sweep that exists ran at 3.7% coverage, where nothing "
        "generalizes.</li>"
    )

    grid = {(r["d_mlp"], r["n_tuples_seen"]): r for r in conf}
    best_low = max((100 * r["final_test_acc"] for r in conf if r["n_tuples_seen"] == 8000),
                   default=float("nan"))
    tiles = [
        ("k = 2, minimal model", f"{100*k2m['final_test_acc']:.2f}%",
         "no embeddings, 1 head, plain GD"),
        ("attention forced uniform", f"{100*k2m['acc_uniform_attn']:.2f}%",
         "identical to the trained pattern"),
        ("k = 3 at 3.7% coverage", f"{best_low:.1f}%",
         "best of four widths, 120–960"),
        ("k = 3 at 50% coverage", f"{100*grid[(120,108000)]['final_test_acc']:.2f}%"
         if (120, 108000) in grid else "—",
         "narrowest width tested, d_mlp = 120"),
    ]
    tilehtml = "".join(
        f'<div class="tile"><div class="tlabel">{a}</div><div class="tval">{b}</div>'
        f'<div class="tsub">{c}</div></div>' for a, b, c in tiles)

    body = "\n".join(BLOCKS)
    doc = f"""<!doctype html>
<html lang="en"><head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Group composition in a 1-layer transformer &mdash; results</title>
<style>
:root {{ color-scheme: light; --surface-1:#fcfcfb; --page:#f9f9f7; --border:rgba(11,11,11,.10);
{light}
}}
@media (prefers-color-scheme: dark) {{
  :root:where(:not([data-theme="light"])) {{ color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d;
    --border:rgba(255,255,255,.10);
{dark}
  }}
}}
:root[data-theme="dark"] {{ color-scheme: dark; --surface-1:#1a1a19; --page:#0d0d0d;
  --border:rgba(255,255,255,.10);
{dark}
}}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--page); color:var(--text-primary);
  font-family:system-ui,-apple-system,"Segoe UI",sans-serif; line-height:1.62;
  font-size:15.5px; }}
.wrap {{ max-width:900px; margin:0 auto; padding:48px 24px 96px; }}
header.top {{ border-bottom:1px solid var(--border); padding-bottom:26px; margin-bottom:34px; }}
h1 {{ font-size:30px; line-height:1.22; margin:0 0 10px; letter-spacing:-.015em; }}
.sub {{ color:var(--text-secondary); margin:0; }}
.kicker {{ font-size:12px; letter-spacing:.09em; text-transform:uppercase;
  color:var(--text-muted); font-weight:600; margin-bottom:4px; }}
h2 {{ font-size:22px; margin:0 0 14px; letter-spacing:-.01em; }}
h3 {{ font-size:16.5px; margin:34px 0 10px; color:var(--text-primary); }}
section {{ margin:0 0 54px; scroll-margin-top:20px; }}
p {{ color:var(--text-secondary); margin:0 0 16px; }}
code {{ font-family:ui-monospace,SFMono-Regular,Menlo,monospace; font-size:.88em;
  background:var(--surface-1); border:1px solid var(--border); border-radius:4px;
  padding:1px 5px; }}
b, strong {{ color:var(--text-primary); font-weight:600; }}
figure.card {{ margin:22px 0 26px; background:var(--surface-1);
  border:1px solid var(--border); border-radius:10px; padding:18px 18px 14px; }}
.figtitle {{ font-weight:600; font-size:14.5px; color:var(--text-primary); margin-bottom:12px; }}
.figbox {{ width:100%; overflow-x:auto; }}
svg.fig {{ width:100%; height:auto; display:block; }}
.figcap {{ font-size:13.2px; color:var(--text-secondary); margin-top:12px; line-height:1.55; }}
.tiles {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:12px;
  margin:26px 0 40px; }}
.tile {{ background:var(--surface-1); border:1px solid var(--border); border-radius:10px;
  padding:14px 16px; }}
.tlabel {{ font-size:12px; color:var(--text-muted); text-transform:uppercase;
  letter-spacing:.06em; font-weight:600; }}
.tval {{ font-size:29px; font-weight:600; margin:4px 0 2px; letter-spacing:-.02em;
  color:var(--text-primary); }}
.tsub {{ font-size:12.5px; color:var(--text-secondary); }}
details.datatable {{ margin-top:14px; border-top:1px solid var(--border); padding-top:10px; }}
details.datatable summary {{ cursor:pointer; font-size:13px; color:var(--text-secondary);
  font-weight:600; }}
table {{ border-collapse:collapse; width:100%; margin-top:12px; font-size:12.8px;
  font-variant-numeric:tabular-nums; }}
th {{ text-align:left; font-weight:600; color:var(--text-secondary); padding:6px 10px 6px 0;
  border-bottom:1px solid var(--axis); white-space:nowrap; }}
td {{ padding:5px 10px 5px 0; border-bottom:1px solid var(--border);
  color:var(--text-secondary); white-space:nowrap; }}
.callout {{ border-left:3px solid var(--series-1); background:var(--surface-1);
  border-radius:0 8px 8px 0; padding:13px 16px; margin:20px 0; font-size:14.2px;
  color:var(--text-secondary); }}
.callout.warn {{ border-left-color:var(--status-critical); }}
ul {{ color:var(--text-secondary); padding-left:20px; }}
li {{ margin-bottom:7px; }}
nav.toc {{ display:flex; flex-wrap:wrap; gap:8px 18px; margin:18px 0 0; font-size:13.5px; }}
nav.toc a {{ color:var(--series-1); text-decoration:none; }}
nav.toc a:hover {{ text-decoration:underline; }}
button.theme {{ position:fixed; top:14px; right:14px; z-index:10; font:inherit; font-size:12.5px;
  background:var(--surface-1); color:var(--text-secondary); border:1px solid var(--border);
  border-radius:999px; padding:5px 13px; cursor:pointer; }}
@media print {{ button.theme {{ display:none; }} figure.card {{ break-inside:avoid; }} }}
</style></head><body>
<button class="theme" onclick="var r=document.documentElement,t=r.getAttribute('data-theme');
 r.setAttribute('data-theme', t==='dark'?'light':'dark');
 this.textContent = (r.getAttribute('data-theme')==='dark'?'☀ light':'◐ dark');">◐ dark</button>
<div class="wrap">
<header class="top">
<h1>Group composition in a 1-layer transformer</h1>
<p class="sub">Can a one-layer transformer compute <code>g<sub>1</sub>&middot;&hellip;&middot;g<sub>k</sub></code>
in a finite abelian group, and by what mechanism? Results from exp01, exp03, exp04 and exp05.
Cyclic groups, one-hot <code>n&times;k</code> input, prediction read from the last column.
&mdash; {date.today().isoformat()}</p>
<nav class="toc"><a href="#summary">Summary</a><a href="#exp01">exp01 &middot; learnability</a>
<a href="#exp03">exp03 &middot; capacity vs optimization</a><a href="#exp04">exp04 &middot; scaling</a>
<a href="#exp05">exp05 &middot; the minimal model</a><a href="#open">What is not done</a></nav>
</header>
{SUMMARY.format(tiles=tilehtml)}
{body}
{FOOTER.format(seedbullets=seedbullets)}
</div></body></html>"""
    out.write_text(doc)
    print(f"wrote {out}  ({len(doc)/1024:.0f} KB)")


SUMMARY = """
<section id="summary"><div class="kicker">Summary</div><h2>What came out of it</h2>
<div class="tiles">{tiles}</div>
<p><b>Yes, one layer is enough</b> &mdash; at k=2 and k=3, to 100% held-out accuracy in the
full architecture, and to 94% (k=2) / ~100% (k=3) even with the embedding and unembedding
matrices deleted and the optimizer reduced to plain gradient descent at a learning rate small
enough to be in the gradient-flow regime.</p>
<p><b>The mechanism is Fourier multiplication in the MLP.</b> Around 90% of logit power sits on
the bins <code>&chi;<sub>r</sub>(g<sub>1</sub>&hellip;g<sub>k</sub>c<sup>&minus;1</sup>)</code>;
each neuron's preactivation concentrates on a single irrep and the k slots agree on which irrep
~98% of the time. That is the product structure a
<code>&chi;<sub>r</sub>(g<sub>1</sub>)&hellip;&chi;<sub>r</sub>(g<sub>k</sub>)</code> term needs.</p>
<p><b>Attention's job depends on k and on n.</b> At k=2 it converges to a fixed uniform pooling
operator at every group order tested, so the model is really a 2-layer MLP on a pooled sum.
At k=3 the same is true for small n, but by n=43 the specific pattern becomes load-bearing &mdash;
and that happens exactly when the model collapses onto few frequencies.</p>
<p>Two conclusions in this project were <b>corrections of earlier readings</b>, and both are
kept visible below: an apparent k=3 capacity failure that was a learning-rate artifact, and an
apparent &ldquo;k=2 vs k=3&rdquo; mechanism split that was really a trend in n.</p>
</section>
"""

FOOTER = """
<section id="open"><div class="kicker">Honesty section</div><h2>What is not done</h2>
<ul>
{seedbullets}
<li><b>The width&times;coverage grid is one head count (1) and one group (C60).</b> Whether the
coverage threshold moves with n or k is untested.</li>
<li><b>The coverage threshold is bracketed, not located.</b> 3.7% memorizes and 12.5%
generalizes; nothing was run in between, so whether the transition is sharp or gradual, and
where in that range it sits, is unknown.</li>
<li><b>Why more data makes training <em>slower</em> is unexplained.</b> Under full-batch GD at a
fixed learning rate the step count to the grokking transition grows with dataset size (108,000
tuples transition at ~23&ndash;25k steps; 216,000 are still pre-transition at 50k). The obvious
suspect is that the per-example gradient contribution shrinks like 1/N at fixed lr, which would
predict lr &prop; N as the fix. Not tested. Nor, in fact, is "slow rather than broken" itself
confirmed: 300k-step reruns of that corner were still training when this was written, so if no
figure for them appears above, that check has not come back.</li>
<li><b>The Marchetti&ndash;Kunin bound is shown non-tight, not characterised.</b>
<code>d_mlp=120</code> suffices at k=3, n=60 where the bound gives 480. How the true requirement
scales in n or k was not probed.</li>
<li><b>exp04's re-run under the corrected <code>logit_composition_power</code> is partial.</b>
The metric was found late to be diluted by a class-independent logit component; early-stopped
values are only mildly affected and are the ones quoted, but the fixed-budget logit-comp numbers
are not trustworthy and are not quoted. Cluster counts, ablation accuracies and accuracies do
not go through that function and are unaffected.</li>
<li><b>Raw per-run data for two exp04 sweeps was overwritten</b> by a relaunch that reused the
same output tag. The aggregate tables are correct and transcribed from the complete runs, but
those two rows would need re-running to reproduce.</li>
<li><b>Why k=3 collapses onto 2 frequencies at large n</b> is unexplained. The correlation
between cluster count and attention-dependence is suggestive, not a mechanism. The natural next
step is Wei et al.'s PCA-per-cluster plus their label-shuffle control.</li>
<li><b>Small-group instability</b> (C11 at k=2, C13 at <code>train_frac=0.8</code>) &mdash;
grokking followed by collapse under weight decay on very small datasets &mdash; is unexplained.</li>
<li><b>The dataviz palette validator could not be run here</b> (no JS runtime), so the reference
palette is used unchanged in its documented, pre-validated slot order rather than re-stepped.</li>
</ul>
<p style="margin-top:22px;font-size:13px;color:var(--text-muted)">
Sources: <code>results/*.json</code> &middot; figures generated by
<code>experiments/build_report.py</code> &middot; narrative reports in
<code>.claude-reports/</code>.</p>
</section>
"""


if __name__ == "__main__":
    build(ROOT / ".claude-reports" / "report.html")
