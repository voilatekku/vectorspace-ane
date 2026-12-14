#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate every data figure of the paper from the evidence ledger.

Inputs (read only):
    data/claims.json        the claims, their status, values and evidence ids
    data/tidy/*.csv         one row per recorded value (unit, device, config)
    PROVENANCE.md           dated milestones of the private repositories (timeline)
    paper/references.bib    bibliography (the timeline's public dates cite it)

Outputs (written next to this script):
    context.pdf, crossover.pdf, palettization.pdf, shapes.pdf, limits.pdf,
    timeline.pdf, FIGURE_SOURCES.md

Rules enforced by this script (it aborts if one is broken):
  * every plotted value is looked up by (claim id, evidence id);
  * the claim exists and its status is not "do-not-quote";
  * the evidence id is one of the claim's values and the tidy CSV row
    carries the same value as claims.json;
  * x-positions (context size, sequence length, bit width, ...) are parsed
    from the tidy row's `config` column, not typed in;
  * axis units come from the tidy rows; if any plotted row has
    unit_certainty "inferred", the axis label says "inferred";
  * every author-lane date of the timeline is found, together with its
    scrubbed commit hash, on one line of PROVENANCE.md; every public-lane
    date cites a key present in references.bib.

No number in this file is a measurement. The only literals are axis limits,
layout constants and the timeline's public dates (each with its source).

Usage:  python make_figures.py            (from any directory)
"""

from __future__ import annotations

import csv
import datetime as dt
import json
import logging
import re
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
logging.getLogger("fontTools").setLevel(logging.ERROR)
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import (  # noqa: E402
    FixedLocator,
    FuncFormatter,
    NullLocator,
)

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
DATA = REPO / "data"
TIDY = DATA / "tidy"

# --------------------------------------------------------------------------
# Style: print journal, serif (Computer Modern), 8 pt, colour-blind-safe
# --------------------------------------------------------------------------
SINGLE_W = 3.4  # in, single-column width
DOUBLE_W = 6.5  # in, full text width of a 1-inch-margin preprint

# Okabe-Ito subset; validated for CVD separation; every series also differs
# in marker and line style, so the figures survive greyscale printing.
BLUE = "#0072B2"  # Neural Engine / primary series
VERM = "#D55E00"  # CPU / second series
GREEN = "#009E73"
PURPLE = "#CC79A7"
GREY = "#555555"
LIGHT = "#BBBBBB"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["cmr10", "Computer Modern Roman", "STIXGeneral", "DejaVu Serif"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "axes.unicode_minus": False,
        "font.size": 8,
        "axes.labelsize": 8,
        "axes.titlesize": 8,
        "legend.fontsize": 7,
        "xtick.labelsize": 7,
        "ytick.labelsize": 7,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.4,
        "ytick.minor.width": 0.4,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "xtick.minor.size": 1.5,
        "ytick.minor.size": 1.5,
        "lines.linewidth": 1.1,
        "lines.markersize": 4.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#E0E0E0",
        "grid.linewidth": 0.4,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "pdf.fonttype": 42,
        "figure.constrained_layout.use": True,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    }
)

# --------------------------------------------------------------------------
# Ledger access with provenance recording
# --------------------------------------------------------------------------
CLAIMS = {c["id"]: c for c in json.loads((DATA / "claims.json").read_text())["claims"]}

ROWS: dict[str, dict] = {}
for _f in sorted(TIDY.glob("*.csv")):
    with _f.open(newline="") as fh:
        for _r in csv.DictReader(fh):
            if "value" not in _r:  # perplexity_swift_run_log.csv has its own columns
                continue
            if _r["id"] in ROWS:
                sys.exit(f"duplicate evidence id {_r['id']} in {_f.name}")
            _r["_file"] = f"data/tidy/{_f.name}"
            ROWS[_r["id"]] = _r

# figure -> panel -> claim -> list of (evidence id, tidy file)
SOURCES: "OrderedDict[str, OrderedDict[str, OrderedDict[str, list]]]" = OrderedDict()


def _record(fig: str, panel: str, claim_id: str, ev: str) -> None:
    p = SOURCES.setdefault(fig, OrderedDict()).setdefault(panel, OrderedDict())
    lst = p.setdefault(claim_id, [])
    item = (ev, ROWS[ev]["_file"])
    if item not in lst:
        lst.append(item)


def row(fig: str, panel: str, claim_id: str, ev: str) -> dict:
    """Return the tidy row `ev`, after checking it belongs to quotable `claim_id`."""
    claim = CLAIMS.get(claim_id)
    if claim is None:
        sys.exit(f"[{fig}] unknown claim {claim_id}")
    if claim["status"] == "do-not-quote":
        sys.exit(f"[{fig}] claim {claim_id} is do-not-quote; it must not be plotted")
    vals = {v["evidence_id"]: v for v in claim["values"]}
    if ev not in vals:
        sys.exit(f"[{fig}] evidence {ev} is not a value of claim {claim_id}")
    if ev not in ROWS:
        sys.exit(f"[{fig}] evidence {ev} not found in data/tidy/*.csv")
    r = ROWS[ev]
    if vals[ev]["value"] != r["value"]:
        sys.exit(f"[{fig}] {ev}: claims.json value {vals[ev]['value']!r} != tidy {r['value']!r}")
    _record(fig, panel, claim_id, ev)
    return r


def value(fig: str, panel: str, claim_id: str, ev: str) -> float:
    r = row(fig, panel, claim_id, ev)
    if r["value"] == "":
        sys.exit(f"[{fig}] {ev} has no numeric value")
    return float(r["value"])


def config(r: dict) -> dict:
    """Parse 'k=v; k=v' into a dict (values kept as strings)."""
    out = {}
    for part in r["config"].split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def cfg_int(r: dict, key: str) -> int:
    m = re.match(r"\d+", config(r)[key])
    if not m:
        sys.exit(f"{r['id']}: cannot read integer {key} from config {r['config']!r}")
    return int(m.group(0))


def unit_label(rows: list[dict], quantity: str, unit_override: str | None = None) -> str:
    """'quantity (unit)' or 'quantity (unit, inferred)' from the rows' unit columns."""
    units = {r["unit"] for r in rows}
    if len(units) != 1:
        sys.exit(f"mixed units {units} on one axis: {[r['id'] for r in rows]}")
    unit = unit_override or units.pop()
    certs = {r["unit_certainty"] for r in rows}
    if "inferred" in certs or "unknown" in certs:
        return f"{quantity} ({unit}, inferred)"
    return f"{quantity} ({unit})"


def panel_label(ax, letter: str, x: float = -0.02, y: float = 1.04) -> None:
    ax.text(x, y, rf"$\mathbf{{({letter})}}$", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8)


def note(ax, text: str, x: float = 0.03, y: float = 0.97, ha: str = "left", va: str = "top") -> None:
    ax.text(x, y, text, transform=ax.transAxes, ha=ha, va=va, fontsize=6.5,
            color=GREY, style="italic")


def save(fig, name: str) -> None:
    out = HERE / name
    fig.savefig(out, metadata={"CreationDate": None, "Creator": "make_figures.py"})
    plt.close(fig)
    print(f"wrote {out.relative_to(REPO)}")


def plain_int(x, _pos=None) -> str:
    return f"{int(round(x))}" if x >= 1 else f"{x:g}"


# --------------------------------------------------------------------------
# fig:context
# --------------------------------------------------------------------------
def fig_context() -> None:
    F = "fig:context (context.pdf)"
    C_E2E = "context-length-table"
    C_LAYER = "context-single-layer-mac"
    e2e_ids = ["ST-258", "ST-259", "ST-260", "ST-261"]
    layer_ids = ["ST-263", "ST-264", "ST-265", "ST-266", "ST-267"]

    tps_rows = [row(F, "(a) upper: tokens/s", C_E2E, f"{i}-tps") for i in e2e_ids]
    ttft_rows = [row(F, "(a) lower: time to first token", C_E2E, f"{i}-ttft") for i in e2e_ids]
    lay_rows = [row(F, "(b) single layer", C_LAYER, i) for i in layer_ids]

    x_e2e = [cfg_int(r, "context_size") for r in tps_rows]
    assert x_e2e == [cfg_int(r, "context_size") for r in ttft_rows]
    tps = [float(r["value"]) for r in tps_rows]
    ttft = [float(r["value"]) for r in ttft_rows]
    x_l = [cfg_int(r, "context_size") for r in lay_rows]
    lat = [float(r["value"]) for r in lay_rows]

    fig = plt.figure(figsize=(DOUBLE_W, 2.55))
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1], height_ratios=[1, 1],
                          hspace=0.12, wspace=0.32)
    ax_t = fig.add_subplot(gs[0, 0])
    ax_f = fig.add_subplot(gs[1, 0], sharex=ax_t)
    ax_l = fig.add_subplot(gs[:, 1])

    xt = sorted(set(x_e2e) | set(x_l))
    for ax in (ax_t, ax_f, ax_l):
        ax.set_xscale("log", base=2)
        ax.xaxis.set_major_locator(FixedLocator(xt))
        ax.xaxis.set_major_formatter(FuncFormatter(plain_int))
        ax.xaxis.set_minor_locator(NullLocator())

    ax_t.plot(x_e2e, tps, color=BLUE, marker="o", ls="-")
    ax_t.set_ylabel(unit_label(tps_rows, "Rate", "tokens/s"), fontsize=7)
    ax_t.set_ylim(0, 150)
    ax_t.yaxis.set_major_locator(FixedLocator([0, 40, 80, 120]))
    ax_t.tick_params(labelbottom=False)
    for x, y in zip(x_e2e, tps):
        ax_t.annotate(f"{y:g}", (x, y), textcoords="offset points", xytext=(4, 3),
                      fontsize=6.5, color="black")
    panel_label(ax_t, "a")


    ax_f.plot(x_e2e, ttft, color=VERM, marker="s", ls="--")
    ax_f.set_yscale("log")
    ax_f.set_ylim(0.05, 60)
    ax_f.yaxis.set_major_locator(FixedLocator([0.1, 1, 10]))
    ax_f.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax_f.set_ylabel(unit_label(ttft_rows, "TTFT"), fontsize=7)
    ax_f.set_xlabel("Context window (tokens)")
    for x, y in zip(x_e2e, ttft):
        first = x == x_e2e[0]
        ax_f.annotate(f"{y:g}", (x, y), textcoords="offset points",
                      xytext=(5, -1) if first else (-4, 4), ha="left" if first else "right",
                      va="center" if first else "baseline", fontsize=6.5)
    note(ax_f, "one fixed window per build;\ndevice not stated (Mac inferred)",
         x=0.98, y=0.06, ha="right", va="bottom")

    ax_l.plot(x_l, lat, color=BLUE, marker="o", ls="-")
    ax_l.set_yscale("log")
    ax_l.set_ylim(0.3, 5)
    ax_l.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 4]))
    ax_l.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
    ax_l.yaxis.set_minor_locator(NullLocator())
    ax_l.set_ylabel(unit_label(lay_rows, "Latency per prediction"))
    ax_l.set_xlabel("Context window (tokens)")
    for x, y in zip(x_l, lat):
        first = x == x_l[0]
        ax_l.annotate(f"{y:g}", (x, y), textcoords="offset points",
                      xytext=(6, -2) if first else (-5, 4), ha="left" if first else "right",
                      va="top" if first else "baseline", fontsize=6.5)
    panel_label(ax_l, "b")
    note(ax_l, "one decoder layer, no head; Mac (as written)")
    save(fig, "context.pdf")


# --------------------------------------------------------------------------
# fig:crossover
# --------------------------------------------------------------------------
def _cpu_ane(F, panel, claim, ids):
    rows = [row(F, panel, claim, i) for i in ids]
    series = {"CPU": [], "ANE": []}
    for r in rows:
        cu = config(r)["compute_unit"]
        series[cu].append((cfg_int(r, "seq_len"), float(r["value"])))
    for k in series:
        series[k].sort()
    return rows, series


def _seq_label(x, _pos=None) -> str:
    # 15000 sits too close to 10000 on a log axis for both labels to fit on one line
    if x >= 10000:
        return f"{x/1000:g}k" if x < 15000 else f"\n{x/1000:g}k"
    return plain_int(x)


def fig_crossover() -> None:
    F = "fig:crossover (crossover.pdf)"
    conv_ids = [f"ST-{n:03d}" for n in range(3, 13)]
    mlp_ids = [f"ST-{n:03d}" for n in range(173, 185)]
    conv_rows, conv = _cpu_ane(F, "(a) Conv2d", "ops-conv2d-crossover-iphone14", conv_ids)
    mlp_rows, mlp = _cpu_ane(F, "(b) MLP block", "ops-mlp-crossover", mlp_ids)

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.3))
    specs = [
        (axes[0], conv, conv_rows, "a", "one Conv2d(2048$\\to$2048); iPhone 14 (as written)"),
        (axes[1], mlp, mlp_rows, "b", "MLP block, Qwen3-0.6B sizes, full precision;\ndevice not stated (iPhone 14 probable)"),
    ]
    for ax, ser, rows, letter, txt in specs:
        for cu, color, mk, ls in (("CPU", VERM, "s", "--"), ("ANE", BLUE, "o", "-")):
            xs, ys = zip(*ser[cu])
            ax.plot(xs, ys, color=color, marker=mk, ls=ls, label="CPU" if cu == "CPU" else "Neural Engine")
        ax.set_xscale("log")
        ax.set_yscale("log")
        xs_all = sorted({x for x, _ in ser["CPU"]})
        ax.xaxis.set_major_locator(FixedLocator(xs_all))
        ax.xaxis.set_major_formatter(FuncFormatter(_seq_label))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}"))
        ax.set_xlabel("Sequence length (tokens)")
        ax.set_ylabel(unit_label(rows, "Latency per prediction"))
        ax.set_ylim(0.05, 200)
        panel_label(ax, letter)
        note(ax, txt)
        ax.legend(loc="lower right")
    save(fig, "crossover.pdf")


# --------------------------------------------------------------------------
# fig:palettization
# --------------------------------------------------------------------------
def fig_palettization() -> None:
    F = "fig:palettization (palettization.pdf)"
    bit_rows = [row(F, "(a) bit width", "palettization-bits-single-layer-mac", f"ST-{n}")
                for n in range(239, 245)]
    grp_rows = [row(F, "(b) group size", "palettization-group-size", f"ST2-{n}")
                for n in range(188, 197)]

    fig, axes = plt.subplots(1, 2, figsize=(DOUBLE_W, 2.2), gridspec_kw={"wspace": 0.3})

    # (a) bit width, ordinal axis; "full" = not palettized
    ax = axes[0]
    labels, ys = [], []
    for r in bit_rows:
        q = config(r)["quant"]
        labels.append("full" if q == "full" else q.lstrip("p"))
        ys.append(float(r["value"]))
    xs = list(range(len(labels)))
    ax.plot(xs[:-1], ys[:-1], color=BLUE, marker="o", ls="-", label="palettized")
    ax.plot(xs[-1:], ys[-1:], color=VERM, marker="s", ls="none", label="not palettized")
    ax.set_xticks(xs, labels)
    ax.set_xlabel("Palette width (bits per weight)")
    ax.set_ylabel(unit_label(bit_rows, "Latency per prediction"))
    ax.set_ylim(0, 0.9)
    ax.set_xlim(-0.5, len(xs) - 0.5)
    for x, y in zip(xs, ys):
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points", xytext=(0, 5),
                    ha="center", fontsize=6.5)
    ax.legend(loc="lower right")
    panel_label(ax, "a")
    note(ax, "one decoder layer, context 127,\ndecode step; Mac (as written)")

    # (b) group size, log2 axis; per-tensor as a reference line
    ax = axes[1]
    pts, per_tensor = [], None
    for r in grp_rows:
        c = config(r)
        if c["palettization_granularity"] == "per_tensor":
            per_tensor = float(r["value"])
        else:
            pts.append((cfg_int(r, "group_size"), float(r["value"])))
    pts.sort()
    gx, gy = zip(*pts)
    ax.plot(gx, gy, color=BLUE, marker="o", ls="-", label="per grouped channel")
    ax.axhline(per_tensor, color=VERM, ls="--", lw=1.0, label=f"per tensor ({per_tensor:.2f})")
    ax.set_xscale("log", base=2)
    ax.xaxis.set_major_locator(FixedLocator(list(gx)))
    ax.xaxis.set_major_formatter(FuncFormatter(plain_int))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("Group size (channels sharing one palette)")
    ax.set_ylabel(unit_label(grp_rows, "Latency per prediction"))
    ax.set_ylim(0, 1.1)
    for x, y in pts:
        first = x == pts[0][0]
        above = first or y > per_tensor + 0.05
        ax.annotate(f"{y:.2f}", (x, y), textcoords="offset points",
                    xytext=(6, 0) if first else ((0, 5) if above else (0, -5)),
                    ha="left" if first else "center",
                    va="center" if first else ("bottom" if above else "top"), fontsize=6.5)
    ax.legend(loc="lower right")
    panel_label(ax, "b")
    note(ax, "device, model, bit width\nand shape not stated", x=0.98, ha="right")
    save(fig, "palettization.pdf")


# --------------------------------------------------------------------------
# fig:shapes
# --------------------------------------------------------------------------
def fig_shapes() -> None:
    F = "fig:shapes (shapes.pdf)"
    ct_rows = [row(F, "(a) compile time", "load-enumerated-shapes-compile-time", f"ST-{n}-compileTime")
               for n in range(273, 280)]
    # STH-259 (13 instances, an older 'S127' line for the 28-layer model with head)
    # is a different configuration and is deliberately not plotted.
    n_rows = [row(F, "(b) instances that fit", "load-enumerated-shapes-instance-count", f"ST-{n}-memoryN")
              for n in (273, 274, 275, 279)]

    fig, axes = plt.subplots(1, 2, figsize=(SINGLE_W, 1.9), gridspec_kw={"wspace": 0.55})
    ax = axes[0]
    xs = [cfg_int(r, "enumerated_shapes") for r in ct_rows]
    ys = [float(r["value"]) for r in ct_rows]
    ax.plot(xs, ys, color=BLUE, marker="o", ls="none")
    # thin line in record order, only to guide the eye; both 5-shape runs are drawn
    ax.plot(xs, ys, color=BLUE, ls="-", lw=0.6, alpha=0.6)
    ax.set_xlabel("Enumerated shapes")
    ax.set_ylabel(unit_label(ct_rows, "Compile time, one layer").replace(" (", "\n("))
    ax.set_xticks(range(1, 7))
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 2000)
    ax.set_xlim(0.4, 6.6)
    ax.yaxis.set_major_locator(FixedLocator([0, 500, 1000, 1500, 2000]))
    panel_label(ax, "a", x=-0.05)
    note(ax, "device not\nstated", x=0.97, y=0.04, ha="right", va="bottom")

    ax = axes[1]
    xs = [cfg_int(r, "enumerated_shapes") for r in n_rows]
    ys = [float(r["value"]) for r in n_rows]
    ax.plot(xs, ys, color=VERM, marker="s", ls="none")  # no line: 4 and 5 shapes not recorded
    ax.set_xlabel("Enumerated shapes")
    ax.set_ylabel("Instances that fit, full model\n(count, inferred)" if any(
        r["unit_certainty"] != "stated" for r in n_rows) else "Instances that fit, full model")
    ax.set_xticks(range(1, 7))
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 14.5)
    ax.set_xlim(0.4, 6.6)
    ax.yaxis.set_major_locator(FixedLocator([0, 4, 8, 12]))
    note(ax, "device not\nstated (iPhone\nprobable)", x=0.97, y=0.04, ha="right", va="bottom")
    for x, y in zip(xs, ys):
        ax.annotate(f"{int(y)}", (x, y), textcoords="offset points", xytext=(0, 4),
                    ha="center", fontsize=6.5)
    panel_label(ax, "b", x=-0.05)
    save(fig, "shapes.pdf")


# --------------------------------------------------------------------------
# fig:limits
# --------------------------------------------------------------------------
VARIANTS = OrderedDict(
    [
        ("original", dict(color=BLUE, marker="o", label="original attention")),
        ("original+head", dict(color=GREEN, marker="D", label="original attention + LM head")),
        ("split1", dict(color=VERM, marker="^", label="heads split singly")),
        ("nosm", dict(color=PURPLE, marker="v", label="original, no softmax/mask add")),
    ]
)


def _variant(r: dict) -> tuple[int, str]:
    c = config(r)
    layers_s = c["layers"]
    n = int(re.match(r"\d+", layers_s).group(0))
    head = "+ head" in layers_s
    att = c.get("attention", "")
    if att.startswith("splitHeadSize=1"):
        v = "split1"
        assert not head
    elif att.startswith("original without softmax"):
        v = "nosm"
    elif att == "original":
        v = "original+head" if head else "original"
    else:
        sys.exit(f"{r['id']}: unknown attention variant {att!r}")
    return n, v


def _loaded(r: dict) -> bool:
    o = r["outcome"]
    if o == "ok":
        return True
    if o in ("fail", "load_error_-14"):
        return False
    sys.exit(f"{r['id']}: unexpected outcome {o!r}")


def fig_limits() -> None:
    F = "fig:limits (limits.pdf)"
    # (a) iPhone (as written): shape sets x attention variant
    claim_of = {}
    for cid in ("limits-iphone-layers-per-chunk-4b", "limits-boundary-depends-on-variant"):
        for v in CLAIMS[cid]["values"]:
            if v["evidence_id"].endswith("-iPhone"):
                claim_of.setdefault(v["evidence_id"], cid)
    a_rows = [row(F, "(a) iPhone, by shape set and attention variant", claim_of[e], e)
              for e in sorted(claim_of)]
    shape_sets = OrderedDict(
        [
            ("PE200", "P, E $\\leq$ 200"),
            ("PE1000", "P, E $\\leq$ 1000"),
            ("E1000 with P64", "P 64, E 1000"),
        ]
    )
    offsets = dict(zip(VARIANTS, (-0.27, -0.09, 0.09, 0.27)))
    UNSTATED = dict(color="black", marker="s", label="attention not stated")

    fig, axes = plt.subplots(1, 3, figsize=(DOUBLE_W, 2.75),
                             gridspec_kw={"width_ratios": [1.45, 0.85, 1.0]})
    ax = axes[0]
    for r in a_rows:
        sset = config(r)["shapes"]
        if sset not in shape_sets:
            sys.exit(f"{r['id']}: unknown shape set {sset!r}")
        n, v = _variant(r)
        x = list(shape_sets).index(sset) + offsets[v]
        st = VARIANTS[v]
        ok = _loaded(r)
        ax.plot([x], [n], ls="none", marker=st["marker"], ms=6, mew=1.1, color=st["color"],
                mfc=st["color"] if ok else "white", zorder=3)
    ax.set_xticks(range(len(shape_sets)), list(shape_sets.values()))
    ax.set_xlim(-0.6, len(shape_sets) - 0.4)
    ax.grid(axis="x", visible=False)
    for i in range(1, len(shape_sets)):
        ax.axvline(i - 0.5, color="#DDDDDD", lw=0.6, zorder=1)
    ax.set_ylim(4.5, 19.5)
    ax.yaxis.set_major_locator(FixedLocator([6, 9, 10, 11, 12, 18]))
    ax.set_ylabel("Decoder layers in the chunk")
    ax.set_xlabel("Enumerated shapes (P prefill, E decode)")
    panel_label(ax, "a")
    note(ax, "4B model, iPhone\n(both as written)", x=0.98, y=0.97, ha="right")

    # (b), (c) device not stated: one shape length per build, categorical axis
    specs = [
        (axes[1], "b", "limits-prefill-length-10-layers", "P", VARIANTS["original"],
         "Prefill shape (tokens)", "(b) prefill length, device not stated"),
        (axes[2], "c", "limits-decode-length-vs-layers", "E", UNSTATED,
         "Decode shape (tokens)", "(c) decode length, device not stated"),
    ]
    for ax, letter, cid, prefix, st, xlabel, pname in specs:
        pts = []
        for v in CLAIMS[cid]["values"]:
            r = row(F, pname, cid, v["evidence_id"])
            shp = config(r)["shapes"]
            m = re.fullmatch(prefix + r"(\d+)", shp)
            if not m:
                sys.exit(f"{r['id']}: shape {shp!r} does not match {prefix}<n>")
            if cid.startswith("limits-prefill") and config(r).get("attention") != "original":
                sys.exit(f"{r['id']}: expected original attention")
            pts.append((int(m.group(1)), cfg_int(r, "layers"), _loaded(r)))
        cats = sorted({p[0] for p in pts})
        for length, n, ok in pts:
            ax.plot([cats.index(length)], [n], ls="none", marker=st["marker"], ms=6, mew=1.1,
                    color=st["color"], mfc=st["color"] if ok else "white", zorder=3)
        ax.set_xticks(range(len(cats)), [str(c) for c in cats])
        ax.set_xlim(-0.6, len(cats) - 0.4)
        ax.grid(axis="x", visible=False)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0, 14.5)
        ax.yaxis.set_major_locator(FixedLocator(sorted({p[1] for p in pts})))
        panel_label(ax, letter)
    axes[1].set_ylabel("Decoder layers in the chunk")
    note(axes[1], "device and model\nnot stated (iPhone,\nQwen3-4B probable)", x=0.5, y=0.42, ha="center")
    note(axes[2], "device and model\nnot stated (iPhone,\nQwen3-4B probable)", x=0.5, y=0.42, ha="center")

    handles = [Line2D([], [], ls="none", marker=s["marker"], color=s["color"], mfc=s["color"],
                      ms=5, label=s["label"]) for s in list(VARIANTS.values()) + [UNSTATED]]
    handles += [
        Line2D([], [], ls="none", marker="none", label=" "),
        Line2D([], [], ls="none", marker="o", color=GREY, mfc=GREY, ms=5, label="loaded"),
        Line2D([], [], ls="none", marker="o", color=GREY, mfc="white", mew=1.1, ms=5,
               label="failed to load (error $-14$ in a)"),
    ]
    fig.legend(handles=handles, loc="outside upper center", ncol=4, fontsize=6.8,
               handletextpad=0.3, columnspacing=1.2, labelspacing=0.35)
    save(fig, "limits.pdf")


# --------------------------------------------------------------------------
# fig:timeline
# --------------------------------------------------------------------------
# Public lane: (date, label, bib key, source of the date, text the BibTeX entry must contain
# to confirm the date, or None where the date comes from repository metadata instead).
PUBLIC = [
    ("2022-06-06", "Apple ml-ane-\ntransformers:\nchannels-first,\nper-head attention",
     "apple2022mlanetransformers", "first commit 2022-06-06 (BibTeX note; repository clone)", "2022-06-06"),
    ("2023-09-16", "more-ane-\ntransformers:\nenumerated KV-\ncache trials\n(shelved)",
     "panaro2023moreane", "commit 'Add multiple experiments around enumerated inputs', 2023-09-16 (repository history; not in the BibTeX note)", None),
    ("2024-05-25", "coreml-llm-cli:\nseparate cache-\nupdate model\n(cache as I/O)",
     "panaro2024coremlllmcli", "initial commit 35c8b9f, 2024-05-25 (repository history; not in the BibTeX note)", None),
    ("2024-07-06", "coreml-llm-cli,\nsequoia branch:\nprefill + generate,\none context",
     "panaro2024sequoia", "commit d3ddaf1, author date 2024-07-06 22:23 UTC-4 (BibTeX note)", "6 July 2024"),
    ("2024-11-01", "Apple Llama\nexample: state +\nflexible cache\nlength (GPU)",
     "apple2024llamacoreml", "published 1 November 2024 (BibTeX note)", "1 November 2024"),
    ("2025-02-08", "ANEMLL first\npublic commit:\nstate KV cache,\nfixed context",
     "anemll2025v010", "commit e53105d authored 2025-02-08 (BibTeX note)", "2025-02-08"),
    ("2025-07-07", "ANEMLL 0.3.4:\nexact fp16-\nsafe RMSNorm",
     "anemll2025v034", "commit d927b0b, 2025-07-07 (BibTeX note)", "2025-07-07"),
    ("2026-02-14", "ANEMLL 0.3.5:\nselectable\ncontext\n(experimental)",
     "anemll2026releasenotes035", "released 2026-02-14 (BibTeX note)", "2026-02-14"),
    ("2026-06-08", "Apple coreai-\nmodels: ladder\nof static\nfunctions",
     "apple2026coreaimodels", "initial commit b1cb71b, 2026-06-08 (BibTeX note)", "2026-06-08"),
    ("2026-10-19", "ANEMLL Forge\n0.2.1: 192K\ncontext\n(Core AI)",
     "anemllforge2026releasenotes021", "release notes added 2026-10-19, commit c7db85b (BibTeX note)", "2026-10-19"),
    ("2026-10-23", "Anemone\n(Core AI)",
     "vakharwala2026anemone", "repository created 2026-10-23 (repository metadata; the BibTeX note cites a later commit)", None),
]

# Author lane: (date, label, scrubbed commit hashes that PROVENANCE.md lists for it).
AUTHOR = [
    ("2025-02-24", "Swift runtime package: first commit", ["1563c3e"]),
    ("2025-03-22", "work starts from a copy of ANEMLL's converter;\nCore ML state KV cache; per-head attention", ["dab22e2"]),
    ("2025-04-18", "Xcode report of a decoder that only reads its state", ["86d0182"]),
    ("2025-04-20", "EnumeratedShapes; ext decoder plus separate\nprefillCache / extCache writers sharing one state", ["3b5bde1"]),
    ("2025-04-21", "layer stack split into chunks (04-21, 04-22)", ["3bb1f96", "aee867f"]),
    ("2025-06-06", "log-domain RMSNorm", ["bc9609e"]),
    ("2025-06-15", "context lengths [64, 256, 512, 1024, 2048]\n(cache as model input)", ["e97d621"]),
    ("2025-06-19", "bucket selection and growth in Swift", ["d25732f", "3785680"]),
    ("2025-06-22", "context lengths [64, 1024, 4000, 8000]", ["f0dad6d"]),
    ("2025-06-23", "three-way LM head; 6-bit palettization", ["b99c874"]),
    ("2025-07-04", "DAC audio decoder rewritten for the ANE", ["e9fd799"]),
]

TIMELINE_SOURCES: list[tuple[str, str, str, str]] = []


def _flat(label: str) -> str:
    return label.replace("-\n", "-").replace("\n", " ")


def _check_timeline_sources() -> None:
    prov = (REPO / "PROVENANCE.md").read_text().splitlines()
    for date, label, hashes in AUTHOR:
        found = []
        for h in hashes:
            hits = [ln for ln in prov if f"`{h}`" in ln and ln.startswith("| 20")]
            if not hits:
                sys.exit(f"timeline: commit {h} not found in the PROVENANCE.md evidence table")
            dates = sorted({ln.split("|")[1].strip()[:10] for ln in hits})
            found.append(f"{h} ({', '.join(dates)})")
            # the plotted date is the date of the first commit listed for the milestone
            if h == hashes[0] and date not in dates:
                sys.exit(f"timeline: {h} is dated {dates} in PROVENANCE.md, figure says {date}")
        TIMELINE_SOURCES.append(("private (author)", date, _flat(label),
                                 "PROVENANCE.md section 3.2, scrubbed commit " + "; ".join(found)))
    bib = (REPO / "paper" / "references.bib").read_text()
    for date, label, key, src, must in PUBLIC:
        m = re.search(r"@\w+\{" + re.escape(key) + r",(.*?)\n\}", bib, re.S)
        if not m:
            sys.exit(f"timeline: bib key {key} not in paper/references.bib")
        if must is not None and must not in m.group(1):
            sys.exit(f"timeline: '{must}' not found in the BibTeX entry {key}")
        TIMELINE_SOURCES.append(("public", date, _flat(label), f"`{key}`: {src}"))


def _d(s: str) -> dt.date:
    return dt.date.fromisoformat(s)


def _fanout(fig, ax, items, color, sign, y_knee, y_text, fs=7, gap_pt=5.0,
            with_date=True, bbox=None, route=None):
    """Dated markers on the axis line, labels fanned out along one row.

    Labels keep the date order, so leader lines never cross; each label is moved
    the least distance needed to clear its neighbours and the axis ends.
    """
    px_per_unit = ax.transData.transform((1.0, 0))[0] - ax.transData.transform((0.0, 0))[0]
    gap = gap_pt / 72 * fig.dpi / px_per_unit
    xmin, xmax = ax.get_xlim()
    va = "bottom" if sign > 0 else "top"
    texts, want, width = [], [], []
    for date, label in items:
        x = mdates.date2num(_d(date))
        t = ax.text(x, y_text, f"{date}\n{label}" if with_date else label, ha="center",
                    va=va, fontsize=fs, linespacing=1.08, zorder=4, bbox=bbox)
        bb = t.get_window_extent()
        texts.append(t)
        want.append(x)
        width.append(bb.width / px_per_unit)
    left = [0.0] * len(items)
    for i, (x, w) in enumerate(zip(want, width)):
        lo = xmin if i == 0 else left[i - 1] + width[i - 1] + gap
        left[i] = max(x - w / 2, lo)
    for i in range(len(items) - 1, -1, -1):
        hi = xmax if i == len(items) - 1 else left[i + 1] - gap
        left[i] = min(left[i], hi - width[i])
    for i, ((date, _l), t) in enumerate(zip(items, texts)):
        x = want[i]
        xc = left[i] + width[i] / 2
        t.set_x(xc)
        if route is None:
            xs, ys = [x, x, xc], [0, y_knee, y_text]
        else:   # (x of a free column, y at which to enter it, y at which to leave it)
            rx, y0, y1 = route[i]
            xs, ys = [x, x, rx, rx, xc], [0, y0 * 0.6, y0, y1, y_text]
        ax.plot(xs, ys, color=color, lw=0.55, zorder=2, solid_joinstyle="round")
        ax.plot([x], [0], marker="o", color=color, ms=3.6, zorder=3, mec="white", mew=0.4)
    return [(left[i], width[i]) for i in range(len(items))]


def _lane_axes(ax):
    ax.grid(False)
    for s in ("left", "right", "top"):
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_position(("data", 0))
    ax.yaxis.set_visible(False)
    ax.tick_params(axis="x", direction="inout", length=4, pad=2)


def fig_timeline() -> None:
    _check_timeline_sources()
    # dpi=72 so that text extents (measured by the PDF renderer at 72 dpi) and the
    # data-to-display transform use the same scale in _fanout
    fig, (a, b, lst) = plt.subplots(3, 1, figsize=(DOUBLE_W, 5.1), dpi=72, layout="none",
                                    gridspec_kw={"height_ratios": [2.35, 0.72, 0.9], "hspace": 0.12})
    fig.subplots_adjust(left=0.035, right=0.985, top=0.97, bottom=0.01)
    for ax in (a, b):
        _lane_axes(ax)

    # (a) whole period: public lane above the axis, author lane (ticks only) below
    a.set_xlim(mdates.date2num(_d("2022-01-01")), mdates.date2num(_d("2027-01-31")))
    a.set_ylim(-1.5, 4.1)
    a.xaxis.set_major_locator(mdates.YearLocator())
    a.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    a.xaxis.set_minor_locator(mdates.MonthLocator(bymonth=[4, 7, 10]))
    # Two rows of labels so that every public label fits. The leaders of the upper row run
    # up through the free column between the two lower labels that bracket their date.
    pub = [(d, l) for d, l, *_ in PUBLIC]
    upper_dates = {"2024-07-06", "2025-02-08", "2026-02-14", "2026-10-19"}
    lower = [p for p in pub if p[0] not in upper_dates]
    upper = [p for p in pub if p[0] in upper_dates]
    boxes = _fanout(fig, a, lower, BLUE, +1, 0.3, 0.55)
    route = []
    for d, _l in upper:
        x = mdates.date2num(_d(d))
        before = [i for i, p in enumerate(lower) if p[0] < d]
        i = before[-1]
        gap_x = (boxes[i][0] + boxes[i][1] + boxes[i + 1][0]) / 2 if i + 1 < len(lower) else x
        route.append((gap_x, 0.42, 2.05))
    _fanout(fig, a, upper, BLUE, +1, 2.15, 2.35, route=route)
    for d, *_ in AUTHOR:
        a.plot([mdates.date2num(_d(d))], [-0.5], marker="|", color=VERM, ms=6, mew=0.9)
    x0, x1 = mdates.date2num(_d(AUTHOR[0][0])), mdates.date2num(_d(AUTHOR[-1][0]))
    a.annotate("", xy=(x0, -0.95), xytext=(x1, -0.95),
               arrowprops=dict(arrowstyle="|-|,widthA=0.25,widthB=0.25", color=VERM, lw=0.7))
    a.text(x0 - 20, -0.95, "our private milestones, 2025-02-24 to 2025-07-04 (panel b)",
           fontsize=7, va="center", ha="right")
    a.text(0.0, 0.985, "public", transform=a.transAxes, fontsize=7, style="italic", color=BLUE,
           va="top", ha="left")
    a.text(0.0, 0.02, "private git history", transform=a.transAxes, fontsize=7, style="italic",
           color=VERM, va="bottom", ha="left")
    panel_label(a, "a", x=-0.01, y=0.92)

    # (b) zoom on the author's milestones (numbered; list below); ANEMLL for reference
    b.set_xlim(mdates.date2num(_d("2025-01-20")), mdates.date2num(_d("2025-07-25")))
    b.set_ylim(-1.25, 2.0)
    b.xaxis.set_major_locator(mdates.MonthLocator())
    b.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    b.xaxis.set_minor_locator(mdates.WeekdayLocator(byweekday=mdates.MO))
    b.tick_params(axis="x", pad=1)
    _fanout(fig, b, [(next(p[0] for p in PUBLIC if p[2] == "anemll2025v010"), "ANEMLL first public commit")], BLUE, +1, 0.6, 1.05)
    circ = dict(boxstyle="circle,pad=0.18", fc="white", ec=VERM, lw=0.6)
    _fanout(fig, b, [(d, str(k)) for k, (d, _l, _h) in enumerate(AUTHOR, 1)], VERM, +1, 0.2, 0.42,
            fs=7, gap_pt=3.0, with_date=False, bbox=circ)
    b.text(1.0, 0.985, "private git history (numbered, listed below)", transform=b.transAxes,
           fontsize=7, style="italic", color=VERM, va="top", ha="right")
    panel_label(b, "b", x=-0.01, y=0.80)

    lst.axis("off")
    cols = [AUTHOR[:6], AUTHOR[6:]]
    k = 1
    line_h = 0.118
    for ci, col in enumerate(cols):
        y = 1.0
        x = 0.0 if ci == 0 else 0.53
        for d, label, _h in col:
            lst.text(x + 0.012, y, str(k), transform=lst.transAxes, fontsize=7, ha="center",
                     va="top", bbox=circ)
            lst.text(x + 0.03, y, d, transform=lst.transAxes, fontsize=7, ha="left", va="top")
            lst.text(x + 0.11, y, label, transform=lst.transAxes, fontsize=7,
                     ha="left", va="top", linespacing=1.1)
            y -= line_h * (label.count("\n") + 1) + 0.035
            k += 1
    save(fig, "timeline.pdf")


# --------------------------------------------------------------------------
# FIGURE_SOURCES.md
# --------------------------------------------------------------------------
def write_sources() -> None:
    out = [
        "# Figure sources",
        "",
        "Generated by `make_figures.py`; do not edit by hand. Each plotted value is the tidy-CSV",
        "row named here, which is one of the values of the named claim in `data/claims.json`.",
        "No claim with status `do-not-quote` is plotted. Raw locations of every evidence id are",
        "in `data/claims.json` (`evidence.rows[].raw`).",
        "",
        "## Data figures",
        "",
        "| Figure | Panel | Claim id (status) | Evidence ids | Tidy file |",
        "|---|---|---|---|---|",
    ]
    for fig, panels in SOURCES.items():
        for panel, claims in panels.items():
            for cid, items in claims.items():
                files = sorted({f for _e, f in items})
                ids = ", ".join(e for e, _f in items)
                out.append(f"| {fig} | {panel} | `{cid}` ({CLAIMS[cid]['status']}) | {ids} | "
                           + ", ".join(f"`{f}`" for f in files) + " |")
    out += [
        "",
        "Values of these claims that are deliberately not plotted: `STH-259` (claim",
        "`load-enumerated-shapes-instance-count`; a superseded line for a different configuration,",
        "the 28-layer model with head at context 127), `ST2-041-Mac`, `ST2-046-Mac` and the Mac/iPhone",
        "latencies of `limits-iphone-layers-per-chunk-4b` (fig:limits shows load outcomes only; the Mac",
        "loaded the 18-layer chunk that failed on the iPhone).",
        "",
        "## Timeline dates (timeline.pdf)",
        "",
        "Author-lane dates are git author dates of the private repositories (PROVENANCE.md,",
        "section 3.2; the script checks each commit hash and date against that table). They",
        "establish independent development, not public priority. Public-lane dates cite",
        "`paper/references.bib` (the script checks that each key exists and, where the date",
        "comes from the BibTeX note, that the entry contains it).",
        "",
        "| Lane | Date | Label | Source of the date |",
        "|---|---|---|---|",
    ]
    for lane, date, label, src in TIMELINE_SOURCES:
        out.append(f"| {lane} | {date} | {label} | {src} |")
    out += [
        "",
        "## Non-data figures",
        "",
        "| Figure | File | Source |",
        "|---|---|---|",
        "| fig:architecture | `architecture.tex` (TikZ) | artifact names and request flow from `runtime/README.md` (sections 'Model directory' and 'How a request runs'); no measured values |",
        "",
    ]
    (HERE / "FIGURE_SOURCES.md").write_text("\n".join(out))
    print(f"wrote {(HERE / 'FIGURE_SOURCES.md').relative_to(REPO)}")


def main() -> None:
    fig_context()
    fig_crossover()
    fig_palettization()
    fig_shapes()
    fig_limits()
    fig_timeline()
    write_sources()


if __name__ == "__main__":
    main()
