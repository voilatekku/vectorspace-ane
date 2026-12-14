#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Build data/tidy/*.csv from data/raw/, data/perf-reports/ and data/screenshots/.

Design rule: NUMBERS ARE NEVER TYPED INTO THIS SCRIPT (with the single exception
of the screenshot table, which transcribes what is visible in the images).
Every value is cut out of the cited line of a file in data/raw/ by a regular
expression, so a transcription error is impossible; what IS written by hand
here is the *context* of each number (what was measured, on which device, in
which unit) together with a certainty label:

    stated    the note itself says so on or above the cited line
    inferred  not written; deduced, and the `notes` column says from what
    unknown   not written and not deducible; `notes` may give a best guess

Run from anywhere:   python3 data/scripts/build_tidy.py
Standard library only; deterministic output.

After writing the CSVs the script re-opens every cited raw line and checks that
the raw value string really occurs there (see `verify`).
"""
from __future__ import annotations

import csv
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, ".."))
RAW = os.path.join(DATA, "raw")
TIDY = os.path.join(DATA, "tidy")

FIELDS = [
    "id", "table", "metric", "value", "value_raw", "outcome",
    "unit", "unit_certainty", "device", "device_certainty",
    "model", "model_certainty", "config", "tool", "strength",
    "source_file", "source_lines", "raw_copy", "commit", "commit_date", "notes",
]

# source key -> (original repo path, path under data/raw)
SOURCES = {
    "ST": ("AneFactory/speedTest.md", "AneFactory/speedTest.md"),
    "ST2": ("AneFactory/speedTest2.md", "AneFactory/speedTest2.md"),
    "STP": ("AneFactory/speedTestP.md", "AneFactory/speedTestP.md"),
    "PPL": ("AneFactory/perplexity.md", "AneFactory/perplexity.md"),
    "SD": ("VectorSpaceAppScreenshots/speeddata.md", "VectorSpaceAppScreenshots/speeddata.md"),
    "STH": ("AneFactory/speedTest.md@1a357a7", "AneFactory/history/speedTest.md@1a357a7"),
    "ST2H": ("AneFactory/speedTest2.md@5093d11", "AneFactory/history/speedTest2.md@5093d11"),
    "PPLH": ("AneFactory/perplexity.md@f485faa", "AneFactory/history/perplexity.md@f485faa"),
}
HISTORY_COMMITS = {  # commit that the superseded copy was taken from
    "STH": ("1a357a7", "2025-07-29"),
    "ST2H": ("5093d11", "2025-08-09"),
    "PPLH": ("f485faa", "2025-08-23"),
}

# table name -> csv file
TABLE_FILE = {
    "e2e_screenshot": "end_to_end.csv",
    "e2e_speeddata": "end_to_end.csv",
    "context_length": "end_to_end.csv",
    "conv2d_seq_len_cpu_vs_ane": "op_timings.csv",
    "qkv_projection_conv_vs_linear": "op_timings.csv",
    "attention_qk_product": "op_timings.csv",
    "attention_ext_with_state": "op_timings.csv",
    "attention_block": "op_timings.csv",
    "mlp_conv_vs_linear": "op_timings.csv",
    "block_composition": "op_timings.csv",
    "decoder_28_layers": "op_timings.csv",
    "rope": "op_timings.csv",
    "palettization_bits_single_layer": "palettization_timing.csv",
    "palettization_bits_full_model": "palettization_timing.csv",
    "quantization_variants_4b_1layer": "palettization_timing.csv",
    "palettization_group_size": "palettization_timing.csv",
    "context_scaling_single_layer": "layer_scaling.csv",
    "layer_count_scaling": "layer_scaling.csv",
    "attention_variants_single_layer": "attention_variants.csv",
    "attention_variants_pe4000_9l": "attention_variants.csv",
    "attention_variants_e16000": "attention_variants.csv",
    "attention_variants_p2000_1l": "attention_variants.csv",
    "attention_variants_e64_4l": "attention_variants.csv",
    "uncached_first_load": "load_and_compile.csv",
    "load_time": "load_and_compile.csv",
    "enumerated_shapes_compile_time": "load_and_compile.csv",
    "pressure_test": "memory.csv",
    "wired_memory": "memory.csv",
    "layer_limit": "load_limits.csv",
    "prefill_length_limit": "load_limits.csv",
    "sequence_ceiling": "load_limits.csv",
    "perplexity_notes": "perplexity.csv",
    "perplexity_notebook": "perplexity.csv",
    "perplexity_superseded": "perplexity.csv",
    "unlabelled": "undecoded.csv",
    "xcode_report": "xcode_reports.csv",
}

# ----------------------------------------------------------------------------
# Recurring context strings
# ----------------------------------------------------------------------------
MS = dict(unit="ms", unit_certainty="inferred")
NOTE_MS = "unit not written; ms per prediction inferred (README: Units, U1)"
TOOL_X = "not stated (Xcode Core ML performance report inferred, README U2)"
TOOL_APP = "tester app (stated: 'App')"
TOOL_PRESS = "tester app pressure test (inferred, README D-pressure)"
HAND = "hand-recorded"
IPHONE_STATED = dict(device="iPhone 14 (as written)", device_certainty="stated")
IPHONE = dict(device="iPhone (as written)", device_certainty="stated")
MAC = dict(device="Mac (as written)", device_certainty="stated")
DEV_UNKNOWN = dict(device="unknown", device_certainty="unknown")
Q06_COMPONENT = dict(
    model="synthetic module with Qwen3-0.6B dimensions",
    model_certainty="inferred",
)
NOTE_Q06 = ("model not named; dimensions in the note (1024 hidden, 2048 = 16 heads x 128, 8 KV heads, "
            "28 layers) are those of Qwen3-0.6B")
NOTE_DEV_LAYER = ("device not stated for the 'Layer by Layer' section (lines 32-235); best guess iPhone 14 "
                  "(same ~0.5 ms ANE floor as lines 4-6; the first 'on mac' label appears at line 237)")

ROWS: list[dict] = []
_raw_cache: dict[str, list[str]] = {}
_line_dates: dict[tuple[str, int], tuple[str, str]] = {}


def raw_lines(key: str) -> list[str]:
    if key not in _raw_cache:
        with open(os.path.join(RAW, SOURCES[key][1]), encoding="utf-8") as handle:
            _raw_cache[key] = handle.read().split("\n")
    return _raw_cache[key]


def load_line_dates() -> None:
    with open(os.path.join(RAW, "LINE_DATES.csv"), encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            for line in range(int(row["first_line"]), int(row["last_line"]) + 1):
                _line_dates[(row["raw_file"], line)] = (row["commit"], row["commit_date"])


def num(raw: str) -> str:
    """Normalise an author value string to a plain decimal string ('' if not numeric)."""
    text = raw.strip().rstrip(".")
    if re.fullmatch(r"\d{1,3}(,\d{3})+", text):          # 133,226,496
        return text.replace(",", "")
    if re.fullmatch(r"\d+k", text):                       # 225k
        return str(int(text[:-1]) * 1000)
    if re.fullmatch(r"\.\d+", text):                      # .44
        return "0" + text
    if re.fullmatch(r"\d+(\.\d+)?", text):
        return text
    return ""


def add(key: str, line: int, raw: str, *, suffix: str = "", value: str | None = None,
        lines: str | None = None, **fields) -> dict:
    """Register one measurement taken from line `line` of source `key`."""
    text = raw_lines(key)[line - 1]
    if raw not in text:
        raise SystemExit(f"{key}:{line}: raw value {raw!r} not found in line {text!r}")
    original, raw_rel = SOURCES[key]
    if key in HISTORY_COMMITS:
        commit, date = HISTORY_COMMITS[key]
    else:
        commit, date = _line_dates[(raw_rel, line)]
    row = {name: "" for name in FIELDS}
    row.update(
        id=f"{key}-{line:03d}{('-' + suffix) if suffix else ''}",
        value=num(raw) if value is None else value,
        value_raw=raw,
        strength=HAND,
        source_file=original.split("@")[0],
        source_lines=lines or str(line),
        raw_copy=f"data/raw/{raw_rel}:{lines or line}",
        commit=commit,
        commit_date=date,
    )
    row.update(fields)
    missing = [name for name in ("table", "metric") if not row[name]]
    if missing:
        raise SystemExit(f"{row['id']}: missing {missing}")
    ROWS.append(row)
    return row


def block(key: str, first: int, last: int, pattern: str, config, common: dict,
          suffix=None, skip: tuple[int, ...] = (), header: str | None = None, each=None) -> None:
    """Apply `pattern` to every non-empty line first..last; group 'val' is the raw value."""
    regex = re.compile(pattern)
    for line in range(first, last + 1):
        if line in skip:
            continue
        text = raw_lines(key)[line - 1]
        if not text.strip():
            continue
        match = regex.search(text)
        if not match:
            raise SystemExit(f"{key}:{line}: pattern {pattern!r} does not match {text!r}")
        fields = dict(common)
        fields["config"] = config(match) if callable(config) else config
        lines = f"{header},{line}" if header else None
        row = add(key, line, match.group("val"), suffix=suffix(match) if suffix else "", lines=lines, **fields)
        if each:
            each(match, row)


def join_notes(*parts: str) -> str:
    return "; ".join(part for part in parts if part)


# ----------------------------------------------------------------------------
# speedTest.md
# ----------------------------------------------------------------------------
def build_speedtest() -> None:
    # A1  Conv2d by sequence length, CPU vs ANE, iPhone 14  (lines 1-13)
    block("ST", 3, 12, r"^(?P<seq>\d+), (?P<cu>CPU|ANE): (?P<val>[\d.]+)$",
          lambda m: f"op=Conv2d(in=2048,out=2048); seq_len={m['seq']}; compute_unit={m['cu']}",
          dict(table="conv2d_seq_len_cpu_vs_ane", metric="prediction_latency", **MS, **IPHONE_STATED,
               model="synthetic: one Conv2d(2048->2048)", model_certainty="stated", tool=TOOL_X,
               notes=join_notes(NOTE_MS, "device from line 1 ('on iPhone 14'); the only iPhone in the "
                                "machine-readable reports is an iPhone 14 Pro Max")),
          header="1")
    add("ST", 13, "17000 does not run on ANE", value="", table="sequence_ceiling", metric="runs_on_ane",
        outcome="fail", unit="", unit_certainty="", **IPHONE_STATED,
        model="synthetic: one Conv2d(2048->2048)", model_certainty="stated",
        config="op=Conv2d(in=2048,out=2048); seq_len=17000; compute_unit=ANE", tool=TOOL_X, lines="1,13",
        notes="15000 ran on ANE (line 12); 17000 did not; nothing between was recorded")

    # A2  Pressure test, 15000x15000 Conv2d (lines 16-26)
    press = dict(table="pressure_test", metric="instances_that_fit", unit="count", unit_certainty="stated",
                 **DEV_UNKNOWN, tool=TOOL_PRESS, model_certainty="stated")
    note_press = ("column header 'Fits' (line 19); device not stated, best guess iPhone "
                  "(follows the iPhone 14 block; pressure test is the iOS tester app)")
    for line, shape in ((20, "fixed [4]"), (21, "fixed [8000]"), (22, "RangeDim(1, 8000, default=512)")):
        block("ST", line, line, r":\s+(?P<val>\d+)$", f"weights=450MB full precision; seq_len_spec={shape}",
              dict(press, model="synthetic: Conv2d 15000x15000x1x1", notes=note_press), header="16-19")
    for line, shape in ((25, "fixed [8000]"), (26, "RangeDim(1, 8000, default=512)")):
        block("ST", line, line, r":\s+(?P<val>\d+)$", f"weights=225MB P8 (8-bit palettized); seq_len_spec={shape}",
              dict(press, model="synthetic: Conv2d 15000x15000x1x1", notes=note_press), header="16,24")

    # A3  "Layer by Layer optimzation / Assuming in Ext"  (lines 32-235)
    layer = dict(**MS, **DEV_UNKNOWN, **Q06_COMPONENT, tool=TOOL_X,
                 notes=join_notes(NOTE_MS, NOTE_Q06, NOTE_DEV_LAYER))
    app = dict(layer, tool=TOOL_APP)

    def cu_block(first, last, table, op, head, seq=None, base=layer, skip=()):
        block("ST", first, last,
              r"^(?:S=(?P<seq>\d+), )?(?P<app>App[,、]? ?)?(?:(?:MLP|NLP) )?(?P<cu>CPU|NE|GPU)(?P<q>, P4)?:? (?P<val>[\d.]+)$",
              lambda m: join_notes(f"op={op}", f"seq_len={m['seq'] or seq}" if (m['seq'] or seq) else "",
                                   f"compute_unit={'ANE' if m['cu'] == 'NE' else m['cu']}",
                                   "quant=P4" if m['q'] else ""),
              dict(base, table=table, metric="prediction_latency"), header=head, skip=skip,
              each=lambda m, row: row.update(tool=TOOL_APP) if m['app'] else None)

    cu_block(41, 42, "qkv_projection_conv_vs_linear", "QKV projections as Conv2d(1024->2048/1024/1024)", "36-40", seq=1)
    add("ST", 43, "Similar result with q norm and k norm", value="", table="qkv_projection_conv_vs_linear",
        metric="qualitative_note", outcome="text", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=QKV projections as Conv2d + q norm + k norm; seq_len=1", tool=TOOL_X, lines="36-43",
        notes="no number recorded")
    cu_block(49, 49, "qkv_projection_conv_vs_linear",
             "QKV projections as Linear(1024->2048/1024/1024); quant=FULL, P4 and L4 (one figure for all three)",
             "36,45-48", seq=1)
    add("ST", 50, "did not trigger ANE", value="", table="qkv_projection_conv_vs_linear", metric="runs_on_ane",
        outcome="not_on_ane", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=QKV projections as Linear; seq_len=1; quant=FULL, P4 and L4; compute_unit=ANE requested",
        tool=TOOL_X, lines="36,45-50", notes=join_notes(NOTE_Q06, NOTE_DEV_LAYER))

    cu_block(57, 62, "attention_qk_product", "Q*K einsum('bchq,bkhc->bkhq'); mode=prefill", "53-56")
    cu_block(68, 69, "attention_qk_product", "Q*K einsum + scaling; mode=prefill", "53,64-67")
    cu_block(73, 73, "attention_qk_product", "Q*K einsum + scaling; mode=ext (q is 1 token)", "53,71-72")
    add("ST", 74, "Did not trigger NE run", value="", table="attention_qk_product", metric="runs_on_ane",
        outcome="not_on_ane", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=Q*K einsum + scaling; mode=ext; seq_len=8000; compute_unit=ANE requested", tool=TOOL_X,
        lines="71-74", notes=join_notes(NOTE_Q06, NOTE_DEV_LAYER))
    add("ST", 90, "Very large", value="", table="attention_qk_product", metric="prediction_latency",
        outcome="text", **MS, **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=Q*K per-head split einsum (16 heads); mode=prefill; seq_len=4000; compute_unit=CPU",
        tool=TOOL_X, lines="76-90", notes="no number recorded")
    cu_block(91, 91, "attention_qk_product", "Q*K per-head split einsum (16 heads); mode=prefill", "76-89")
    add("ST", 92, "NE report says run of of memory", value="", table="attention_qk_product", metric="runs_on_ane",
        outcome="fail_out_of_memory", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=Q*K per-head split einsum (16 heads); mode=prefill; seq_len=8000; compute_unit=ANE",
        tool=TOOL_X, lines="76-92", notes=join_notes("'run of of memory' as written (out of memory)", NOTE_DEV_LAYER))
    cu_block(109, 109, "attention_qk_product", "Q*K per-head split einsum (16 heads); mode=ext", "95-108")
    add("ST", 110, "Did not trigger NE run", value="", table="attention_qk_product", metric="runs_on_ane",
        outcome="not_on_ane", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=Q*K per-head split einsum; mode=ext; seq_len=8000; compute_unit=ANE requested", tool=TOOL_X,
        lines="95-110", notes=join_notes(NOTE_Q06, NOTE_DEV_LAYER))
    cu_block(114, 115, "attention_qk_product", "torch.matmul(q,k)*scaling, k as (1,HIDDEN,SEQLEN); mode=ext", "112-113")
    add("ST", 116, "Did not trigger NE", value="", table="attention_qk_product", metric="runs_on_ane",
        outcome="not_on_ane", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=torch.matmul(q,k)*scaling; mode=ext; seq_len=4000 and 8000; compute_unit=ANE requested",
        tool=TOOL_X, lines="112-116", notes=join_notes(NOTE_Q06, NOTE_DEV_LAYER))
    cu_block(120, 122, "attention_qk_product", "torch.matmul(q,k)*scaling; mode=prefill", "118-119")
    cu_block(128, 128, "attention_qk_product", "transpose(k) then torch.matmul(q,k)*scaling; mode=ext", "125-127")
    block("ST", 129, 129, r"^S=(?P<seq>\d+), CPU: (?P<val>[\d.]+)$",
          "op=transpose(k) then torch.matmul(q,k)*scaling; mode=ext; seq_len=4000 AS WRITTEN (duplicate label); compute_unit=CPU",
          dict(layer, table="attention_qk_product", metric="prediction_latency",
               notes=join_notes(NOTE_MS, "lines 128 and 129 are both labelled 'S=4000, CPU'; the second is "
                                "probably S=8000 (cf. lines 114-115) but that is a guess", NOTE_DEV_LAYER)),
          header="125-127")
    add("ST", 130, "Does not trigger NE", value="", table="attention_qk_product", metric="runs_on_ane",
        outcome="not_on_ane", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=transpose(k) then torch.matmul(q,k)*scaling; mode=ext; compute_unit=ANE requested", tool=TOOL_X,
        lines="125-130", notes=join_notes(NOTE_Q06, NOTE_DEV_LAYER))

    cu_block(140, 145, "attention_ext_with_state", "matmul(q, keyCache buffer) with slot write key[:,:,100:101]=k; mode=ext with state",
             "132-139")
    add("ST", 139, "Suprisingly, appears to be working when S the below value, but not any other S", value="",
        table="attention_ext_with_state", metric="qualitative_note", outcome="text", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=matmul(q, keyCache buffer); mode=ext with state", tool=TOOL_X, lines="132-139",
        notes="author's remark: ran on ANE only for the listed S values (8000, 12000, 16000)")
    add("ST", 153, "Did not trigger", value="", table="attention_ext_with_state", metric="runs_on_ane",
        outcome="not_on_ane", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=stateful attention up to (not incl.) o_proj: softmax, +mask, matmul with valueCache; seq_len=64; compute_unit=ANE requested",
        tool=TOOL_X, lines="147-153", notes=join_notes(NOTE_Q06, NOTE_DEV_LAYER))
    add("ST", 154, "S<101 gives compilation error", value="", table="attention_ext_with_state",
        metric="qualitative_note", outcome="text", **DEV_UNKNOWN, **Q06_COMPONENT,
        config="op=stateful attention up to (not incl.) o_proj; seq_len<101", tool=TOOL_X, lines="147-154",
        notes="the test module writes cache slot 100 (lines 137, 149), so S<101 cannot compile; not an ANE limit")
    cu_block(155, 159, "attention_ext_with_state",
             "stateful attention up to (not incl.) o_proj: softmax, +mask, matmul with valueCache; mode=ext with state", "147-152")
    cu_block(162, 163, "attention_block", "full attention from QKV projections, without o_proj; mode=ext with state", "161")
    cu_block(167, 168, "attention_block", "full attention with o_proj = Linear(2048->1024); mode=ext with state", "165-166")

    cu_block(173, 184, "mlp_conv_vs_linear", "MLP as Conv2d (Qwen3NEMLP); quant=FULL", "171-172")
    cu_block(186, 187, "mlp_conv_vs_linear", "MLP as Conv2d (Qwen3NEMLP); quant=P4", "171,185")
    cu_block(192, 197, "mlp_conv_vs_linear", "MLP as Linear (modeling_qwen3.Qwen3MLP); quant=FULL", "190-191")
    cu_block(199, 200, "mlp_conv_vs_linear", "MLP as Linear (modeling_qwen3.Qwen3MLP); quant=P4", "190,198")

    cu_block(203, 205, "block_composition", "MLP with o_proj first", "202", seq=1)
    block("ST", 208, 209, r"^App, (?P<lab>MLP|NLP) (?P<cu>NE|CPU): (?P<val>[\d.]+)$",
          lambda m: f"op=two modules: (1) attention without o_proj on CPU, (2) MLP with o_proj on "
                    f"{'ANE' if m['cu'] == 'NE' else 'CPU'}; seq_len=1 (inherited from line 202)",
          dict(app, table="block_composition", metric="prediction_latency",
               notes=join_notes(NOTE_MS, "which of the two modules the figure times is not stated; 'NLP' on line 209 "
                                "is as written (probably MLP)", NOTE_DEV_LAYER)), header="207")
    cu_block(212, 215, "block_composition", "attention + MLP in a single module (one decoder layer without norms/RoPE?)", "211", seq=1)
    cu_block(218, 223, "decoder_28_layers", "the single-module layer of line 211 repeated 28 times", "217", seq=1)
    block("ST", 227, 227, r"^NE (?P<val>[\d.]+)$", "op=one full decoder layer, without RoPE multiply; compute_unit=ANE",
          dict(layer, table="rope", metric="prediction_latency"), header="225-226")
    block("ST", 232, 232, r"^NE: (?P<val>[\d.]+)$", "op=one full decoder layer, with k*cos RoPE multiply; compute_unit=ANE",
          dict(layer, table="rope", metric="prediction_latency"), header="225,228-231")
    block("ST", 235, 235, r"^Conv2d: (?P<val>[\d.]+)$", "op=rotary-embedding module as Conv2d; compute_unit=not stated",
          dict(layer, table="rope", metric="prediction_latency"), header="234")

    # A4  Palettization bits vs speed, single layer, Mac (lines 237-244)
    block("ST", 239, 244, r"^Ext, (?P<q>p\d|full): (?P<val>[\d.]+)$",
          lambda m: f"layers=1; mode=ext; seq_len=127; quant={m['q']}",
          dict(table="palettization_bits_single_layer", metric="prediction_latency", **MS, **MAC,
               model="Qwen3-0.6B, single decoder layer", model_certainty="inferred", tool=TOOL_X,
               notes=join_notes(NOTE_MS, "device from line 237 ('Single layer on mac quant test'); model inferred "
                                "from the surrounding 0.6B work; compute unit not written (ANE assumed)")),
          header="237-238")

    # A5  Full 28 layers with head (lines 246-252)
    def a5(line, pattern, mode):
        block("ST", line, line, pattern,
              lambda m: f"layers=28 + LM head; mode={mode}; seq_len=127; quant={m['q']}",
              dict(table="palettization_bits_full_model", metric="prediction_latency", **MS, **DEV_UNKNOWN,
                   model="Qwen3-0.6B (28 layers with head)", model_certainty="inferred",
                   tool=TOOL_X,
                   notes=join_notes(NOTE_MS, "device not stated; sits between two Mac-labelled tables and 1/7.65 ms "
                                    "= 131 t/s agrees with the ~127 t/s Mac end-to-end figures, so probably Mac")),
              header="246-248",
              each=lambda m, row: row.update(tool=TOOL_APP) if m.groupdict().get("app") else None)

    a5(249, r"^Prefill, (?P<q>P4): (?P<val>[\d.]+)$", "prefill")
    a5(250, r"^Prefill, (?P<q>P4), (?P<app>App): (?P<val>[\d.]+)$", "prefill")
    a5(251, r"^Prefill, (?P<q>P6), (?P<app>App): (?P<val>[\d.]+)$", "prefill")
    a5(252, r"^Ext, (?P<q>p6), (?P<app>app): (?P<val>[\d.]+)$", "ext")

    # A6  context length test (lines 256-261): the only end-to-end table in the notes
    ctx_common = dict(
        table="context_length", device="Mac (not stated)", device_certainty="inferred",
        model="Qwen3-0.6B (28 layers with head)", model_certainty="inferred",
        tool="VectorSpace Swift package test (inferred: prints 'secondsToSecondToken' and 'TokenPersecond')",
    )
    ctx_note = ("device, model and quantization are NOT written. Inferred Mac + Qwen3-0.6B: the column name "
                "'timeToSecondToken' is the VSTimer property printed by the Swift package test, which loaded models "
                "from an external volume; the package test configuration in those days was a single context window "
                "(128 / 4001) with 1 decoder chunk of 28 layers (excerpts.md: package-test-meta-*). "
                "Each row is probably a separately built fixed-context model. Single run each.")
    for line in range(258, 262):
        m = re.match(r"^(?P<ctx>\d+), (?P<ttft>[\d.]+), (?P<tps>[\d.]+)$", raw_lines("ST")[line - 1])
        cfg = f"context_size={m['ctx']}; quant=not stated; prompt=not stated"
        add("ST", line, m["ttft"], suffix="ttft", metric="timeToSecondToken", unit="s", unit_certainty="inferred",
            config=cfg, lines=f"256-257,{line}", **ctx_common,
            notes=join_notes("unit: seconds, inferred from VSTimer (CFAbsoluteTime differences)", ctx_note,
                             "README M1: this is time from request to FIRST generated token"))
        add("ST", line, m["tps"], suffix="tps", metric="tokens_per_second", unit="tokens/s", unit_certainty="stated",
            config=cfg, lines=f"256-257,{line}", **ctx_common,
            notes=join_notes("column header 't/s'", ctx_note,
                             "README M2: at this date tokens/s = (n-1)/(t_last - t_first) over ALL generated tokens "
                             "(the skip-first-10 rule was added on 2025-11-10)"))

    # A7  Mac single layer by context size (lines 262-267)
    block("ST", 263, 267, r"^(?P<ctx>\d+) (?P<val>[\d.]+)$",
          lambda m: f"layers=1 (no head); context_size={m['ctx']}; mode=not stated (ext assumed); quant=not stated",
          dict(table="context_scaling_single_layer", metric="prediction_latency", **MS, **MAC,
               model="Qwen3-0.6B, single decoder layer", model_certainty="inferred", tool=TOOL_X,
               notes=join_notes(NOTE_MS, "device from line 262 '(mac single layer without head)'; model inferred "
                                "from position under the 0.6B context-length table")),
          header="262")

    # A8  "Memoery test / 300MB 0.6 ext p4" (lines 270-279)
    for line in range(273, 280):
        cells = [c.strip() for c in raw_lines("ST")[line - 1].split(",")]
        seq, enum_n, mem_n, compile_t = cells
        cfg = f"layers=full model for memoryN / single layer without head for compileTime; seq_len={seq}; enumerated_shapes={enum_n}; mode=ext; quant=p4"
        common = dict(**DEV_UNKNOWN, model="Qwen3-0.6B ('300MB 0.6 ext p4')", model_certainty="inferred",
                      config=cfg, lines=f"270-272,{line}")
        if mem_n:
            add("ST", line, f", {mem_n},", suffix="memoryN", value=mem_n, table="pressure_test",
                metric="instances_that_fit", unit="count", unit_certainty="inferred", tool=TOOL_PRESS,
                notes="column 'memoryN'; read as the number of model instances that fit (same test as the "
                      "'Fits' column at line 19 and the superseded line 'S127. Fits 13 in memory'); device not stated",
                **common)
        add("ST", line, compile_t, suffix="compileTime", table="enumerated_shapes_compile_time",
            metric="compile_time", unit="ms", unit_certainty="inferred", tool="not stated",
            notes="column 'compileTime(single layer without head)'; unit not written: ms inferred because seconds "
                  "would mean 8-30 minutes for one layer; whether this is first (uncached) load is not stated; "
                  "device not stated; two rows have enumN=5", **common)
    add("ST", 271, "300MB", value="300", table="wired_memory", metric="model_size_as_written", unit="MB",
        unit_certainty="stated", **DEV_UNKNOWN, model="Qwen3-0.6B ('300MB 0.6 ext p4')", model_certainty="inferred",
        config="mode=ext; quant=p4", tool="not stated", lines="270-271",
        notes="label of the test model: '300MB 0.6 ext p4'; what the 300 MB covers (which sub-models) is not stated")

    # A9  model size vs wired memory (line 282)
    m = re.match(r"^modelSize=(?P<size>[\d,]+) : wiredMemory=(?P<wired>[\d,]+) :", raw_lines("ST")[281])
    for name, metric in (("size", "model_size"), ("wired", "wired_memory")):
        add("ST", 282, m[name], suffix=metric, table="wired_memory", metric=metric, unit="bytes",
            unit_certainty="inferred", **DEV_UNKNOWN, model="unknown", model_certainty="unknown",
            config="not stated", tool="not stated",
            notes="unit not written; bytes inferred from magnitude; model, device and tool not stated "
                  "(added 2025-08-29, a month after the rest of the file)")

    # Superseded lines of 2025-07-29 (history copy)
    add("STH", 259, "13", table="pressure_test", metric="instances_that_fit", unit="count", unit_certainty="stated",
        **DEV_UNKNOWN, model="Qwen3-0.6B (28 layers with head)", model_certainty="inferred",
        config="layers=28 + head; seq_len=127; test='EnumetaedShape Test'", tool=TOOL_PRESS, lines="256-259",
        notes="'S127. Fits 13 in memory.'; line was later replaced by the 'Memoery test' table; device not stated")
    add("STH", 260, "715", table="enumerated_shapes_compile_time", metric="compile_time", unit="ms",
        unit_certainty="inferred", **DEV_UNKNOWN, model="Qwen3-0.6B (28 layers with head)", model_certainty="inferred",
        config="layers=28 + head; seq_len=127; test='EnumetaedShape Test'", tool="not stated", lines="256-260",
        notes="'Compilation 715'; unit not written (ms inferred, weak); superseded line")


# ----------------------------------------------------------------------------
# speedTest2.md
# ----------------------------------------------------------------------------
def build_speedtest2() -> None:
    # B1  attention-mask implementations, single layer no head (lines 1-33)
    variants = {
        (6, 9): "original manual, without add-mask and softmax",
        (12, 15): "split to 16 heads (splitSize=1) at scaled-dot-product attention",
        (18, 21): "splitSize=2",
        (24, 27): "splitSize=4",
        (30, 33): "splitSize=8",
    }
    for (first, last), variant in variants.items():
        swapped = first == 6
        block("ST2", first, last, r"^(?P<shape>[SP]\d+), (?P<val>[\d.]+)$",
              lambda m, variant=variant: f"layers=1 (no head); attention={variant}; shape_label={m['shape']}",
              dict(table="attention_variants_single_layer", metric="prediction_latency", **MS, **DEV_UNKNOWN,
                   model="unknown (single layer, no head)", model_certainty="unknown", tool=TOOL_X,
                   notes=join_notes(
                       NOTE_MS,
                       "'P' = prefill; 'S' is not defined in the note (single-token/ext by elimination)",
                       "in this first block the 4000 values look swapped relative to the four later blocks "
                       "(S4000 44.13 / P4000 4.13 here vs P4000 ~110 / S4000 ~4 later): label ambiguity" if swapped else "",
                       "device and model not stated")),
              suffix=lambda m: m["shape"], header=f"1-3,{first - 1}")
    add("ST2", 36, "4000 splitSize=4 no head compiles on iphone", value="", table="layer_limit", metric="loads",
        outcome="ok", **IPHONE, model="unknown (single layer, no head)", model_certainty="unknown",
        config="layers=1 (no head); attention=splitSize=4; seq_len=4000", tool="not stated")
    add("ST2", 37, "6", table="attention_variants_single_layer", metric="prediction_latency", unit="s",
        unit_certainty="stated", **IPHONE, model="unknown (single layer, no head)", model_certainty="unknown",
        config="layers=1 (no head); attention=splitSize=4 (from line 36); shape_label=p4000",
        tool="not stated", notes="'p4000 takes around 6 second on oPhone' ('oPhone' as written = iPhone); approximate")

    # B2  4B layer-count limits (lines 40-55)
    def limit(line, shapes, head):
        text = raw_lines("ST2")[line - 1]
        desc = text.split(".")[0].strip() if "." in text else text
        layers = re.match(r"(\d+) layers?", text).group(1)
        attention = ("splitHeadSize=1" if "splitHeadSize=1" in text
                     else "original without softmax and mask add" if "without softmax" in text else "original")
        with_head = "with head" in text
        cfg = f"shapes={shapes}; layers={layers}{' + head' if with_head else ''}; attention={attention}"
        found = False
        for m in re.finditer(r"(?P<dev>Mac|iPhone): (?P<val>-?[\d.]+\d)", text):
            found = True
            dev = MAC if m["dev"] == "Mac" else IPHONE
            if m["val"] == "-14":
                add("ST2", line, m.group(0), suffix=m["dev"], value="", table="layer_limit", metric="loads",
                    outcome="load_error_-14", **dev, model="Qwen3-4B ('4B')", model_certainty="inferred",
                    config=cfg, tool="not stated", lines=f"{head},{line}",
                    notes="'-14' = Core ML load error code -14 (README: decoding key)")
            else:
                add("ST2", line, m["val"], suffix=m["dev"], table="layer_limit", metric="prediction_latency", **MS,
                    outcome="ok", **dev, model="Qwen3-4B ('4B')", model_certainty="inferred", config=cfg,
                    tool=TOOL_X, lines=f"{head},{line}",
                    notes=join_notes(NOTE_MS, "which enumerated shape was timed is not stated"))
        if "-14 on iphone" in text:
            found = True
            add("ST2", line, "-14 on iphone", suffix="iPhone", value="", table="layer_limit", metric="loads",
                outcome="load_error_-14", **IPHONE, model="Qwen3-4B ('4B')", model_certainty="inferred", config=cfg,
                tool="not stated", lines=f"{head},{line}", notes="'-14' = Core ML load error code -14")
        if not found:
            raise SystemExit(f"ST2:{line}: nothing parsed from {desc!r}")

    for line in range(41, 47):
        limit(line, "PE200", "40")
    for line in range(49, 52):
        limit(line, "PE1000", "40,48")
    for line in range(54, 56):
        limit(line, "PE2000", "40,53")
    for line in range(74, 80):
        limit(line, "E1000 with P64", "73")

    # B3  PE4000, 9 layers, iPhone (lines 57-66)
    cells = {
        59: ("1", "225k", "14.8", "11.1", "4388", "35", "3"),
        60: ("s1", "225k", "15.1", "17.5", "4108", "47.26", None),
        61: ("2", "170k", "13.6", "10 ", "4228", "35.3", None),
        62: ("4", "127k", "14.1", "10.5", "4600", "27.7", None),
        63: ("8", "75k", "14.3", "10.5", "4720", "26.6", "2"),
        64: ("original", "20k", "13.85", "10.86", None, "39.28", ">=6"),
    }
    base = dict(**IPHONE, model="Qwen3-4B (inferred: continues the '4B' block of line 40)", model_certainty="inferred")
    for line, (variant, uncached, p64, e64, p4000, e4000, memory) in cells.items():
        cfg = f"shapes=PE4000; layers=9; splitHeadSize={variant}"
        extra = "'s1' is not defined in the note (undecoded variant)" if variant == "s1" else ""
        add("ST2", line, uncached, suffix="unCached", table="uncached_first_load", metric="first_load_time",
            unit="ms", unit_certainty="inferred", config=cfg, tool="not stated", lines=f"57-58,{line}", **base,
            notes=join_notes("column 'unCached'; written with a 'k' suffix; ms inferred (225k s would be 62 h; "
                             "225 s matches the 11-166 s first loads in the April Xcode reports)", extra,
                             "line 66: 'original has only 3 shapes which changes unCahced'" if variant == "original" else ""))
        for name, raw in (("P64", p64), ("E64", e64), ("P4000", p4000), ("E4000", e4000)):
            if raw is None:
                continue
            add("ST2", line, raw, suffix=name, value=num(raw), table="attention_variants_pe4000_9l",
                metric="prediction_latency", **MS, config=f"{cfg}; shape={name}", tool=TOOL_X,
                lines=f"57-58,{line}", **base, notes=join_notes(NOTE_MS, extra))
        if memory is not None:
            add("ST2", line, memory, suffix="MemoryLoad",
                value=memory.lstrip(">="), outcome="lower_bound" if memory.startswith(">=") else "",
                table="pressure_test", metric="instances_that_fit", unit="count", unit_certainty="inferred",
                config=cfg, tool=TOOL_PRESS, lines=f"57-58,{line}", **base,
                notes="column 'Memory Load test'; read as number of instances that loaded (README D-pressure)")
    add("ST2", 65, "E4000 is not faster than original", value="", table="attention_variants_pe4000_9l",
        metric="qualitative_note", outcome="text", **MAC, model="Qwen3-4B (inferred)", model_certainty="inferred",
        config="shapes=PE4000; layers=9; attention=option2 ('options2')", tool="not stated", lines="57,65")
    add("ST2", 65, ">=6", suffix="MemoryLoad", value="6", outcome="lower_bound", table="pressure_test",
        metric="instances_that_fit", unit="count", unit_certainty="inferred", **MAC,
        model="Qwen3-4B (inferred)", model_certainty="inferred",
        config="shapes=PE4000; layers=9; attention=option2 ('options2')", tool=TOOL_PRESS, lines="57,65",
        notes="'options2 tested on mac ... Memory load test >=6.'")

    # B5  max prefill length with original attention (lines 82-88)
    block("ST2", 83, 88, r"^(?P<p>\d+), (?P<l>\d+)l, (?P<val>ok|no)$",
          lambda m: f"shapes=P{m['p']}; layers={m['l']}; attention=original",
          dict(table="prefill_length_limit", metric="loads", **DEV_UNKNOWN,
               model="Qwen3-4B (inferred from the surrounding 4B tests)", model_certainty="inferred",
               tool="not stated",
               notes="heading: 'Test to find out max P length with original. 10layers'; device not stated "
                     "(iPhone probable: the Mac loaded 18 layers, line 46)"),
          header="82", each=lambda m, row: row.update(value="", outcome="ok" if m["val"] == "ok" else "fail"))

    # B6  ext length ceilings (lines 91-96)
    block("ST2", 91, 96, r"^E(?P<e>\d+), (?P<l>\d+)l(?:ayer)?, (?P<val>ok|no)$",
          lambda m: f"shapes=E{m['e']}; layers={m['l']}",
          dict(table="sequence_ceiling", metric="loads", **DEV_UNKNOWN,
               model="Qwen3-4B (inferred from the surrounding 4B tests)", model_certainty="inferred",
               tool="not stated", notes="device not stated (iPhone probable, see line 82 block); no heading"),
          each=lambda m, row: row.update(value="", outcome="ok" if m["val"] == "ok" else "fail"))

    # B7  quantisation variants, 4B, 1 layer, Mac (lines 100-107)
    for line in range(101, 108):
        text = raw_lines("ST2")[line - 1]
        name, _, raw = text.partition(":")
        raw = raw.strip()
        common = dict(table="quantization_variants_4b_1layer", **MAC, model="Qwen3-4B ('4b'), 1 layer",
                      model_certainty="inferred", config=f"layers=1; quant={name}", lines=f"100,{line}")
        if raw == "":
            add("ST2", line, f"{name}:", value="", metric="prediction_latency", outcome="blank", **MS,
                tool=TOOL_X, notes="no value recorded", **common)
        elif raw == "-14":
            add("ST2", line, raw, value="", metric="loads", outcome="load_error_-14", tool="not stated",
                notes="'-14' = Core ML load error code -14; l4 = 4-bit linear quantization", **common)
        elif raw == "crash":
            add("ST2", line, raw, value="", metric="loads", outcome="crash", tool="not stated",
                notes="l4a8 = 4-bit linear weights + 8-bit activations (decoding inferred)", **common)
        else:
            add("ST2", line, raw, metric="prediction_latency", **MS, tool=TOOL_X,
                notes=join_notes(NOTE_MS, "heading 'w8a8, 4b, 1layer, mac'; shape/sequence length not stated"), **common)

    # B8  "Layer test" (lines 110-117)
    layer_cells = {
        113: ("10", "95,1", "12.7", "1164", "42.6"),
        114: ("6 w/H", "61.7", "12.2", "691", None),
        115: ("5", "45.7", "6.75", "572", "21.9"),
        116: ("2", "19.6", "3.33", "230", "9.23"),
        117: ("1", "10.4", "3.84", "118", "5.54"),
    }
    for line, (layers, p300, e300, p2000, e4000) in layer_cells.items():
        for name, raw in (("P300", p300), ("E300", e300), ("P2000", p2000), ("E4000", e4000)):
            if raw is None:
                continue
            decimal_comma = raw == "95,1"
            add("ST2", line, raw, suffix=name, value="95.1" if decimal_comma else num(raw),
                table="layer_count_scaling", metric="prediction_latency", **MS, **DEV_UNKNOWN,
                model="unknown (Qwen3-4B probable)", model_certainty="unknown",
                config=f"layers={layers.replace(' w/H', ' + head')}; shape={name}", tool=TOOL_X,
                lines=f"110-112,{line}",
                notes=join_notes(NOTE_MS, "'95,1' read as 95.1 (decimal comma; 95 and 1 would leave a column over)"
                                 if decimal_comma else "", "device and model not stated"))
    add("ST2", 114, "(E2000)", suffix="E4000", value="", table="layer_count_scaling", metric="prediction_latency",
        outcome="blank", **MS, **DEV_UNKNOWN, model="unknown (Qwen3-4B probable)", model_certainty="unknown",
        config="layers=6 + head; shape=E2000 instead of E4000", tool=TOOL_X, lines="110-112,114",
        notes="the cell holds only the text '(E2000)'; no value")

    # B9  E16000 prediction and load (lines 120-138)
    e16 = dict(**DEV_UNKNOWN, model="unknown (Qwen3-4B probable)", model_certainty="unknown")

    def pred_load(line, layers, attention, pred, load, head):
        cfg = f"shapes=E16000; layers={layers}; attention={attention}"
        add("ST2", line, pred, suffix="prediction", value="41.74" if pred == "41,74" else num(pred),
            table="attention_variants_e16000", metric="prediction_latency", **MS, config=cfg, tool=TOOL_X,
            lines=f"{head},{line}", **e16,
            notes=join_notes(NOTE_MS, "'41,74' read as 41.74 (decimal comma)" if pred == "41,74" else "",
                             "device and model not stated"))
        add("ST2", line, load, suffix="load", table="load_time", metric="load_time", unit="unknown",
            unit_certainty="unknown", config=cfg, tool="not stated", lines=f"{head},{line}", **e16,
            notes="label 'Load' (line 120) / 'cachedLoad' (line 132); unit not written (ms or s both conceivable; "
                  "the April Xcode reports show cached loads of 50-250 ms)")

    pred_load(120, 1, "original", "25.69", "19.07", "120")
    pred_load(121, 1, "splitSize=8", "42.78", "22.89", "120")
    pred_load(122, 1, "splitSize=4", "41,74", "22.59", "120")
    pred_load(123, 1, "splitSize=2", "39", "25", "120")
    pred_load(124, 1, "splitSize=1", "39", "23", "120")
    pred_load(127, 2, "original ('o')", "50", "28", "120,126")
    pred_load(128, 2, "splitSize=1", "77", "29", "120,126")
    pred_load(129, 2, "splitSize=8", "82", "27", "120,126")
    pred_load(133, 4, "stack", "96", "31", "131-132")
    pred_load(134, 8, "stack", "191.33", "49", "131-132")
    add("ST2", 135, "16 -14", value="", table="layer_limit", metric="loads", outcome="load_error_-14",
        config="shapes=E16000; layers=16; attention=stack", tool="not stated", lines="131-132,135", **e16,
        notes="'-14' = Core ML load error code -14; device not stated")
    for line in (137, 138):
        add("ST2", line, raw_lines("ST2")[line - 1].strip(), value="", table="unlabelled", metric="unknown",
            outcome="undecoded", **e16, config="unknown", tool="not stated",
            notes="two bare lines '27, 94' and '27, 93' with no label; could not be decoded")

    # B10 "stack" pressure counts (lines 141-155)
    press = dict(table="pressure_test", metric="instances_that_fit", unit="count", unit_certainty="inferred",
                 **DEV_UNKNOWN, model="unknown (Qwen3-4B probable)", model_certainty="unknown", tool=TOOL_PRESS)
    note = ("bare integer under the heading 'stack'; read as the number of model instances that loaded in the "
            "tester's pressure test (README D-pressure); device not stated (iPhone probable)")
    for line, cfg, raw in (
        (142, "layers=10; shapes='production'; attention=stack", "2"),
        (143, "layers=10; shapes=E8000,P300; attention=stack", "3"),
        (144, "layers=9; shapes=PE200/2000; attention=stack", "2"),
        (145, "layers=9; shapes=E2000 PE300; attention=stack", ">=4"),
        (146, "layers=10; shapes=PE64 E2000; attention=stack", ">=6"),
        (149, "layers=10; shapes=PE200/500; attention=stack", "3"),
        (150, "layers=10; shapes=PE200/500; attention=original ('o')", "3"),
        (151, "layers=10; shapes=PE200/500; attention=option2", "3"),
        (152, "layers=10; shapes=PE200/500; attention=splitSize=8", "3"),
        (153, "layers=10; shapes=PE200/500; attention=splitSize=8 (second line with the same label)", "1"),
    ):
        text = raw_lines("ST2")[line - 1]
        needle = ": " + raw
        remark = text.split(needle, 1)[1].lstrip(", ") if needle in text else ""
        add("ST2", line, needle, value=raw.lstrip(">="), outcome="lower_bound" if raw.startswith(">=") else "",
            config=cfg, lines=f"141,{line}" if line < 148 else f"141,148,{line}",
            notes=join_notes(note, f"author's remark: '{remark}'" if remark else ""), **press)
    add("ST2", 155, "26", table="unlabelled", metric="unknown", outcome="undecoded", **DEV_UNKNOWN,
        model="unknown", model_certainty="unknown", config="layers=1; attention=original ('o')", tool="not stated",
        notes="'1layer load o: 26': either a load time (cf. 'Load 19.07', line 120) or a pressure count "
              "(cf. '26' on line 159); ambiguous")

    # B11 wired memory (lines 158-184)
    wm = dict(table="wired_memory", metric="wired_memory", unit="bytes", unit_certainty="inferred",
              tool="not stated")
    note_b = "unit not written; bytes inferred from magnitude and the 'wiredmemory' label; how it was read is not stated"

    def wired3(line, label, wired, pressure, mac):
        cfg = f"description='{label}'"
        add("ST2", line, wired, suffix="wired", config=cfg, lines=f"158,{line}", **DEV_UNKNOWN,
            model="as written: " + label, model_certainty="unknown",
            notes=join_notes(note_b, "column 'wiredmemory' with no device (the other column is 'mac wiredMemory', "
                             "so probably iPhone)"), **wm)
        add("ST2", line, f", {pressure}", suffix="pressureN", value=pressure, table="pressure_test",
            metric="instances_that_fit", unit="count", unit_certainty="inferred", config=cfg, lines=f"158,{line}",
            **DEV_UNKNOWN, model="as written: " + label, model_certainty="unknown", tool=TOOL_PRESS,
            notes=join_notes("column 'pressureN'", "30 is the maximum of the tester's stepper, so 30 is a lower bound"
                             if pressure == "30" else ""),
            outcome="lower_bound" if pressure == "30" else "")
        if mac:
            add("ST2", line, mac, suffix="macWired", config=cfg, lines=f"158,{line}", **MAC,
                model="as written: " + label, model_certainty="unknown",
                notes=join_notes(note_b, "column 'mac wiredMemory'"), **wm)

    wired3(159, "3B 1L, no mask softmax", "133,226,496", "26", None)
    wired3(160, "..., o", "158,107,648", "30", "158,124,032")
    wired3(161, "1B full", "918,644,736", "4", "918,677,504")
    for line in range(163, 168):
        label, _, raw = raw_lines("ST2")[line - 1].rpartition(": ")
        add("ST2", line, raw, config=f"description='{label.rstrip(':')}'", lines=f"162,{line}", **MAC,
            model="unknown (continues the '3B 1L' rows?)", model_certainty="unknown",
            notes=join_notes(note_b, "column 'mac wiredMemory' (line 162)"), **wm)
    for line in range(170, 174):
        label, _, raw = raw_lines("ST2")[line - 1].rpartition(": ")
        add("ST2", line, raw, config=f"description='{label}'", **DEV_UNKNOWN, model="unknown",
            model_certainty="unknown", notes=join_notes(note_b, "group has no heading; model and device not stated"), **wm)
    for line, label in ((177, "stack 1l, PE64, E300"), (178, "stack 2l"), (180, "1l, PE64, E16000"),
                        (181, "2l, PE64, E16000"), (183, "1l, PE64, E4000, E16000"), (184, "19")):
        text = raw_lines("ST2")[line - 1]
        first, second = re.findall(r"\d{1,3}(?:,\d{3})+", text)
        for name, raw in (("a", first), ("b", second)):
            add("ST2", line, raw, suffix=name, config=f"description='{label}'; value_position={'first' if name == 'a' else 'second'}",
                lines=f"176,{line}" if line < 179 else str(line), **DEV_UNKNOWN,
                model="unknown (Qwen3-4B at 4 bits probable: ~50.7 MB per layer)", model_certainty="unknown",
                notes=join_notes(note_b, "two values per line; their meaning is not stated (the first scales with "
                                 "layer count, the second also grows with the largest enumerated ext length)",
                                 "'19' is read as 19 layers (961.8 MB / 19 = 50.6 MB)" if label == "19" else ""), **wm)
    add("ST2H", 171, "24,854,528", table="wired_memory", metric="wired_memory", unit="bytes",
        unit_certainty="inferred", **DEV_UNKNOWN, model="'toy'", model_certainty="unknown",
        config="description='toy / fixed shape'", tool="not stated", lines="170-171",
        notes="superseded line (present on 2025-08-09 only)")

    # B12 palettization group size (lines 187-198)
    block("ST2", 188, 196, r"^(?P<g>per tensor|\d+): (?P<val>\.\d+)$",
          lambda m: f"layers=1 (assumed); palettization_granularity={'per_tensor' if m['g'] == 'per tensor' else 'per_grouped_channel; group_size=' + m['g']}",
          dict(table="palettization_group_size", metric="prediction_latency", **MS, **DEV_UNKNOWN,
               model="unknown", model_certainty="unknown", tool=TOOL_X,
               notes=join_notes(NOTE_MS, "heading 'group channel'; bit width, model, layer count, shape and device "
                                "are not stated")),
          header="187")
    add("ST2", 198, "cluster_dim appears not supported on ane", value="", table="palettization_group_size",
        metric="runs_on_ane", outcome="not_on_ane", **DEV_UNKNOWN, model="unknown", model_certainty="unknown",
        config="palettization with cluster_dim > 1 (vector palettization)", tool="not stated",
        notes="author's observation; no number")


# ----------------------------------------------------------------------------
# speedTestP.md
# ----------------------------------------------------------------------------
def build_speedtestp() -> None:
    base = dict(**DEV_UNKNOWN, model="unknown (Qwen3-4B probable)", model_certainty="unknown")
    note2 = ("second value on the line has no label; by analogy with 'Prediction x, Load y' "
             "(speedTest2.md:120, two days earlier) it is probably a load time; unit unknown")

    def two(line, variant, head, table="attention_variants_p2000_1l", shape="layers=1; shapes=P2000"):
        text = raw_lines("STP")[line - 1]
        body = text.split(":", 1)[1]
        body = body.split(";")[0]
        values = [re.sub(r":.*$", "", v).strip() for v in body.split(",") if v.strip()]
        cfg = f"{shape}; attention={variant}"
        add("STP", line, values[0], suffix="a", table=table, metric="prediction_latency", **MS, config=cfg,
            tool=TOOL_X, lines=f"{head},{line}", **base,
            notes=join_notes(NOTE_MS, "heading 'attention mask n, n+1. 1l, P2000'; device and model not stated"))
        if len(values) > 1 and num(values[1]):
            add("STP", line, values[1], suffix="b", table="load_time", metric="unlabelled_second_value",
                unit="unknown", unit_certainty="unknown", config=cfg, tool="not stated", lines=f"{head},{line}",
                **base, notes=note2)

    two(3, "stack", "1")
    two(4, "split=8", "1")
    two(5, "split=1", "1")
    two(6, "split=2", "1")
    two(7, "split=4", "1")
    two(9, "split=1 with fused scaled-dot-product attention", "1")
    two(10, "split=8 with fused scaled-dot-product attention", "1")
    two(11, "option2", "1")
    two(14, "split1", "13", table="attention_variants_e64_4l", shape="layers=4; shapes=E64")
    two(15, "stack", "13", table="attention_variants_e64_4l", shape="layers=4; shapes=E64")
    two(18, "splitSize1, no state", "1,17")
    two(19, "splitSize1, '...a8' (8-bit activations, decoding inferred)", "1,17")
    two(20, "splitSize1, 'a16 indexgame' (undecoded)", "1,17")
    two(21, "splitSize1, '...l2'", "1,17",
        shape="layers=2 (inferred: '...l2' doubles the time and the memory of the 1-layer rows); shapes=P2000")
    two(22, "splitSize1, '...a8' after '...l2' (8-bit activations, decoding inferred)", "1,17",
        shape="layers=2 (inferred, continues '...l2'); shapes=P2000")
    add("STP", 24, "59", suffix="a", table="attention_variants_p2000_1l", metric="prediction_latency", **MS,
        config="layers=1; shapes=two shapes ('l1 two shapes')", tool=TOOL_X, lines="1,24", **base,
        notes=join_notes(NOTE_MS, "'l1 two shapes' read as 1 layer with two enumerated shapes"))
    add("STP", 22, "more", suffix="memory", value="", table="wired_memory", metric="wired_memory",
        outcome="text", unit="bytes", unit_certainty="inferred", config="splitSize1, '...a8' after '...l2'",
        tool="not stated", lines="17,22", **base, notes="the note records only the word 'more'")
    for line, label in ((21, "splitSize1 '...l2'"), (24, "'l1 two shapes'"), (25, "'l2'")):
        text = raw_lines("STP")[line - 1]
        first, second = re.findall(r"\d{1,3}(?:,\d{3})+", text)
        for name, raw in (("m1", first), ("m2", second)):
            add("STP", line, raw, suffix=name, table="wired_memory", metric="wired_memory", unit="bytes",
                unit_certainty="inferred", config=f"description={label}; value_position={'first' if name == 'm1' else 'second'}",
                tool="not stated", **base,
                notes="unit not written (bytes inferred from magnitude); two values per line, meaning of the pair "
                      "not stated (cf. speedTest2.md:176-184)")


# ----------------------------------------------------------------------------
# perplexity.md (+ superseded version)
# ----------------------------------------------------------------------------
def build_perplexity_notes() -> None:
    rows = [
        # (median line, mean line, config label, runtime label, runtime certainty, header lines, note)
        (4, 5, "0.6B torch (unquantised Qwen3-0.6B)", "PyTorch (stated: 'torch')", "3",
         "values carry the labels 'median' and 'ave'"),
        (10, 11, "P4G32, Head P3, Emb P4 post", "not labelled", "7-9",
         "runtime not labelled (PyTorch or Swift unknown); first value read as median, second as mean by analogy with lines 4-5"),
        (17, 18, "P4G32, Head P3, Emb P6 post", "Swift / Core ML runtime (stated: 'Swift')", "13-16",
         "identical to the machine-recorded notebook output NB-8b35081 (94 conversations, 6 of 100 dropped)"),
        (24, 25, "P4G32, Head P3, Emb P6 post", "PyTorch (stated: 'In Pytorch')", "20-23", ""),
        (29, 30, "0.6B-P4G32-H4-E4G32", "PyTorch (stated: 'Torch')", "27-28",
         "identical to the notebook output stored at commit 94900a8"),
        (32, 33, "0.6B-P4G32-H4-E4G32", "Swift / Core ML runtime (stated: 'Swift')", "27,31", ""),
        (36, 37, "0.6B-P4G32-H4G32-E4G32", "not labelled (PyTorch 'nemodel' per notebook)", "35",
         "identical to the machine-recorded notebook output NB-ec4eae1 (mode 'nemodel' = PyTorch re-implementation)"),
        (40, 41, "0.6-P8", "PyTorch (stated: 'Torch')", "39",
         "identical to the machine-recorded notebook output NB-16640e0"),
    ]
    for med, mean, label, runtime, head, note in rows:
        for line, metric in ((med, "perplexity_median_over_conversations"), (mean, "perplexity_mean_over_conversations")):
            text = raw_lines("PPL")[line - 1]
            raw = re.search(r"\d+\.\d+", text).group(0)
            add("PPL", line, raw, table="perplexity_notes", metric=metric, unit="perplexity (dimensionless)",
                unit_certainty="stated",
                device="n/a (PyTorch on the development Mac)" if "PyTorch" in runtime else
                       ("Mac (inferred: `swift test`)" if "Swift" in runtime else "unknown"),
                device_certainty="inferred" if "Swift" in runtime or "PyTorch" in runtime else "unknown",
                model="Qwen3-0.6B", model_certainty="stated" if "0.6" in label else "inferred",
                config=f"variant={label}; runtime={runtime}; dataset=neuralmagic/LLM_compression_calibration; max_samples=100",
                tool="perplexity_evaluator.py", lines=f"1,{head},{line}",
                notes=join_notes("heading 'neural magic 100' (line 1)", note,
                                 "README P1-P4: chat-template perplexity per conversation, number of conversations "
                                 "actually scored not recorded, evaluation set = calibration set"))
    for line, label, model in ((5, "Full Conversation Perplexity (mean)", "0.6B torch"),
                               (8, "Median Full Perplexity", "0.6B torch"),
                               (26, "Full Conversation Perplexity (mean)", "1.7B"),
                               (29, "Median Full Perplexity", "1.7B")):
        raw = re.search(r"\d+\.\d+", raw_lines("PPLH")[line - 1]).group(0)
        add("PPLH", line, raw, table="perplexity_superseded", metric=label, unit="perplexity (dimensionless)",
            unit_certainty="stated", device="n/a (PyTorch)", device_certainty="inferred",
            model="Qwen3-" + model.split()[0], model_certainty="inferred",
            config="dataset=OpenAssistant conversations; 50 conversations; 2000-character limit; 31/50 truncated",
            tool="earlier evaluation script (not in the repository)", lines=f"{1 if model.startswith('0.6') else 23}-{line}",
            notes="SUPERSEDED: earlier method (plain 'User:/Assistant:' text, character truncation); deleted from "
                  "the note on 2025-08-30; do not compare with the later rows")


# ----------------------------------------------------------------------------
# speeddata.md
# ----------------------------------------------------------------------------
def build_speeddata() -> None:
    common = dict(table="e2e_speeddata", device="iMac (as written: 'Imac')", device_certainty="stated",
                  tool="Vector Space app (inferred: same TTFT / TPS wording as the app UI)")
    cfg = "prompt='Tell me a joke' (line 3); context=short prompt; quant=not stated"
    add("SD", 1, "67.75", table="unlabelled", metric="unknown", outcome="undecoded", **DEV_UNKNOWN,
        model="unknown", model_certainty="unknown", config="'10 tokens: 67.75'", tool="not stated",
        notes="first line of the file, above the device/model headings; probably ms per 10 tokens "
              "(cf. '84.25ms/10Tokens' on line 8), i.e. ~148 tokens/s, but model, device and unit are not stated")
    text = raw_lines("SD")
    add("SD", 7, "0.06", suffix="ttft", metric="ttft", unit="s", unit_certainty="inferred", model="0.6B (Qwen3-0.6B inferred)",
        model_certainty="inferred", config=cfg + "; runtime=MLX", lines="3-7", **common,
        notes="written '0.06TTFT'; seconds inferred from the app UI ('TTFT: 0.06s'); MLX backend uses its own clock (README M3)")
    add("SD", 7, "60.3", suffix="tps", metric="tokens_per_second", unit="tokens/s", unit_certainty="stated",
        model="0.6B (Qwen3-0.6B inferred)", model_certainty="inferred", config=cfg + "; runtime=MLX", lines="3-7",
        **common, notes="written '60.3TPS'; MLX-reported rate (README M3)")
    add("SD", 8, "0.06", suffix="ttft", metric="ttft", unit="s", unit_certainty="inferred", model="0.6B (Qwen3-0.6B inferred)",
        model_certainty="inferred", config=cfg + "; runtime=VectorSpace (ANE)", lines="3-8", **common,
        notes="second field of 'Vector Space 0.06 84.25ms/10Tokens -> 120 TPS'; read as TTFT in seconds by analogy with line 7")
    add("SD", 8, "84.25", suffix="ms_per_10_tokens", metric="time_per_10_tokens", unit="ms", unit_certainty="stated",
        model="0.6B (Qwen3-0.6B inferred)", model_certainty="inferred", config=cfg + "; runtime=VectorSpace (ANE)",
        lines="3-8", **common, notes="'84.25ms/10Tokens' = 118.7 tokens/s; the author rounds to '120 TPS'")
    add("SD", 8, "120", suffix="tps", metric="tokens_per_second", unit="tokens/s", unit_certainty="stated",
        model="0.6B (Qwen3-0.6B inferred)", model_certainty="inferred", config=cfg + "; runtime=VectorSpace (ANE)",
        lines="3-8", **common, notes="author's own conversion '-> 120 TPS' of 84.25 ms per 10 tokens (exactly 118.7)")
    conflict = ("CONFLICT: the screenshot 'mac 4B VS.png' shows 26.5 t/s / 0.09 s for the same nominal case; "
                "79.72 TPS for 4B is also implausible next to MLX 0.6B at 60.3 TPS on the same machine")
    add("SD", 12, "0.28", suffix="ttft", metric="ttft", unit="s", unit_certainty="inferred", model="4B (as written)",
        model_certainty="stated", config=cfg + "; runtime=VectorSpace (ANE)", lines="3-5,10-12", **common,
        notes=join_notes("second field of 'Vector Space 0.28 79.72TPS'", conflict))
    add("SD", 12, "79.72", suffix="tps", metric="tokens_per_second", unit="tokens/s", unit_certainty="stated",
        model="4B (as written)", model_certainty="stated", config=cfg + "; runtime=VectorSpace (ANE)",
        lines="3-5,10-12", **common, notes=conflict)
    add("SD", 13, "0.18", suffix="ttft", metric="ttft", unit="s", unit_certainty="inferred", model="4B (as written)",
        model_certainty="stated", config=cfg + "; runtime=MLX", lines="3-5,10-13", **common,
        notes="CONFLICT with screenshot 'mac 4B MLX.png' (0.22 s)")
    add("SD", 13, "59.64", suffix="tps", metric="tokens_per_second", unit="tokens/s", unit_certainty="stated",
        model="4B (as written)", model_certainty="stated", config=cfg + "; runtime=MLX", lines="3-5,10-13", **common,
        notes="CONFLICT with screenshot 'mac 4B MLX.png' (36.0 t/s); nearly equal to the 0.6B MLX figure (60.3)")
    del text


# ----------------------------------------------------------------------------
# Screenshots (the only values typed by hand: read off the images)
# ----------------------------------------------------------------------------
SCREENSHOTS = [
    # file in data/screenshots, original file name, device (from file name), model, runtime, ttft, tps, exif date
    ("mac-0.6B-VS.png", "Speed UI/mac 0.6B VS.png", "Mac", "0.6B", "VectorSpace (ANE)", "0.05", "127.2", ""),
    ("mac-0.6B-MLX.png", "Speed UI/mac 0.6B MLX.png", "Mac", "0.6B", "MLX", "0.06", "55.0", ""),
    ("mac-4B-VS.png", "Speed UI/mac 4B VS.png", "Mac", "4B", "VectorSpace (ANE)", "0.09", "26.5", ""),
    ("mac-4B-MLX.png", "Speed UI/mac 4B MLX.png", "Mac", "4B", "MLX", "0.22", "36.0", ""),
    ("iPhone14-0.6B-MLX.png", "Speed UI/iPhone14 0.6B MLX.PNG", "iPhone14", "0.6B", "MLX", "0.10", "63.5", "2025-10-28"),
    ("iPhone14-4B-MLX.png", "Speed UI/iPhone14 4B MLX.PNG", "iPhone14", "4B", "MLX", "0.53", "18.7", "2025-10-28"),
    ("iPhone16-0.6B-MLX.png", "Speed UI/iPhone16 0.6B MLX.PNG", "iPhone16", "0.6B", "MLX", "0.06", "130.2", "2025-10-28"),
    ("iPhone16-4B-MLX.png", "Speed UI/iPhone16 4B MLX.PNG", "iPhone16", "4B", "MLX", "0.41", "19.3", "2025-10-28"),
]


def build_screenshots() -> None:
    for name, original, device, model, runtime, ttft, tps, exif in SCREENSHOTS:
        stem = name.rsplit(".", 1)[0]
        vs = runtime.startswith("VectorSpace")
        for metric, value, unit, label in (("ttft", ttft, "s", f"TTFT: {ttft}s"), ("tokens_per_second", tps, "tokens/s", f"{tps} t/s")):
            row = {field: "" for field in FIELDS}
            row.update(
                id=f"SHOT-{stem}-{'ttft' if metric == 'ttft' else 'tps'}",
                table="e2e_screenshot", metric=metric, value=value, value_raw=label, unit=unit,
                unit_certainty="stated",
                device=f"{device} (from file name only)", device_certainty="inferred",
                model=f"{model} (from file name only; Qwen3 inferred)", model_certainty="inferred",
                config=f"prompt='Tell me a joke.'; context=short prompt; runtime={runtime} (from file name only); quant=not stated",
                tool="Vector Space app chat UI", strength="screenshot",
                source_file=f"VectorSpaceAppScreenshots/{original}", source_lines="image",
                raw_copy=f"data/screenshots/{name}", commit="1d93da4",
                commit_date=exif if exif else "undated (archived 2026-08-29)",
                notes=join_notes(
                    "device, model and backend appear ONLY in the file name; the image shows just the prompt, the "
                    "reply and 'TTFT: x s  y t/s'",
                    f"screenshot EXIF date {exif}" if exif else "no capture date in the image metadata; repository "
                    "commit date is an archival snapshot, not the measurement date",
                    "README M1/M2: VectorSpace TTFT = VSTimer.secondsToSecondToken; whether the skip-first-10-tokens "
                    "rule (added 2025-11-10) applied is unknown" if vs else
                    "README M3: MLX backend TTFT and t/s come from a different clock/definition than the VectorSpace backend",
                    "single run"),
            )
            ROWS.append(row)


# ----------------------------------------------------------------------------
# Converter comment (sequence ceilings) -- from data/raw/excerpts.md
# ----------------------------------------------------------------------------
def build_converter_comment() -> None:
    with open(os.path.join(RAW, "excerpts.md"), encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    start = lines.index("## converter-seqlen-comment")

    def find(original_line: int) -> tuple[int, str]:
        prefix = f"L{original_line}: "
        for offset, text in enumerate(lines[start:start + 20]):
            if text.startswith(prefix):
                return start + offset + 1, text[len(prefix):]
        raise SystemExit(f"excerpt line L{original_line} not found")

    def conv(original_line, raw, suffix, **fields):
        excerpt_line, text = find(original_line)
        if raw not in text:
            raise SystemExit(f"converter.py:{original_line}: {raw!r} not in {text!r}")
        row = {field: "" for field in FIELDS}
        row.update(
            id=f"CONV-{original_line:03d}-{suffix}", value_raw=raw, strength="hand-recorded (code comment)",
            source_file="AneFactory/converter.py", source_lines=str(original_line),
            raw_copy=f"data/raw/excerpts.md:{excerpt_line}", commit="9dfa439", commit_date="2025-07-06",
            tool="not stated", model="not stated", model_certainty="unknown",
        )
        row.update(fields)
        ROWS.append(row)

    mac = dict(device="Mac (as written: 'For Mac')", device_certainty="stated")
    ip = dict(device="iPhone 14 (as written)", device_certainty="stated")
    conv(13, "16000 Ok", "ok", table="sequence_ceiling", metric="runs_on_ane", outcome="ok", value="16000",
         unit="tokens", unit_certainty="inferred", config="seq_len=16000", **mac,
         notes="comment predates 2025-07-06 (also in the July snapshot vscoreml/converter.py:13)")
    conv(13, "16834 not OK", "fail", table="sequence_ceiling", metric="runs_on_ane", outcome="fail", value="16834",
         unit="tokens", unit_certainty="inferred", config="seq_len=16834 AS WRITTEN", **mac,
         notes="'16834' is probably a transposition of 16384 (2^14); the note never writes 16384. Quote only "
               "'16000 worked; a slightly larger value did not'")
    for index, shapes in enumerate(("[64, 2048]", "[64, 1024, 4000, 16000]", "[64, 256, 1024, 2048, 8000, 16000]",
                                    "[64, 256, 512, 1024, 2048, 4000, 8000, 16000]"), 1):
        conv(14, shapes, f"shapes{index}", table="sequence_ceiling", metric="enumerated_shape_set_loads",
             outcome="ok", value=str(shapes.count(",") + 1), unit="shapes", unit_certainty="inferred",
             config=f"enumerated_seq_lens={shapes}", **mac, notes="'shape tested that are ok'")
    conv(15, "the more options it provide, the longer the initial load takes", "note",
         table="enumerated_shapes_compile_time", metric="qualitative_note", outcome="text", config="", **mac,
         notes="'but TODO: further testing is needed'")
    conv(18, "between 10000 and 12000", "ceiling", table="sequence_ceiling", metric="max_sequence_length_bracket",
         outcome="bracket", value="10000-12000", unit="tokens", unit_certainty="inferred", config="", **ip,
         notes="CONFLICT with the two other iPhone ceilings: 15000 ok / 17000 fail (speedTest.md:12-13) and "
               "E16000 ok / E18000 fail for 1 layer (speedTest2.md:91-92, device not stated)")
    conv(18, "In crease in uncached load with seqLen length is linear", "note",
         table="uncached_first_load", metric="qualitative_note", outcome="text", config="", **ip,
         notes="no numbers recorded")


# ----------------------------------------------------------------------------
# Notebook history (machine-recorded perplexities)
# ----------------------------------------------------------------------------
def build_notebook() -> None:
    path = os.path.join(RAW, "AneFactory", "perplexity.ipynb.outputs.md")
    with open(path, encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    commit_start = {}
    for index, text in enumerate(lines):
        m = re.match(r"^## commit `([0-9a-f]{7})` \((\d{4}-\d{2}-\d{2})", text)
        if m:
            commit_start[m[1]] = (index, m[2])
    order = sorted(commit_start.items(), key=lambda item: item[1][0])

    def find(commit: str, needle: str) -> int:
        start = commit_start[commit][0]
        following = [s for _c, (s, _d) in order if s > start]
        end = following[0] if following else len(lines)
        hits = [i + 1 for i in range(start, end) if lines[i].strip() == needle]
        if len(hits) != 1:
            raise SystemExit(f"notebook {commit}: expected exactly one line {needle!r}, found {len(hits)}")
        return hits[0]

    def nb(commit, needle, suffix, metric, variant, runtime, n, note):
        line = find(commit, needle)
        row = {field: "" for field in FIELDS}
        row.update(
            id=f"NB-{commit}-{suffix}", table="perplexity_notebook", metric=metric, value=needle, value_raw=needle,
            unit="perplexity (dimensionless)", unit_certainty="stated",
            device="Mac (inferred: `swift test`, target arm64e-apple-macos in the log)" if "Swift" in runtime
            else "n/a (PyTorch on the development Mac)",
            device_certainty="inferred", model="Qwen3-0.6B", model_certainty="stated",
            config=f"variant={variant}; runtime={runtime}; dataset=neuralmagic/LLM_compression_calibration; "
                   f"max_samples=100; conversations_scored={n}",
            tool="perplexity.ipynb + perplexity_evaluator.py", strength="machine-recorded",
            source_file="AneFactory/perplexity.ipynb", source_lines=f"commit {commit}, np.median/np.average cell",
            raw_copy=f"data/raw/AneFactory/perplexity.ipynb.outputs.md:{line}", commit=commit,
            commit_date=commit_start[commit][1], notes=note,
        )
        ROWS.append(row)

    med, mean = "perplexity_median_over_conversations", "perplexity_mean_over_conversations"
    paired = ("paired run: the SAME 94 conversations were scored by both runtimes (100 requested; 5 dropped after a "
              "60 s Swift-test timeout left stale logits, 1 skipped as too long; conversation lengths 80-1021 tokens, "
              "so the longest conversations are missing); see tidy/perplexity_swift_run_log.csv")
    nb("8b35081", "5.243567228317261", "torch-median", med, "unquantised Qwen3-0.6B (transformers Qwen3ForCausalLM)",
       "PyTorch", "94", paired)
    nb("8b35081", "9.282349128672417", "torch-mean", mean, "unquantised Qwen3-0.6B (transformers Qwen3ForCausalLM)",
       "PyTorch", "94", paired)
    swift_note = join_notes(paired, "model directory of the Swift test at that date: '0.6B-P4-G32-headP3' with "
                            "context windows [64, 300, 2000], 1 decoder chunk (VectorSpace test files, commit 7410260); "
                            "the note labels this run 'P4G32 / Head P3 / Emb P6 post / Swift' (perplexity.md:13-18)")
    nb("8b35081", "6.364227294921875", "swift-median", med, "P4G32, Head P3, Emb P6 post (label from perplexity.md:13-15)",
       "Swift / Core ML runtime", "94", swift_note)
    nb("8b35081", "12.382327155863985", "swift-mean", mean, "P4G32, Head P3, Emb P6 post (label from perplexity.md:13-15)",
       "Swift / Core ML runtime", "94", swift_note)
    stale = ("output stored in the notebook at this commit, but the cell's execution counter is None and its source "
             "had been edited (modes=['swift'] while printing results['nemodel']), so the notebook alone does not "
             "identify the configuration; perplexity.md:27-30 labels the same two numbers '0.6B-P4G32-H4-E4G32 Torch'")
    nb("94900a8", "5.5485310554504395", "median", med, "0.6B-P4G32-H4-E4G32 (label from perplexity.md:27-28)",
       "PyTorch (label from perplexity.md)", "not recorded", stale)
    nb("94900a8", "9.803707110881806", "mean", mean, "0.6B-P4G32-H4-E4G32 (label from perplexity.md:27-28)",
       "PyTorch (label from perplexity.md)", "not recorded", stale)
    g32 = ("cell outputs with consecutive execution counters 2-4; the loader printed the model directory "
           "'0.6B-P4G32-H4G32-E4G32'; evaluator mode 'nemodel' = PyTorch re-implementation of the converted graph, "
           "max_length=1980; identical values were reproduced in commit 1d5be90 (2025-09-07)")
    nb("ec4eae1", "5.484589099884033", "median", med, "0.6B-P4G32-H4G32-E4G32", "PyTorch ('nemodel' mode)", "not recorded", g32)
    nb("ec4eae1", "9.802096053807423", "mean", mean, "0.6B-P4G32-H4G32-E4G32", "PyTorch ('nemodel' mode)", "not recorded", g32)
    p8 = ("cell outputs with consecutive execution counters 3-5; the loader printed the model directory '0.6B-P8'; "
          "evaluator mode 'nemodel', max_length=1980")
    nb("16640e0", "5.086905479431152", "median", med, "0.6B-P8", "PyTorch ('nemodel' mode)", "not recorded", p8)
    nb("16640e0", "8.914860647134107", "mean", mean, "0.6B-P8", "PyTorch ('nemodel' mode)", "not recorded", p8)


# ----------------------------------------------------------------------------
# Xcode Core ML performance reports (machine-recorded, April 2025)
# ----------------------------------------------------------------------------
XR_LAYERS = {"4Layer2048Cache1.mlperf": "4", "8Layer2048Cache1.mlperf": "8", "catCache256.mlperf": "4"}


def build_xcode_reports() -> None:
    path = os.path.join(DATA, "perf-reports", "summary.csv")
    with open(path, encoding="utf-8") as handle:
        reports = list(csv.DictReader(handle))
    metrics = [
        # (summary.csv column, metric, unit, what it is)
        ("predict_steady_median_s", "prediction_latency_steady_median", "s",
         "median of the prediction samples excluding the first prediction of each of the 3 iterations"),
        ("predict_median_all_s", "prediction_latency_median_all_samples", "s", "median of all recorded prediction samples"),
        ("predict_first_s", "prediction_latency_first_sample", "s", "first recorded prediction sample"),
        ("predict_n", "prediction_sample_count", "count", "number of prediction samples in the report (120 = complete run)"),
        ("load_iter_first_min_s", "first_load_of_iteration_min", "s",
         "fastest of the first loads of each iteration (first load after a fresh compile; README X2)"),
        ("load_iter_first_max_s", "first_load_of_iteration_max", "s", "slowest of the first loads of each iteration"),
        ("load_iter_other_min_s", "repeat_load_min", "s", "fastest of the 2nd/3rd loads of each iteration"),
        ("load_iter_other_max_s", "repeat_load_max", "s", "slowest of the 2nd/3rd loads of each iteration"),
        ("compile_min_s", "compile_min", "s", "fastest .mlpackage -> .mlmodelc compile sample"),
        ("compile_max_s", "compile_max", "s", "slowest .mlpackage -> .mlmodelc compile sample"),
        ("model_size_bytes", "model_size", "bytes", "model size recorded in the report"),
        ("ops_with_device_usage", "ops_with_device_usage", "count", "operations for which the report lists a device"),
        ("ops_preferred_neural_engine", "ops_preferred_neural_engine", "count",
         "operations whose preferred device is the Neural Engine (planner assignment, not a measured execution trace)"),
        ("ops_preferred_cpu", "ops_preferred_cpu", "count", "operations whose preferred device is the CPU"),
    ]
    for rep in reports:
        name = rep["report"]
        slug = name.replace(".mlperf", "").replace("/", "-")
        if name in XR_LAYERS:
            layers = XR_LAYERS[name]
        else:
            layers = "4" if name.startswith("iphone4Layer") else "16"
        gz = f"data/perf-reports/{name}/report.json.gz"
        if not os.path.exists(os.path.join(DATA, "perf-reports", name, "report.json.gz")):
            raise SystemExit(f"missing {gz}")
        for column, metric, unit, what in metrics:
            value = rep[column]
            if value == "":
                continue
            row = {field: "" for field in FIELDS}
            row.update(
                id=f"XR-{slug}-{metric}", table="xcode_report", metric=metric, value=value, value_raw=value,
                unit=unit, unit_certainty="inferred" if unit == "s" else "stated",
                device=f"{rep['device_model']}, {rep['os']}", device_certainty="stated",
                model="not named in the report (Llama-3.2-1B-like fp16 stack inferred: hidden 2048, 16 layers, KV width 512)",
                model_certainty="inferred",
                config=f"layers={layers} (from directory name and model size); inputs={rep['inputs']}; "
                       f"states={rep['states'] or 'none'}; compute_units={rep['compute_unit_decoded']} "
                       f"(raw {rep['compute_unit_raw']}); precision={rep['storage_precision']}; "
                       f"coremltools={rep['coremltools_version']}; run={rep['cfg_iterations']} iterations x "
                       f"{rep['cfg_load_count']} loads x {rep['cfg_prediction_count']} predictions",
                tool="Xcode Core ML performance report", strength="machine-recorded",
                source_file=f"AneFactory/unCached/{name}/report.json", source_lines=f"summary.csv column {column}",
                raw_copy=gz, commit="9dfa439", commit_date=rep["compile_start_utc"][:10],
                notes=join_notes(
                    what,
                    "unit: the JSON has no unit field; seconds inferred (README X1)" if unit == "s" else "",
                    "commit_date column holds the measurement date recorded in the report (UTC); the files were "
                    "committed on 2025-07-06",
                    "incomplete run: fewer than 120 prediction samples" if rep["predict_n"] != "120" else "",
                    "regenerate with scripts/summarize_perf_reports.py; every sample is in perf-reports/samples.csv"),
            )
            ROWS.append(row)


# ----------------------------------------------------------------------------
# Per-conversation log of the paired Swift/PyTorch perplexity run (own schema)
# ----------------------------------------------------------------------------
SWIFT_LOG_FIELDS = [
    "id", "conversation_index", "swift_test", "scored_in_pair", "exclusion_reason", "tokens",
    "swift_logit_rows", "secondsToSecondToken_raw", "swift_test_duration_s_raw", "generation_ended_with",
    "raw_copy", "notes",
]


def build_swift_run_log() -> list[dict]:
    rel = "AneFactory/perplexity.ipynb.outputs.md"
    with open(os.path.join(RAW, rel), encoding="utf-8") as handle:
        lines = handle.read().split("\n")
    start = next(i for i, text in enumerate(lines) if text.startswith("## commit `8b35081`"))
    end = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("## commit `"))
    cell4 = next(i for i in range(start, end) if lines[i].startswith("### cell 4"))
    begins = [i for i in range(start, cell4) if lines[i].startswith("Message saved successfully")]
    records = []
    for index, first in enumerate(begins):
        last = (begins[index + 1] if index + 1 < len(begins) else cell4) - 1
        while not lines[last].strip() or lines[last].strip() == "```":
            last -= 1
        chunk = lines[first:last + 1]
        text = "\n".join(chunk)
        timeout = "Swift test timed out" in text
        swift = re.search(r"^swift size: torch\.Size\(\[1, (\d+), \d+\]\)", text, re.M)
        python = re.search(r"^python size: torch\.Size\(\[1, (\d+), \d+\]\)", text, re.M)
        ttft = re.search(r"secondsToSecondToken Optional\(([\d.]+)\)", text)
        duration = re.search(r"Test jsonMessageTest\(\) passed after ([\d.]+) seconds", text)
        error = re.search(r"^Error processing conversation (\d+): (.*)$", text, re.M)
        if error and int(error.group(1)) != index:
            raise SystemExit(f"swift log: conversation index mismatch at record {index}")
        if error:
            scored, reason = "no", "Swift test timed out (60 s); stale logits of a previous run had a different length"
        elif python is None:
            scored, reason = "no", "Swift test timed out (60 s); conversation skipped as longer than max_length"
        else:
            scored, reason = "yes", ""
        if scored == "yes" and (timeout or swift.group(1) != python.group(1) or not ttft):
            raise SystemExit(f"swift log: inconsistent record {index}")
        records.append({
            "id": f"SWIFTRUN-{index:03d}",
            "conversation_index": str(index),
            "swift_test": "timeout" if timeout else "passed",
            "scored_in_pair": scored,
            "exclusion_reason": reason,
            "tokens": python.group(1) if python else "",
            "swift_logit_rows": swift.group(1) if swift else "",
            "secondsToSecondToken_raw": ttft.group(1) if ttft else "",
            "swift_test_duration_s_raw": duration.group(1) if duration else "",
            "generation_ended_with": "predictionMaxLengthExceeded" if "predictionMaxLengthExceeded" in text else "",
            "raw_copy": f"data/raw/{rel}:{first + 1}-{last + 1}",
            "notes": "NOT performance data: debug build, the test dumps all logits to JSON; kept only to document "
                     "which conversations entered the paired perplexity",
        })
    if len(records) != 100:
        raise SystemExit(f"swift log: expected 100 conversations, found {len(records)}")
    return records


# ----------------------------------------------------------------------------
def verify() -> None:
    """Second pass: every id unique; every note-file value really on its cited line."""
    seen = set()
    for row in ROWS:
        if row["id"] in seen:
            raise SystemExit(f"duplicate id {row['id']}")
        seen.add(row["id"])
        if row["table"] not in TABLE_FILE:
            raise SystemExit(f"{row['id']}: unknown table {row['table']}")
        for field in ("unit_certainty", "device_certainty"):
            if row[field] not in ("stated", "inferred", "unknown", ""):
                raise SystemExit(f"{row['id']}: bad {field} {row[field]!r}")
        copy = row["raw_copy"]
        if copy.startswith("data/raw/") and ":" in copy:
            rel, _, where = copy[len("data/raw/"):].rpartition(":")
            last = int(re.split(r"[,-]", where)[-1])
            with open(os.path.join(RAW, rel), encoding="utf-8") as handle:
                text = handle.read().split("\n")[last - 1]
            if row["value_raw"] not in text:
                raise SystemExit(f"{row['id']}: {row['value_raw']!r} not on {copy}")
        elif copy.startswith("data/perf-reports/"):
            if not os.path.exists(os.path.join(DATA, copy[len("data/"):])):
                raise SystemExit(f"{row['id']}: missing {copy}")
        elif copy.startswith("data/screenshots/"):
            if not os.path.exists(os.path.join(DATA, copy[len("data/"):])):
                raise SystemExit(f"{row['id']}: missing {copy}")


def main() -> int:
    load_line_dates()
    build_speedtest()
    build_speedtest2()
    build_speedtestp()
    build_perplexity_notes()
    build_speeddata()
    for row in ROWS:
        if row["id"].startswith("SD-"):
            row["commit_date"] = "undated (archived 2026-08-29)"
            row["notes"] = join_notes(row["notes"], "the file exists only in a single archival commit of 2026-08-29; "
                                      "the measurement date is unknown (screenshots beside it are dated 2025-10-28)")
    build_screenshots()
    build_converter_comment()
    build_notebook()
    build_xcode_reports()
    swift_log = build_swift_run_log()
    verify()
    os.makedirs(TIDY, exist_ok=True)
    by_file: dict[str, list[dict]] = {}
    for row in ROWS:
        by_file.setdefault(TABLE_FILE[row["table"]], []).append(row)
    for name, rows in sorted(by_file.items()):
        with open(os.path.join(TIDY, name), "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(f"{name}: {len(rows)} rows")
    with open(os.path.join(TIDY, "perplexity_swift_run_log.csv"), "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=SWIFT_LOG_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(swift_log)
    scored = sum(1 for record in swift_log if record["scored_in_pair"] == "yes")
    print(f"perplexity_swift_run_log.csv: {len(swift_log)} rows ({scored} scored in the paired run)")
    print(f"total {len(ROWS)} measurement rows, all raw values verified against data/raw")
    return 0


if __name__ == "__main__":
    sys.exit(main())
