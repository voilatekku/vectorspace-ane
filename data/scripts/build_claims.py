#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Build data/claims.json and data/LEDGER.md from data/tidy/*.csv.

A claim is a sentence the paper may (or must not) print.  Numbers in a claim
are NOT typed here: a statement contains placeholders that are filled from the
tidy tables, which are themselves cut out of data/raw/ by build_tidy.py.

    {ID}            the `value` of tidy row ID (author's digits, normalised)
    {ID|.2f}        the same, formatted (rounding is then visible in `values`)
    {ID|ms.2f}      value * 1000, formatted   (seconds -> milliseconds)
    {A/B|.1f}       value(A) / value(B), formatted; recorded as a derived value

Run:  python3 data/scripts/build_claims.py      (standard library only)
"""
from __future__ import annotations

import csv
import glob
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, ".."))

STATUSES = ("quotable", "quotable-with-caveat", "do-not-quote")
STRENGTHS = ("machine-recorded", "hand-recorded", "screenshot")
KINDS = ("measurement", "definition", "absence", "conflict")

TOPICS = [
    ("setup", "Measurement setup and metric definitions"),
    ("e2e", "End-to-end generation speed"),
    ("context", "Context length and sequence scaling"),
    ("ops", "Operator-level CPU vs Neural Engine timings"),
    ("attention", "Attention implementation variants"),
    ("palettization", "Palettization and quantization: speed"),
    ("load", "Compile, first load and cached load"),
    ("memory", "Memory: instance counts and wired memory"),
    ("limits", "Load failures (-14) and sequence-length ceilings"),
    ("perplexity", "Perplexity"),
    ("xcode", "Xcode Core ML performance reports (April 2025, machine-recorded)"),
    ("absent", "Measurements that do not exist"),
]

# ---- recurring caveats ------------------------------------------------------
C_SINGLE = "single run typed by hand during development; no repetition, no variance, no raw log"
C_MS = "unit is not written in the note; milliseconds per prediction is inferred (data/README.md, Units U1)"
C_TOOL = ("measuring tool is not written; un-prefixed figures are presumed to be Xcode Core ML performance-report "
          "medians and 'App' figures the author's tester app (mean of 50 predictions after one warm-up) "
          "(data/README.md, Units U2)")
C_DEV_UNKNOWN = "device is not written on or above these lines"
C_MODEL_INFERRED = "model is not named on these lines; it is inferred from tensor dimensions or neighbouring headings"
C_FILENAME = ("device, model and backend are identified only by the screenshot's file name; nothing inside the image "
              "confirms them")
C_PROMPT = "one short prompt ('Tell me a joke.'), one run, context nearly empty; says nothing about long contexts"
C_TTFT = ("'TTFT' of the VectorSpace backend is VSTimer.secondsToSecondToken: wall time from the request to the "
          "timestamp of the first generated token (prefill and model state are already loaded)")
C_TPS_SKIP = ("tokens/s is 1 / mean inter-token interval; since 2025-11-10 the first 10 tokens are skipped when more "
              "than 13 were generated; whether the screenshot build had that rule is unknown (no capture date)")
C_MLX_CLOCK = ("MLX figures are produced by the app's MLX backend with its own timing code, not by VSTimer; the app "
               "repository is not part of this release, so the exact MLX definitions could not be re-checked here")
C_MLX_MODEL = "the MLX model's quantization / bit width is not recorded anywhere"
C_QUANT = "quantization / bit width of the VectorSpace model in this run is not recorded"
C_M3 = "the Mac is identified as an M3 iMac only through an Instruments screenshot (screenshots/instruments-trace-M3.png)"
C_EARLY = ("April 2025 reports describe an early conv/einsum architecture (Llama-3.2-1B-like, fp16, no palettization), "
           "not the final Qwen3 linear/matmul pipeline; the model is not named in the reports")
C_XUNIT = "the report JSON has no unit field; seconds are inferred (data/README.md, Units X1)"
C_CALIB = ("the evaluation conversations are the first <=100 items of neuralmagic/LLM_compression_calibration "
           "(train split), the same dataset and split the palettizer was calibrated on: this is NOT held-out data")
C_PPL_METHOD = ("perplexity is exp(mean cross-entropy) per chat-templated conversation, then median / mean over "
                "conversations; it is not comparable with WikiText-style corpus perplexity")
C_PPL_N = ("the number of conversations actually scored is not recorded for this row; rows of the note were produced "
           "on different days and are not guaranteed to cover the same conversations")

CLAIMS: list[dict] = []


C_PRESSURE_STATE = ("the tester app's pressure test kept no MLState for its loaded copies before 2025-08-18 (one state "
                    "per copy only from then on, PROVENANCE.md 3.2 b548608), and it loaded every copy with "
                    "reshapeFrequency=.frequent; this note predates 2025-08-18, so the count is of model instances "
                    "without a retained state")


def claim(cid, topic, kind, status, strength, statement, *, device="", model="", config="", unit="",
          evidence=(), refs=(), caveats=(), reason=""):
    CLAIMS.append(dict(id=cid, topic=topic, kind=kind, status=status, strength=strength, statement=statement,
                       device=device, model=model, config=config, unit=unit, evidence=list(evidence),
                       refs=list(refs), caveats=list(caveats), reason=reason))


def define_claims() -> None:
    # ------------------------------------------------------------------ setup
    claim("setup-devices", "setup", "measurement", "quotable-with-caveat", "machine-recorded",
          "The only machine-recorded device identities are an iPhone 14 Pro Max on iOS 18.3.2 and an iMac on "
          "macOS 15.3.1 (Xcode performance reports of 16-17 April 2025). The hand notes say only 'iPhone 14', "
          "'iPhone', 'mac' or 'Imac'.",
          device="iPhone 14 Pro Max (iOS 18.3.2); iMac (macOS 15.3.1)",
          evidence=["XR-iphone4LayerReposrts-1-prediction_sample_count", "XR-mac16LayerReports-4-prediction_sample_count",
                    "ST-003", "SD-007-tps"],
          refs=["data/perf-reports/summary.csv (columns device_model, os)", "data/raw/AneFactory/speedTest.md:1",
                "data/raw/VectorSpaceAppScreenshots/speeddata.md:5", "data/screenshots/instruments-trace-M3.png"],
          caveats=[C_M3, "OS versions of the July-October 2025 measurements are not recorded",
                   "that the 'iPhone 14' of the notes is the same iPhone 14 Pro Max is an inference "
                   "(the iPhone14 screenshots are 1290x2796 px, the Pro Max resolution)",
                   "an 'iPhone16' appears only in MLX baseline screenshots (1320x2868 px)"])
    claim("setup-coremltools", "setup", "measurement", "quotable-with-caveat", "machine-recorded",
          "The April 2025 Xcode reports were produced from models converted with coremltools 8.2 (recorded in the model "
          "metadata); the July 2025 converter snapshot pins coremltools 8.3.0. No measurement note records the "
          "coremltools version it was made with.",
          evidence=["XR-iphone4LayerReposrts-1-model_size"],
          refs=["data/perf-reports/summary.csv (column coremltools_version)", "excerpt:pinned-coremltools-version"],
          caveats=["version for the July-September notes is inferred from the pinned requirement, not recorded per run"])
    claim("metric-ttft-definition", "setup", "definition", "quotable", "machine-recorded",
          "In the VectorSpace runtime the figure displayed as TTFT is `secondsToSecondToken`: the timestamp of the first "
          "token delivered to the consumer (the token produced by the prefill pass; corrected 2026-12-14 from "
          "'first generated (decode-phase) token') minus the time the response was requested. Model loading and "
          "compilation are outside this interval.",
          refs=["excerpt:vstimer-current", "excerpt:vstimer-before-2025-11-10", "excerpt:timer-at-2025-07-30"],
          caveats=["source-code fact, not a measurement",
                   "the mapping from this property to the 'TTFT' label of the chat UI lives in the app repository, which "
                   "is not part of this release (taken from the author's earlier analysis, not re-verified)"])
    claim("metric-tps-definition", "setup", "definition", "quotable", "machine-recorded",
          "tokens/s in the VectorSpace runtime is 1 / (mean interval between consecutive generated-token timestamps). "
          "Until 2025-11-10 the mean ran over all generated tokens; from commit 3cd7a1e (2025-11-10) the first 10 tokens "
          "are skipped whenever more than 13 timestamps exist. The July 2025 context-length table therefore used the "
          "all-token mean.",
          refs=["excerpt:vstimer-current", "excerpt:vstimer-before-2025-11-10", "excerpt:timer-at-2025-07-30"],
          caveats=["source-code fact, not a measurement",
                   "which rule applied to the undated Mac screenshots is unknown"])
    claim("metric-mlx-different-clock", "setup", "definition", "quotable-with-caveat", "hand-recorded",
          "The MLX baseline figures (TTFT and tokens/s) come from a different code path and clock than the VectorSpace "
          "figures, so VectorSpace-vs-MLX numbers are not measured with one instrument.",
          refs=["_internal analysis of the app repository (BackendService.swift), not included in this release"],
          caveats=["NOT verified for this ledger: the app repository was not available; the statement rests on the "
                   "author's earlier code analysis",
                   "treat every VectorSpace-vs-MLX ratio as indicative only"])
    claim("metric-units-inferred", "setup", "definition", "quotable-with-caveat", "hand-recorded",
          "Per-prediction latencies in the hand notes carry no unit. They are read as milliseconds because the author's "
          "tester app multiplies by 1000 and prints 'ms', and its 'App' figures sit next to matching un-prefixed "
          "figures ({ST-219} vs App {ST-221}; {ST-222} vs App {ST-223}; {ST-249} vs App {ST-250}).",
          evidence=["ST-219", "ST-221", "ST-222", "ST-223", "ST-249", "ST-250"],
          refs=["excerpt:tester-timing-ms", "excerpt:tester-timing-label"],
          caveats=["inference, not a recorded fact", "the tester's label says '20 runs' while the loop runs 50"])

    # -------------------------------------------------------------------- e2e
    claim("e2e-mac-06b-vs-screenshot", "e2e", "measurement", "quotable-with-caveat", "screenshot",
          "Qwen3-0.6B on the Mac with the VectorSpace (Neural Engine) backend: {SHOT-mac-0.6B-VS-tps} tokens/s, "
          "TTFT {SHOT-mac-0.6B-VS-ttft} s.",
          device="Mac (file name); M3 iMac inferred", model="Qwen3-0.6B (file name '0.6B')",
          config="chat UI, prompt 'Tell me a joke.'", unit="tokens/s; s",
          evidence=["SHOT-mac-0.6B-VS-tps", "SHOT-mac-0.6B-VS-ttft"],
          caveats=[C_FILENAME, C_PROMPT, C_TTFT, C_TPS_SKIP, C_QUANT, C_M3,
                   "no capture date in the image; committed in an archival snapshot"])
    claim("e2e-mac-06b-vs-note", "e2e", "measurement", "quotable-with-caveat", "hand-recorded",
          "Qwen3-0.6B on the iMac with VectorSpace, as typed in the author's note: {SD-008-ms_per_10_tokens} ms per "
          "10 tokens, which the author rounds to {SD-008-tps} TPS, TTFT {SD-008-ttft} s.",
          device="iMac (as written)", model="0.6B (as written)", config="prompt 'Tell me a joke'", unit="ms per 10 tokens; tokens/s; s",
          evidence=["SD-008-ms_per_10_tokens", "SD-008-tps", "SD-008-ttft"],
          caveats=[C_SINGLE, "84.25 ms / 10 tokens is 118.7 tokens/s; '120' is the author's rounding",
                   "the note is undated (single archival commit)", C_QUANT, C_TTFT])
    claim("e2e-mac-06b-three-records-agree", "e2e", "measurement", "quotable-with-caveat", "hand-recorded",
          "Three independent records put Qwen3-0.6B on the Mac at roughly 120-127 tokens/s with a short context: "
          "{SHOT-mac-0.6B-VS-tps} t/s (screenshot), {SD-008-tps} TPS (note) and {ST-258-tps} t/s (context-length table, "
          "context 127).",
          device="Mac / iMac", model="Qwen3-0.6B", unit="tokens/s",
          evidence=["SHOT-mac-0.6B-VS-tps", "SD-008-tps", "ST-258-tps"],
          caveats=["three single runs made months apart with different builds and (for the table) an unstated device",
                   C_TPS_SKIP, C_QUANT])
    claim("e2e-mac-06b-mlx", "e2e", "measurement", "quotable-with-caveat", "screenshot",
          "MLX baseline, 0.6B on the Mac: {SHOT-mac-0.6B-MLX-tps} tokens/s, TTFT {SHOT-mac-0.6B-MLX-ttft} s (screenshot); "
          "the note has {SD-007-tps} TPS, TTFT {SD-007-ttft} s.",
          device="Mac / iMac", model="0.6B", config="prompt 'Tell me a joke.'", unit="tokens/s; s",
          evidence=["SHOT-mac-0.6B-MLX-tps", "SHOT-mac-0.6B-MLX-ttft", "SD-007-tps", "SD-007-ttft"],
          caveats=[C_FILENAME, C_PROMPT, C_MLX_CLOCK, C_MLX_MODEL, "two single runs that differ by about 10%"])
    claim("e2e-mac-06b-vs-vs-mlx", "e2e", "measurement", "quotable-with-caveat", "screenshot",
          "On the Mac with 0.6B and a short prompt the recorded VectorSpace rate is about twice the recorded MLX rate "
          "({SHOT-mac-0.6B-VS-tps} vs {SHOT-mac-0.6B-MLX-tps} t/s in screenshots, ratio "
          "{SHOT-mac-0.6B-VS-tps/SHOT-mac-0.6B-MLX-tps|.1f}; {SD-008-tps} vs {SD-007-tps} TPS in the note, ratio "
          "{SD-008-tps/SD-007-tps|.1f}); TTFT is equal within the display resolution "
          "({SHOT-mac-0.6B-VS-ttft} vs {SHOT-mac-0.6B-MLX-ttft} s).",
          device="Mac / iMac", model="0.6B", unit="tokens/s; ratio",
          evidence=["SHOT-mac-0.6B-VS-tps", "SHOT-mac-0.6B-MLX-tps", "SD-008-tps", "SD-007-tps",
                    "SHOT-mac-0.6B-VS-ttft", "SHOT-mac-0.6B-MLX-ttft"],
          caveats=[C_MLX_CLOCK, C_MLX_MODEL, C_QUANT, C_PROMPT,
                   "the VectorSpace and MLX screenshots were taken in different sessions (dark vs light UI, different "
                   "clock times); print both numbers rather than a headline speed-up"])
    claim("e2e-mac-4b-vs-conflict", "e2e", "conflict", "do-not-quote", "screenshot",
          "The two records of Qwen3-4B on the Mac with VectorSpace contradict each other: the screenshot shows "
          "{SHOT-mac-4B-VS-tps} t/s with TTFT {SHOT-mac-4B-VS-ttft} s, the note says {SD-012-tps} TPS with TTFT "
          "{SD-012-ttft} s.",
          device="Mac / iMac", model="4B", unit="tokens/s; s",
          evidence=["SHOT-mac-4B-VS-tps", "SHOT-mac-4B-VS-ttft", "SD-012-tps", "SD-012-ttft"],
          caveats=["a factor of {SD-012-tps/SHOT-mac-4B-VS-tps|.1f} between two records of the same nominal case",
                   "79.72 TPS for a 4B model is also hard to reconcile with ~120 TPS for 0.6B on the same machine and "
                   "with the layer timings in speedTest2.md"],
          reason="two irreconcilable records and no way to tell which (if either) is right; no 4B VectorSpace "
                 "end-to-end number may be printed")
    claim("e2e-mac-4b-mlx-conflict", "e2e", "conflict", "do-not-quote", "screenshot",
          "The two records of the 4B MLX baseline on the Mac also disagree: {SHOT-mac-4B-MLX-tps} t/s, TTFT "
          "{SHOT-mac-4B-MLX-ttft} s (screenshot) vs {SD-013-tps} TPS, TTFT {SD-013-ttft} s (note).",
          device="Mac / iMac", model="4B", unit="tokens/s; s",
          evidence=["SHOT-mac-4B-MLX-tps", "SHOT-mac-4B-MLX-ttft", "SD-013-tps", "SD-013-ttft"],
          caveats=["the note's 4B MLX figure ({SD-013-tps}) is almost the same as its 0.6B MLX figure ({SD-007-tps}), "
                   "which suggests the '4B' block of the note was mislabelled or measured with another model"],
          reason="conflicting records; consequently no 4B VectorSpace-vs-MLX comparison may be printed")
    claim("e2e-iphone-mlx-baselines", "e2e", "measurement", "quotable-with-caveat", "screenshot",
          "The only end-to-end iPhone numbers are MLX baselines: iPhone14 0.6B {SHOT-iPhone14-0.6B-MLX-tps} t/s "
          "(TTFT {SHOT-iPhone14-0.6B-MLX-ttft} s), iPhone14 4B {SHOT-iPhone14-4B-MLX-tps} t/s "
          "({SHOT-iPhone14-4B-MLX-ttft} s), iPhone16 0.6B {SHOT-iPhone16-0.6B-MLX-tps} t/s "
          "({SHOT-iPhone16-0.6B-MLX-ttft} s), iPhone16 4B {SHOT-iPhone16-4B-MLX-tps} t/s "
          "({SHOT-iPhone16-4B-MLX-ttft} s).",
          device="iPhone14 / iPhone16 (file names)", model="0.6B / 4B (file names)", config="MLX backend, prompt 'Tell me a joke.'",
          unit="tokens/s; s",
          evidence=["SHOT-iPhone14-0.6B-MLX-tps", "SHOT-iPhone14-0.6B-MLX-ttft", "SHOT-iPhone14-4B-MLX-tps",
                    "SHOT-iPhone14-4B-MLX-ttft", "SHOT-iPhone16-0.6B-MLX-tps", "SHOT-iPhone16-0.6B-MLX-ttft",
                    "SHOT-iPhone16-4B-MLX-tps", "SHOT-iPhone16-4B-MLX-ttft"],
          caveats=[C_FILENAME, C_PROMPT, C_MLX_CLOCK, C_MLX_MODEL,
                   "screenshots are dated 2025-10-28 (EXIF); exact iPhone models are not recorded (pixel sizes match "
                   "the 14 Pro Max and 16 Pro Max classes)",
                   "there is no VectorSpace counterpart for any of them"])
    claim("e2e-marketing-10x-ttft", "e2e", "conflict", "do-not-quote", "hand-recorded",
          "An unpublished marketing draft in the screenshots repository asserts a 10x faster time-to-first-token than "
          "MLX. No record supports it: the recorded Mac 0.6B TTFTs are {SHOT-mac-0.6B-VS-ttft} s vs "
          "{SHOT-mac-0.6B-MLX-ttft} s, and no VectorSpace TTFT exists for any iPhone.",
          evidence=["SHOT-mac-0.6B-VS-ttft", "SHOT-mac-0.6B-MLX-ttft"],
          refs=["VectorSpaceAppScreenshots/nominations.md lines 8 and 63 (marketing draft; deliberately not copied)"],
          reason="assertion without any measurement behind it")

    # ---------------------------------------------------------------- context
    claim("context-length-table", "context", "measurement", "quotable-with-caveat", "hand-recorded",
          "End-to-end rate falls and time-to-first-generated-token rises with the size of the context window "
          "(one fixed window per build): 127 -> {ST-258-tps} t/s, {ST-258-ttft} s; 1024 -> {ST-259-tps} t/s, "
          "{ST-259-ttft} s; 2048 -> {ST-260-tps} t/s, {ST-260-ttft} s; 4000 -> {ST-261-tps} t/s, {ST-261-ttft} s.",
          device="not stated (Mac inferred)", model="not stated (Qwen3-0.6B, 28 layers in one chunk, inferred)",
          config="VectorSpace Swift package test; one context window per row", unit="tokens/s; s",
          evidence=["ST-258-tps", "ST-258-ttft", "ST-259-tps", "ST-259-ttft", "ST-260-tps", "ST-260-ttft",
                    "ST-261-tps", "ST-261-ttft"],
          refs=["excerpt:package-test-print-at-2025-07-30", "excerpt:package-test-meta-at-2025-07-29",
                "excerpt:package-test-meta-at-2025-07-28", "excerpt:timer-at-2025-07-30"],
          caveats=["the device is NOT written; Mac is inferred from the test harness (`swift test`, model on an external "
                   "volume) - an iPhone cannot be excluded from the note alone",
                   "model, quantization, prompt and number of generated tokens are not written",
                   "the table predates the multi-bucket design: each row is one fixed context window, so every token "
                   "pays for the full window; it does not describe the final bucketed runtime",
                   "why the 2048 and 4000 rows take 16.8 s and 28 s to the first generated token is not explained "
                   "(probably a full-window prefill)",
                   C_SINGLE, "tokens/s here is the all-token mean (no skip-first-10 rule in July 2025)"])
    claim("context-single-layer-mac", "context", "measurement", "quotable-with-caveat", "hand-recorded",
          "One decoder layer without head on the Mac, by context size: 127 -> {ST-263}, 1024 -> {ST-264}, "
          "2048 -> {ST-265}, 4000 -> {ST-266}, 8000 -> {ST-267} (ms, inferred): a 63-fold longer context costs "
          "{ST-267/ST-263|.1f} times the time.",
          device="Mac (as written)", model="single layer (Qwen3-0.6B inferred)", config="mode not stated (decode step assumed)",
          unit="ms (inferred)", evidence=["ST-263", "ST-264", "ST-265", "ST-266", "ST-267"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_MODEL_INFERRED, "prefill vs decode mode and quantization are not written"])
    claim("context-layer-count-scaling", "context", "measurement", "quotable-with-caveat", "hand-recorded",
          "Latency grows about linearly with the number of layers in a chunk: prefill of 300 tokens "
          "{ST2-117-P300} / {ST2-116-P300} / {ST2-115-P300} / {ST2-113-P300} for 1 / 2 / 5 / 10 layers; "
          "prefill of 2000 tokens {ST2-117-P2000} / {ST2-116-P2000} / {ST2-115-P2000} / {ST2-113-P2000}; "
          "decode step at context 4000 {ST2-117-E4000} / {ST2-116-E4000} / {ST2-115-E4000} / {ST2-113-E4000} "
          "(ms, inferred).",
          device="not stated", model="not stated (Qwen3-4B probable)", unit="ms (inferred)",
          evidence=["ST2-117-P300", "ST2-116-P300", "ST2-115-P300", "ST2-113-P300", "ST2-117-P2000", "ST2-116-P2000",
                    "ST2-115-P2000", "ST2-113-P2000", "ST2-117-E4000", "ST2-116-E4000", "ST2-115-E4000",
                    "ST2-113-E4000"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN, "model is not written",
                   "'95,1' in the note is read as 95.1 (decimal comma)"])

    # -------------------------------------------------------------------- ops
    claim("ops-conv2d-crossover-iphone14", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "A single Conv2d(2048->2048) on an iPhone 14 is slower on the Neural Engine than on the CPU for short "
          "sequences and faster for long ones: length 1 CPU {ST-003} / ANE {ST-004}; 64 {ST-005} / {ST-006}; "
          "2048 {ST-007} / {ST-008}; 10000 {ST-009} / {ST-010}; 15000 {ST-011} / {ST-012} (ms, inferred). At 15000 "
          "the ANE is {ST-011/ST-012|.1f} times faster; at length 1 it is {ST-004/ST-003|.1f} times slower.",
          device="iPhone 14 (as written)", model="synthetic Conv2d(2048->2048)", unit="ms (inferred)",
          evidence=["ST-003", "ST-004", "ST-005", "ST-006", "ST-007", "ST-008", "ST-009", "ST-010", "ST-011", "ST-012"],
          caveats=[C_MS, C_TOOL, C_SINGLE, "synthetic one-operator model, fp16 assumed"])
    claim("ops-ane-dispatch-floor", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "Tiny single-token modules never beat the CPU on the Neural Engine; the ANE figures sit at about half a "
          "millisecond or more regardless of how little work there is: QKV projections CPU {ST-041} vs ANE {ST-042}; "
          "MLP (Conv2d) at length 1 CPU {ST-173} vs ANE {ST-174}; attention with o_proj CPU {ST-167} vs ANE {ST-168} "
          "(ms, inferred).",
          device="not stated (iPhone 14 probable)", model="modules with Qwen3-0.6B dimensions", unit="ms (inferred)",
          evidence=["ST-041", "ST-042", "ST-173", "ST-174", "ST-167", "ST-168", "ST-004"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN, "'dispatch floor' is an interpretation of these figures"])
    claim("ops-linear-qkv-not-on-ane", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "A stand-alone module of three nn.Linear QKV projections (full precision, 4-bit palettized or 4-bit linear "
          "quantized) was not placed on the Neural Engine (CPU {ST-049} ms), whereas the same projections written as "
          "1x1 Conv2d were (ANE {ST-042} ms).",
          device="not stated (iPhone 14 probable)", model="QKV projections with Qwen3-0.6B dimensions",
          unit="ms (inferred)", evidence=["ST-049", "ST-050", "ST-041", "ST-042"],
          caveats=[C_MS, C_SINGLE, C_DEV_UNKNOWN,
                   "applies to this three-operator test module only; the final pipeline uses linear layers inside "
                   "larger graphs (see data/raw/AneFactory/temp.md) and the note records ANE timings for Linear MLPs",
                   "'did not trigger ANE' is the author's wording; how placement was observed is not recorded"])
    claim("ops-mlp-conv-vs-linear", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "For the MLP block, Conv2d and Linear formulations run at similar speed on the Neural Engine: at length 8000 "
          "ANE {ST-184} (Conv2d) vs {ST-197} (Linear), CPU {ST-183} vs {ST-196}; at length 1 with 4-bit palettization "
          "ANE {ST-187} (Conv2d) vs {ST-200} (Linear) (ms, inferred).",
          device="not stated (iPhone 14 probable)", model="MLP with Qwen3-0.6B dimensions", unit="ms (inferred)",
          evidence=["ST-184", "ST-197", "ST-183", "ST-196", "ST-187", "ST-200", "ST-174", "ST-193"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN])
    claim("ops-mlp-crossover", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "For the MLP block (Conv2d form, full precision) the CPU-to-ANE crossover lies near 128 tokens: length 1 CPU "
          "{ST-173} / ANE {ST-174}; 64 {ST-175} / {ST-176}; 128 {ST-177} / {ST-178}; 512 {ST-179} / {ST-180}; "
          "2000 {ST-181} / {ST-182}; 8000 {ST-183} / {ST-184} (ms, inferred).",
          device="not stated (iPhone 14 probable)", model="MLP with Qwen3-0.6B dimensions", unit="ms (inferred)",
          evidence=["ST-173", "ST-174", "ST-175", "ST-176", "ST-177", "ST-178", "ST-179", "ST-180", "ST-181",
                    "ST-182", "ST-183", "ST-184"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN])
    claim("ops-qk-product-prefill", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "The full-sequence Q*K product is where formulation matters most. As a 4-D einsum the ANE is no faster than "
          "the CPU (4000 tokens: CPU {ST-059} / ANE {ST-060}; 8000: {ST-061} / {ST-062}); as torch.matmul at 4000 "
          "tokens the ANE takes {ST-120} against CPU {ST-121} and GPU {ST-122}; split per head it takes {ST-091} on the "
          "ANE at 4000 tokens but runs out of memory at 8000 (ms, inferred).",
          device="not stated (iPhone 14 probable)", model="attention product with Qwen3-0.6B dimensions",
          unit="ms (inferred)", evidence=["ST-059", "ST-060", "ST-061", "ST-062", "ST-120", "ST-121", "ST-122",
                                          "ST-091", "ST-092"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN,
                   "the einsum, matmul and split variants use different tensor layouts, so they are not strictly "
                   "like-for-like"])
    claim("ops-decode-attention-with-state", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "A single-token attention product against a key cache held in Core ML state runs at near parity on ANE and "
          "CPU up to 16000 cached positions: 8000 ANE {ST-140} / CPU {ST-141}; 12000 {ST-142} / {ST-143}; 16000 "
          "ANE {ST-145} / CPU {ST-144}. Including softmax, mask and the value product the ANE leads: 8000 ANE {ST-156} "
          "/ CPU {ST-157}; 16000 {ST-158} / {ST-159} (ms, inferred).",
          device="not stated (iPhone 14 probable)", model="attention with Qwen3-0.6B dimensions", unit="ms (inferred)",
          evidence=["ST-140", "ST-141", "ST-142", "ST-143", "ST-144", "ST-145", "ST-156", "ST-157", "ST-158", "ST-159",
                    "ST-139"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN,
                   "the author notes that the stateful product ran on the ANE only for these particular lengths",
                   "the same products WITHOUT state were not placed on the ANE at all (ST-074, ST-110, ST-116, ST-130)"])
    claim("ops-28-layer-stack", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "A 28-layer attention+MLP stack at one token: CPU {ST-218}, ANE {ST-219}, GPU {ST-220}; with 4-bit "
          "palettization on the ANE {ST-222}. The tester app reproduces both ANE figures ({ST-221} and {ST-223}) "
          "(ms, inferred). Palettization makes the stack {ST-219/ST-222|.1f} times faster.",
          device="not stated (iPhone 14 probable; the 'App' figures come from the iOS-only tester)",
          model="28 layers with Qwen3-0.6B dimensions", unit="ms (inferred)",
          evidence=["ST-218", "ST-219", "ST-220", "ST-221", "ST-222", "ST-223"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN,
                   "a test stack without LM head; which normalisation / position-encoding parts it contains is not "
                   "written"])
    claim("ops-rope-free", "ops", "measurement", "quotable-with-caveat", "hand-recorded",
          "Adding the rotary-embedding multiply to a full decoder layer did not change its Neural Engine latency "
          "({ST-227} without, {ST-232} with; ms, inferred).",
          device="not stated", model="one layer with Qwen3-0.6B dimensions", unit="ms (inferred)",
          evidence=["ST-227", "ST-232"], caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN])

    # -------------------------------------------------------------- attention
    claim("attention-variants-iphone-4b-9l", "attention", "measurement", "quotable-with-caveat", "hand-recorded",
          "4B, 9-layer chunk on the iPhone with shapes up to 4000: the decode step at context 4000 takes {ST2-064-E4000} "
          "with the original attention and {ST2-059-E4000} / {ST2-061-E4000} / {ST2-062-E4000} / {ST2-063-E4000} when "
          "heads are split in groups of 1 / 2 / 4 / 8; at context 64 the variants are level ({ST2-064-E64} original, "
          "{ST2-059-E64} / {ST2-061-E64} / {ST2-062-E64} / {ST2-063-E64} split); a 4000-token prefill takes "
          "{ST2-059-P4000} / {ST2-061-P4000} / {ST2-062-P4000} / {ST2-063-P4000} for the split variants "
          "(ms, inferred).",
          device="iPhone (as written)", model="4B (heading of the block), 9 layers", unit="ms (inferred)",
          evidence=["ST2-064-E4000", "ST2-059-E4000", "ST2-061-E4000", "ST2-062-E4000", "ST2-063-E4000", "ST2-064-E64",
                    "ST2-059-E64", "ST2-061-E64", "ST2-062-E64", "ST2-063-E64", "ST2-059-P4000", "ST2-061-P4000",
                    "ST2-062-P4000", "ST2-063-P4000", "ST2-060-E4000", "ST2-060-P4000"],
          caveats=[C_MS, C_TOOL, C_SINGLE, "'4B' is inherited from a heading 17 lines above",
                   "the 's1' row ({ST2-060-E4000} at E4000) is an undecoded variant label",
                   "the original variant has no P4000 figure and 'has only 3 shapes' (author's note), so it is not a "
                   "like-for-like row"])
    claim("attention-split-first-load-cost", "attention", "measurement", "quotable-with-caveat", "hand-recorded",
          "Splitting attention heads multiplies the first (uncached) load of the 9-layer iPhone chunk: {ST2-064-unCached} "
          "for the original attention against {ST2-063-unCached} / {ST2-062-unCached} / {ST2-061-unCached} / "
          "{ST2-059-unCached} for head groups of 8 / 4 / 2 / 1 (written '20k' ... '225k'; ms inferred, i.e. about "
          "20 s to 225 s).",
          device="iPhone (as written)", model="4B (heading of the block), 9 layers", unit="ms (inferred)",
          evidence=["ST2-064-unCached", "ST2-063-unCached", "ST2-062-unCached", "ST2-061-unCached", "ST2-059-unCached"],
          caveats=["unit is not written; milliseconds inferred from the 'k' suffix and from the 11-166 s first loads in "
                   "the April Xcode reports", C_SINGLE,
                   "author's own caveat: the original variant was built with only 3 shapes, which changes its figure",
                   "what exactly 'unCached' timed (compile, load, or both) is not written"])
    claim("attention-variants-prefill-2000", "attention", "measurement", "quotable-with-caveat", "hand-recorded",
          "One layer, 2000-token prefill, by attention implementation: stacked heads {STP-003-a}; split heads "
          "{STP-005-a} / {STP-006-a} / {STP-007-a} / {STP-004-a} for groups of 1 / 2 / 4 / 8; split with the fused "
          "scaled-dot-product op {STP-009-a} and {STP-010-a}; 'option2' {STP-011-a} (ms, inferred).",
          device="not stated", model="not stated (Qwen3-4B probable)", unit="ms (inferred)",
          evidence=["STP-003-a", "STP-005-a", "STP-006-a", "STP-007-a", "STP-004-a", "STP-009-a", "STP-010-a",
                    "STP-011-a"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN, "model is not written",
                   "'stack', 'option2' and 'fusedscaled' are the author's labels; see the decoding key",
                   "each line carries an unlabelled second number that is not used here"])
    claim("attention-variants-decode-16000", "attention", "measurement", "quotable-with-caveat", "hand-recorded",
          "One layer, decode step at context 16000: original attention {ST2-120-prediction}; split heads "
          "{ST2-121-prediction} / {ST2-122-prediction} / {ST2-123-prediction} / {ST2-124-prediction} for groups of "
          "8 / 4 / 2 / 1. Stacked variant: 4 layers {ST2-133-prediction}, 8 layers {ST2-134-prediction}; 16 layers "
          "fail to load (-14) (ms, inferred).",
          device="not stated", model="not stated (Qwen3-4B probable)", unit="ms (inferred)",
          evidence=["ST2-120-prediction", "ST2-121-prediction", "ST2-122-prediction", "ST2-123-prediction",
                    "ST2-124-prediction", "ST2-133-prediction", "ST2-134-prediction", "ST2-135"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN, "model is not written",
                   "'41,74' in the note is read as 41.74 (decimal comma)"])
    claim("attention-single-layer-4000-labels", "attention", "conflict", "do-not-quote", "hand-recorded",
          "In the first attention-mask table the 4000-token rows of the 'original' variant read S4000 {ST2-008-S4000} / "
          "P4000 {ST2-009-P4000}, while all four split variants read P4000 about 106-117 and S4000 about 3-4 "
          "({ST2-014-P4000} / {ST2-015-S4000} for groups of 1).",
          device="not stated", model="not stated", unit="ms (inferred)",
          evidence=["ST2-008-S4000", "ST2-009-P4000", "ST2-014-P4000", "ST2-015-S4000", "ST2-032-P4000",
                    "ST2-033-S4000"],
          reason="the S/P labels of the 'original' block appear swapped relative to the other four blocks and 'S' is "
                 "never defined; an original-vs-split comparison at 4000 tokens cannot be drawn from this table")

    # ---------------------------------------------------------- palettization
    claim("palettization-bits-single-layer-mac", "palettization", "measurement", "quotable-with-caveat", "hand-recorded",
          "One decoder layer on the Mac at sequence 127, decode step, by palettization width: 2-bit {ST-239}, 3-bit "
          "{ST-240}, 4-bit {ST-241}, 6-bit {ST-242}, 8-bit {ST-243}, full precision {ST-244} (ms, inferred). 4-bit is "
          "{ST-244/ST-241|.1f} times faster than full precision; below 4 bits nothing more is gained.",
          device="Mac (as written)", model="single layer (Qwen3-0.6B inferred)", config="seq 127, ext",
          unit="ms (inferred)", evidence=["ST-239", "ST-240", "ST-241", "ST-242", "ST-243", "ST-244"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_MODEL_INFERRED, "compute unit is not written (ANE assumed)"])
    claim("palettization-full-model-06b", "palettization", "measurement", "quotable-with-caveat", "hand-recorded",
          "Full 28-layer 0.6B model with LM head at sequence 127: decode step with 6-bit palettization {ST-252} "
          "(tester app); prefill 4-bit {ST-249} ({ST-250} in the app), 6-bit {ST-251} in the app (ms, inferred).",
          device="not stated", model="28 layers with head (Qwen3-0.6B inferred)", config="seq 127",
          unit="ms (inferred)", evidence=["ST-252", "ST-249", "ST-250", "ST-251"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN, C_MODEL_INFERRED,
                   "{ST-252} ms per decode step would be about 131 tokens/s before sampling and tokenizer overhead, "
                   "consistent with the ~127 t/s Mac end-to-end records, which is why a Mac is suspected; the 'App' "
                   "label, however, denotes the iOS tester app, so the device is genuinely uncertain"])
    claim("palettization-4b-single-layer-mac", "palettization", "measurement", "quotable-with-caveat", "hand-recorded",
          "One 4B layer on the Mac: full precision {ST2-101}, 2-bit palettized {ST2-102}, 4-bit palettized {ST2-103}, "
          "4-bit palettized with 8-bit activations and 8-bit linear weights {ST2-107} (ms, inferred). 4-bit linear "
          "weight quantization failed to load (-14) and 4-bit linear with 8-bit activations crashed.",
          device="Mac (as written)", model="4B, 1 layer (as written)", unit="ms (inferred)",
          evidence=["ST2-101", "ST2-102", "ST2-103", "ST2-107", "ST2-105", "ST2-106", "ST2-104"],
          caveats=[C_MS, C_TOOL, C_SINGLE, "sequence length / shape is not written",
                   "'l4', 'l4a8', 'p4a8l8' are decoded by analogy (data/README.md, decoding key); 'l8' has no value"])
    claim("palettization-group-size", "palettization", "measurement", "quotable-with-caveat", "hand-recorded",
          "Palettization granularity versus latency: per-tensor {ST2-188}; per-grouped-channel with group size 1 "
          "{ST2-189}, 2 {ST2-190}, 8 {ST2-191}, 16 {ST2-192}, 32 {ST2-193}, 64 {ST2-194}, 128 {ST2-195}, 256 "
          "{ST2-196} (ms, inferred). Very small groups are slow; from 8 upward the group size makes no measurable "
          "difference.",
          device="not stated", model="not stated", unit="ms (inferred)",
          evidence=["ST2-188", "ST2-189", "ST2-190", "ST2-191", "ST2-192", "ST2-193", "ST2-194", "ST2-195", "ST2-196"],
          caveats=[C_MS, C_TOOL, C_SINGLE, C_DEV_UNKNOWN,
                   "model, bit width, layer count and shape are not written; the table has only the heading "
                   "'group channel'"])
    claim("palettization-cluster-dim", "palettization", "measurement", "quotable-with-caveat", "hand-recorded",
          "Vector palettization (cluster_dim > 1) did not run on the Neural Engine in the author's test.",
          device="not stated", model="not stated", evidence=["ST2-198"],
          caveats=["one line of text ('cluster_dim appears not supported on ane'), no number, no configuration",
                   C_DEV_UNKNOWN])

    # ------------------------------------------------------------------- load
    claim("load-enumerated-shapes-compile-time", "load", "measurement", "quotable-with-caveat", "hand-recorded",
          "Compile time of a single layer grows with the number of enumerated shapes: {ST-273-compileTime} for 1 shape, "
          "{ST-274-compileTime} for 2, {ST-275-compileTime} for 3, {ST-276-compileTime} for 4, {ST-277-compileTime} and "
          "{ST-278-compileTime} for 5 (two runs), {ST-279-compileTime} for 6 (unit not written; ms inferred), "
          "i.e. {ST-279-compileTime/ST-273-compileTime|.1f} times longer with 6 shapes than with 1.",
          device="not stated", model="0.6B decode model, 4-bit palettized ('300MB 0.6 ext p4'), single layer without head",
          config="largest sequence length 4000", unit="ms (inferred)",
          evidence=["ST-273-compileTime", "ST-274-compileTime", "ST-275-compileTime", "ST-276-compileTime",
                    "ST-277-compileTime", "ST-278-compileTime", "ST-279-compileTime"],
          caveats=["unit is not written; milliseconds are inferred only because seconds would be implausible",
                   C_DEV_UNKNOWN, C_SINGLE,
                   "which lengths made up each shape set is not written (only 'SeqLen 4000' and the count)",
                   "what 'compileTime' timed (first load including on-device compilation, presumably) is not written"])
    claim("load-enumerated-shapes-instance-count", "load", "measurement", "quotable-with-caveat", "hand-recorded",
          "More enumerated shapes slightly reduce how many model instances fit in memory: {ST-273-memoryN} instances "
          "with 1 shape against {ST-274-memoryN}, {ST-275-memoryN} and {ST-279-memoryN} with 2, 3 and 6 shapes.",
          device="not stated (iPhone probable: the pressure test is the iOS tester app)",
          model="0.6B decode model, 4-bit palettized ('300MB 0.6 ext p4')", unit="instances",
          evidence=["ST-273-memoryN", "ST-274-memoryN", "ST-275-memoryN", "ST-279-memoryN", "STH-259"],
          caveats=[C_PRESSURE_STATE, C_DEV_UNKNOWN, C_SINGLE, "the column is headed 'memoryN'; reading it as an instance count is an "
                   "inference from the neighbouring pressure tests", "no value for 4 and 5 shapes"])
    claim("load-more-shapes-longer-first-load-mac", "load", "measurement", "quotable-with-caveat", "hand-recorded",
          "On the Mac, shape sets of 2, 4, 6 and 8 enumerated lengths up to 16000 all loaded, and the author noted "
          "that more shapes make the initial load longer.",
          device="Mac (as written)", model="not stated", evidence=["CONV-014-shapes1", "CONV-014-shapes2",
                                                                    "CONV-014-shapes3", "CONV-014-shapes4", "CONV-015-note"],
          caveats=["a code comment without numbers; the author added 'further testing is needed'",
                   "written before 2025-07-06, i.e. before the final architecture"])
    claim("load-time-unit-unknown", "load", "conflict", "do-not-quote", "hand-recorded",
          "The 'Load' / 'cachedLoad' figures that accompany the context-16000 predictions (for example {ST2-120-load} "
          "for one layer and {ST2-134-load} for eight) and the unlabelled second numbers in speedTestP.md.",
          device="not stated", model="not stated", evidence=["ST2-120-load", "ST2-134-load", "ST2-133-load", "STP-003-b"],
          reason="no unit is written and neither milliseconds nor seconds can be ruled out; the second numbers in "
                 "speedTestP.md have no label at all")

    # ----------------------------------------------------------------- memory
    claim("memory-pressure-weights-not-shapes", "memory", "measurement", "quotable-with-caveat", "hand-recorded",
          "How many copies of a model fit is set by weight size, not by the sequence-length specification: a 450 MB "
          "full-precision Conv2d fits {ST-020} times with a fixed length of 4, {ST-021} times with a fixed length of "
          "8000 and {ST-022} times with a flexible RangeDim(1..8000); the 225 MB 8-bit-palettized version fits "
          "{ST-025} and {ST-026} times.",
          device="not stated (iPhone probable)", model="synthetic Conv2d 15000x15000", unit="instances",
          evidence=["ST-020", "ST-021", "ST-022", "ST-025", "ST-026"],
          caveats=[C_PRESSURE_STATE, C_DEV_UNKNOWN, C_SINGLE, "'Fits' is the author's column header; the pressure-test procedure is "
                   "reconstructed from the tester app's source (data/README.md, D-pressure)"])
    claim("memory-pressure-iphone-4b-chunks", "memory", "measurement", "quotable-with-caveat", "hand-recorded",
          "For the 9-layer 4B chunk with shapes up to 4000 on the iPhone, the 'Memory Load test' column reads "
          "{ST2-059-MemoryLoad} with heads split singly, {ST2-063-MemoryLoad} with groups of 8, and at least "
          "{ST2-064-MemoryLoad} with the original attention.",
          device="iPhone (as written)", model="4B (heading), 9 layers", unit="instances (inferred)",
          evidence=["ST2-059-MemoryLoad", "ST2-063-MemoryLoad", "ST2-064-MemoryLoad"],
          caveats=[C_PRESSURE_STATE, C_SINGLE, "reading the column as an instance count is an inference", "three of six rows are blank",
                   "the original variant had fewer shapes (author's note)"])
    claim("memory-pressure-chunk-instances", "memory", "measurement", "quotable-with-caveat", "hand-recorded",
          "Pressure-test counts for multi-layer chunks (stacked attention): {ST2-142} for a 10-layer chunk with the "
          "'production' shapes, {ST2-143} with decode shapes up to 8000, {ST2-144} for 9 layers with shapes up to 2000, "
          "at least {ST2-145} for 9 layers with a 2000-token decode shape and 300-token prefill, at least {ST2-146} for "
          "10 layers with a 64-token prefill and 2000-token decode shape; with shapes of 200 and 500 the stacked, "
          "original and 'option2' variants all gave {ST2-149}.",
          device="not stated (iPhone probable)", model="not stated (4B probable)", unit="instances (inferred)",
          evidence=["ST2-142", "ST2-143", "ST2-144", "ST2-145", "ST2-146", "ST2-149", "ST2-150", "ST2-151", "ST2-152",
                    "ST2-153"],
          caveats=[C_PRESSURE_STATE, C_DEV_UNKNOWN, C_SINGLE, "model is not written",
                   "bare integers under the heading 'stack'; reading them as instance counts is an inference",
                   "what 'production' shapes were is not written",
                   "two lines carry the same 'splitSize=8' label with different counts ({ST2-152} and {ST2-153})",
                   "the author notes crashes 'after a while' when a fourth instance was loaded"])
    claim("memory-wired-vs-model-size", "memory", "measurement", "quotable-with-caveat", "hand-recorded",
          "One record pairs model size with wired memory: modelSize={ST-282-model_size}, wiredMemory="
          "{ST-282-wired_memory} (bytes inferred), i.e. wired memory is {ST-282-wired_memory/ST-282-model_size|.2f} "
          "times the model size.",
          device="not stated", model="not stated", unit="bytes (inferred)",
          evidence=["ST-282-model_size", "ST-282-wired_memory"],
          caveats=["model, device, tool and unit are not written; a single line added on 2025-08-29", C_SINGLE])
    claim("memory-wired-pairs-undecoded", "memory", "conflict", "do-not-quote", "hand-recorded",
          "Paired memory figures such as '{ST2-177-a} ; {ST2-177-b}' (1 layer, shapes up to 300) and "
          "'{ST2-180-a} ; {ST2-180-b}' (1 layer, shapes up to 16000), and the rows labelled '3B 1L' "
          "({ST2-159-wired}) and '1B full' ({ST2-161-wired}).",
          device="not stated", model="not stated", unit="bytes (inferred)",
          evidence=["ST2-177-a", "ST2-177-b", "ST2-180-a", "ST2-180-b", "ST2-178-a", "ST2-178-b", "ST2-181-a",
                    "ST2-181-b", "ST2-183-a", "ST2-183-b", "ST2-184-a", "ST2-184-b", "ST2-159-wired",
                    "ST2-161-wired", "STP-021-m1", "STP-021-m2"],
          caveats=["the first value of each pair scales with the layer count (about 50.7 MB per layer, which would fit "
                   "a 4-bit Qwen3-4B layer) and the second grows with the largest enumerated length - suggestive, "
                   "but only an interpretation"],
          reason="the meaning of the two values in each pair is not written, and '3B' / '1B' do not match any model "
                 "otherwise named in the project; the figures are published but must not be interpreted in print")

    # ----------------------------------------------------------------- limits
    claim("limits-error-14-meaning", "limits", "definition", "quotable", "machine-recorded",
          "'-14' in the notes is the Core ML error code with which a model fails to load on the device; the runtime "
          "maps the text 'error code: -14' to its own load-failure error.",
          refs=["excerpt:load-error-minus-14"],
          caveats=["source-code fact; Apple does not document the cause of code -14, and the notes never record the "
                   "full error text"])
    claim("limits-iphone-layers-per-chunk-4b", "limits", "measurement", "quotable-with-caveat", "hand-recorded",
          "On the iPhone a Qwen3-4B chunk stops loading (-14) at about 10 layers: with shapes up to 200, 9 layers run "
          "({ST2-041-iPhone} ms) but 9 layers plus head, 10, 12 and 18 layers fail, while the Mac loads 18 layers "
          "({ST2-046-Mac} ms); with a 64-token prefill and a 1000-token decode shape, 9 and 10 layers run "
          "({ST2-076-iPhone} and {ST2-077-iPhone} ms) and 11 fail.",
          device="iPhone and Mac (as written)", model="4B (as written)", unit="ms (inferred)",
          evidence=["ST2-041-iPhone", "ST2-041-Mac", "ST2-042-iPhone", "ST2-043-iPhone", "ST2-044-iPhone",
                    "ST2-046-iPhone", "ST2-046-Mac", "ST2-076-iPhone", "ST2-077-iPhone", "ST2-079-iPhone",
                    "ST2-075-iPhone", "ST2-074-iPhone"],
          caveats=[C_MS, C_SINGLE, "which iPhone is not written (the project's iPhone is an iPhone 14 Pro Max)",
                   "quantization of the tested chunks is not written",
                   "the boundary moved between 9 and 10 layers depending on the shape set, so it is a property of the "
                   "whole configuration, not a fixed layer count"])
    claim("limits-boundary-depends-on-variant", "limits", "measurement", "quotable-with-caveat", "hand-recorded",
          "The -14 boundary depends on the attention variant in both directions: with shapes up to 1000, 9 layers fail "
          "with the original attention but load with heads split singly ({ST2-051-iPhone} ms); with a 64-token prefill "
          "and 1000-token decode shape, 10 layers load with the original attention ({ST2-077-iPhone} ms) but fail when "
          "split.",
          device="iPhone (as written)", model="4B (as written)", unit="ms (inferred)",
          evidence=["ST2-050-iPhone", "ST2-051-iPhone", "ST2-077-iPhone", "ST2-078-iPhone", "ST2-045-iPhone"],
          caveats=[C_MS, C_SINGLE, "no explanation is recorded; each cell is one attempt"])
    claim("limits-prefill-length-10-layers", "limits", "measurement", "quotable-with-caveat", "hand-recorded",
          "With the original attention, 10 layers loaded with prefill shapes of 900, 1000 and 1500 tokens, whereas 11 "
          "layers failed even at 500 and 13 layers failed at 1500.",
          device="not stated (iPhone probable)", model="not stated (4B probable)",
          evidence=["ST2-083", "ST2-084", "ST2-085", "ST2-086", "ST2-087", "ST2-088"],
          caveats=[C_DEV_UNKNOWN, C_SINGLE, "model is not written", "outcomes are just 'ok' / 'no'"])
    claim("limits-decode-length-vs-layers", "limits", "measurement", "quotable-with-caveat", "hand-recorded",
          "The longest decode shape that loads shrinks with chunk depth: one layer loads at 16000 and fails at 18000; "
          "ten layers load at 4000 and fail at 6000, 8000 and 16000.",
          device="not stated (iPhone probable)", model="not stated (4B probable)",
          evidence=["ST2-091", "ST2-092", "ST2-093", "ST2-094", "ST2-095", "ST2-096"],
          caveats=[C_DEV_UNKNOWN, C_SINGLE, "model is not written", "outcomes are just 'ok' / 'no'"])
    claim("limits-iphone-sequence-ceiling-conflict", "limits", "conflict", "do-not-quote", "hand-recorded",
          "Three records give three different iPhone sequence-length ceilings: (a) a single Conv2d ran on the ANE at "
          "15000 and not at 17000 (iPhone 14); (b) a one-layer decode model loaded at 16000 and not at 18000 (device "
          "not written); (c) a converter comment says the iPhone 14 maximum 'is between 10000 and 12000'.",
          device="iPhone 14 (a, c); not stated (b)", model="differs per record", unit="tokens",
          evidence=["ST-012", "ST-013", "ST2-091", "ST2-092", "CONV-018-ceiling"],
          reason="the three records disagree and come from different models, dates and (possibly) devices; print no "
                 "single ceiling. Defensible wording: the largest shape that loads depends on the graph and on chunk "
                 "depth and lay between roughly 10 thousand and 17 thousand positions in the configurations tried")
    claim("limits-mac-16834-typo", "limits", "conflict", "do-not-quote", "hand-recorded",
          "The converter comment 'For Mac: ... 16000 Ok, 16834 not OK'.",
          device="Mac (as written)", model="not stated", unit="tokens",
          evidence=["CONV-013-ok", "CONV-013-fail"],
          reason="'16834' is most likely a transposition of 16384 (2^14) and it is not known which value was actually "
                 "tried; do not print 16834 or 16384 as a measured limit. Quotable part: a sequence length of 16000 "
                 "loaded on the Mac")

    # ------------------------------------------------------------- perplexity
    claim("perplexity-paired-swift-vs-torch", "perplexity", "measurement", "quotable-with-caveat", "machine-recorded",
          "The only paired evaluation: on the same 94 conversations, unquantized Qwen3-0.6B in PyTorch scores a median "
          "per-conversation perplexity of {NB-8b35081-torch-median|.3f} (mean {NB-8b35081-torch-mean|.3f}) and the "
          "palettized model executed by the Swift / Core ML runtime {NB-8b35081-swift-median|.3f} (mean "
          "{NB-8b35081-swift-mean|.3f}).",
          device="Mac (inferred from the `swift test` log)", model="Qwen3-0.6B; quantized variant labelled "
          "'P4G32 / Head P3 / Emb P6 post' in the note",
          config="neuralmagic/LLM_compression_calibration, 100 requested, 94 scored", unit="perplexity",
          evidence=["NB-8b35081-torch-median", "NB-8b35081-torch-mean", "NB-8b35081-swift-median",
                    "NB-8b35081-swift-mean", "PPL-017", "PPL-018"],
          refs=["data/tidy/perplexity_swift_run_log.csv (100 rows, 94 scored)", "excerpt:perplexity-evaluate-at-2025-08-30",
                "excerpt:perplexity-swift-timeout-at-2025-08-30", "excerpt:package-test-meta-at-2025-08-26"],
          caveats=[C_CALIB, C_PPL_METHOD,
                   "6 of 100 conversations are missing: the Swift test exceeded its 60 s limit on them (they include "
                   "the longest ones; scored conversations have 80-1021 tokens)",
                   "the label of the quantized variant comes from the hand note; the Swift test's model directory at "
                   "that date was named '0.6B-P4-G32-headP3'",
                   "the gap mixes two effects that were not separated: quantization and PyTorch-vs-Core ML numerics"])
    claim("perplexity-note-table", "perplexity", "measurement", "quotable-with-caveat", "hand-recorded",
          "Median / mean perplexities typed in the note for Qwen3-0.6B: unquantized PyTorch {PPL-004|.3f} / "
          "{PPL-005|.3f}; 8-bit palettized (PyTorch) {PPL-040|.3f} / {PPL-041|.3f}; 4-bit grouped (G32) with 4-bit "
          "head and embeddings (PyTorch) {PPL-029|.3f} / {PPL-030|.3f}; the same with a grouped head (PyTorch) "
          "{PPL-036|.3f} / {PPL-037|.3f}; 4-bit grouped with 3-bit head and 6-bit embeddings (PyTorch) "
          "{PPL-024|.3f} / {PPL-025|.3f}.",
          device="development Mac (PyTorch)", model="Qwen3-0.6B variants",
          config="neuralmagic/LLM_compression_calibration, max_samples=100", unit="perplexity",
          evidence=["PPL-004", "PPL-005", "PPL-040", "PPL-041", "PPL-029", "PPL-030", "PPL-036", "PPL-037", "PPL-024",
                    "PPL-025", "NB-16640e0-median", "NB-16640e0-mean", "NB-ec4eae1-median", "NB-ec4eae1-mean",
                    "NB-94900a8-median", "NB-94900a8-mean"],
          refs=["excerpt:perplexity-data-loading", "excerpt:perplexity-evaluate"],
          caveats=[C_CALIB, C_PPL_METHOD, C_PPL_N,
                   "the unquantized reference differs between runs ({PPL-004|.3f} here, {NB-8b35081-torch-median|.3f} "
                   "in the paired run), which shows that the scored subsets differ; differences of a few tenths "
                   "between rows are within that spread",
                   "the 8-bit row is lower than the unquantized row, again within that spread",
                   "three of the rows are confirmed by notebook outputs stored in git (NB-* evidence); the others "
                   "exist only as typed"])
    claim("perplexity-swift-vs-torch-gap", "perplexity", "measurement", "quotable-with-caveat", "hand-recorded",
          "For the same quantized checkpoint the Swift / Core ML runtime scores worse than the PyTorch "
          "re-implementation: {PPL-032|.3f} vs {PPL-029|.3f} median ({PPL-033|.3f} vs {PPL-030|.3f} mean) for "
          "4-bit grouped with 4-bit head; {PPL-017|.3f} vs {PPL-024|.3f} median ({PPL-018|.3f} vs {PPL-025|.3f} mean) "
          "for 3-bit head and 6-bit embeddings.",
          device="Mac", model="Qwen3-0.6B variants", unit="perplexity",
          evidence=["PPL-032", "PPL-029", "PPL-033", "PPL-030", "PPL-017", "PPL-024", "PPL-018", "PPL-025"],
          caveats=[C_CALIB, C_PPL_METHOD, C_PPL_N,
                   "the Swift runs drop conversations that exceed the test time limit, the PyTorch runs do not, so the "
                   "two columns are not guaranteed to cover the same conversations",
                   "the cause of the gap was not investigated in any note"])
    claim("perplexity-no-held-out", "perplexity", "absence", "do-not-quote", "machine-recorded",
          "Any statement that the quantized models were evaluated on held-out data, or any quality-loss figure "
          "presented as generalisation.",
          refs=["excerpt:calibration-dataset-loader", "excerpt:palettizer-calibration-config",
                "excerpt:perplexity-data-loading",
                "VSQuant/w8a8New.ipynb cell 4 (calibration on train[:512] of the same dataset; notebook not copied "
                "because it contains credentials)"],
          reason="the evaluation conversations are a prefix of the calibration split; no held-out evaluation exists")
    claim("perplexity-superseded-openassistant", "perplexity", "conflict", "do-not-quote", "hand-recorded",
          "The earlier OpenAssistant figures (0.6B mean {PPLH-005}, median {PPLH-008}; 1.7B mean {PPLH-026}, median "
          "{PPLH-029}).",
          evidence=["PPLH-005", "PPLH-008", "PPLH-026", "PPLH-029"],
          reason="superseded: produced with an earlier method (plain 'User:/Assistant:' text truncated at 2000 "
                 "characters) and deleted from the note by the author on 2025-08-30; kept in data/raw/AneFactory/history "
                 "for completeness only")
    claim("perplexity-log-timings-not-performance", "perplexity", "conflict", "do-not-quote", "machine-recorded",
          "The 94 `secondsToSecondToken` values (5.0 s to 54.7 s) printed in the log of the paired perplexity run.",
          refs=["data/tidy/perplexity_swift_run_log.csv", "data/raw/AneFactory/perplexity.ipynb.outputs.md"],
          reason="debug build that writes every logit to a JSON file inside the timed interval; these are artefacts of "
                 "the evaluation harness, not runtime performance")

    # ------------------------------------------------------------------ xcode
    x = "XR-iphone4LayerReposrts-"
    m = "XR-mac16LayerReports-"
    claim("xcode-iphone-4layer-predict", "xcode", "measurement", "quotable-with-caveat", "machine-recorded",
          "Xcode performance reports, iPhone 14 Pro Max, 4-layer fp16 slice, steady-state median prediction: "
          "{%s1-prediction_latency_steady_median|ms.2f} ms at 1 token, {%s4-prediction_latency_steady_median|ms.2f} ms "
          "at 4, {%s64-prediction_latency_steady_median|ms.2f} ms at 64, "
          "{%s128-prediction_latency_steady_median|ms.2f} ms at 128, {%s256-prediction_latency_steady_median|ms.2f} ms "
          "at 256 (117 samples each) and {%s2048-prediction_latency_median_all_samples|ms.1f} ms at 2048 tokens "
          "(median of only {%s2048-prediction_sample_count} samples)." % ((x,) * 7),
          device="iPhone 14 Pro Max, iOS 18.3.2", model="not named (Llama-3.2-1B-like, hidden 2048, fp16), 4 layers",
          config="compute units: all; 3 iterations x 3 loads x 40 predictions", unit="ms (converted from s)",
          evidence=[x + "1-prediction_latency_steady_median", x + "4-prediction_latency_steady_median",
                    x + "64-prediction_latency_steady_median", x + "128-prediction_latency_steady_median",
                    x + "256-prediction_latency_steady_median", x + "2048-prediction_latency_median_all_samples",
                    x + "2048-prediction_sample_count"],
          caveats=[C_EARLY, C_XUNIT, "a 4-layer slice of a 16-layer model, not a whole model",
                   "the 2048-token report is incomplete (41 of 120 samples)"])
    claim("xcode-iphone-decode-with-state", "xcode", "measurement", "quotable-with-caveat", "machine-recorded",
          "Xcode performance reports, iPhone 14 Pro Max, one-token decode step against a 2047-position key cache held "
          "in Core ML state: {XR-4Layer2048Cache1-prediction_latency_steady_median|ms.2f} ms for 4 layers and "
          "{XR-8Layer2048Cache1-prediction_latency_steady_median|ms.2f} ms for 8 layers (steady-state medians of 117 "
          "samples).",
          device="iPhone 14 Pro Max, iOS 18.3.2", model="not named (Llama-3.2-1B-like, fp16), 4 and 8 layers",
          config="compute units: all", unit="ms (converted from s)",
          evidence=["XR-4Layer2048Cache1-prediction_latency_steady_median",
                    "XR-8Layer2048Cache1-prediction_latency_steady_median",
                    "XR-4Layer2048Cache1-model_size", "XR-8Layer2048Cache1-model_size"],
          caveats=[C_EARLY, C_XUNIT, "layer slices, not a whole model; the 8-layer model also carries a value cache"])
    claim("xcode-mac-16layer-predict", "xcode", "measurement", "quotable-with-caveat", "machine-recorded",
          "Xcode performance reports, iMac, full 16-layer fp16 stack, steady-state median prediction: "
          "{%s4-prediction_latency_steady_median|ms.1f} ms at 4 tokens, {%s32-prediction_latency_steady_median|ms.1f} ms "
          "at 32, {%s64-prediction_latency_steady_median|ms.1f} ms at 64, "
          "{%s256unCachedDecoders-prediction_latency_steady_median|ms.1f} ms at 256; "
          "{%s2048-prediction_latency_median_all_samples|ms.0f} ms at 2048 tokens from only "
          "{%s2048-prediction_sample_count} samples." % ((m,) * 6),
          device="iMac, macOS 15.3.1", model="not named (Llama-3.2-1B-like, hidden 2048, fp16), 16 layers",
          config="compute units: all", unit="ms (converted from s)",
          evidence=[m + "4-prediction_latency_steady_median", m + "32-prediction_latency_steady_median",
                    m + "64-prediction_latency_steady_median", m + "256unCachedDecoders-prediction_latency_steady_median",
                    m + "2048-prediction_latency_median_all_samples", m + "2048-prediction_sample_count",
                    m + "128-prediction_latency_median_all_samples", m + "128-prediction_sample_count"],
          caveats=[C_EARLY, C_XUNIT, C_M3, "the 128-token report is incomplete (114 samples) and the 2048-token report "
                   "has 4 samples"])
    claim("xcode-first-load-vs-repeat-load", "xcode", "measurement", "quotable-with-caveat", "machine-recorded",
          "Xcode performance reports: the first load of each iteration takes tens of seconds while repeat loads take "
          "a fraction of a second. iPhone 14 Pro Max, 4-layer slice with a 2047-position cache: "
          "{XR-4Layer2048Cache1-first_load_of_iteration_min|.1f}-{XR-4Layer2048Cache1-first_load_of_iteration_max|.1f} s "
          "first, {XR-4Layer2048Cache1-repeat_load_min|.3f}-{XR-4Layer2048Cache1-repeat_load_max|.3f} s repeat; "
          "8 layers {XR-8Layer2048Cache1-first_load_of_iteration_min|.1f}-"
          "{XR-8Layer2048Cache1-first_load_of_iteration_max|.1f} s first, "
          "{XR-8Layer2048Cache1-repeat_load_min|.3f}-{XR-8Layer2048Cache1-repeat_load_max|.3f} s repeat. iMac, 16 "
          "layers at 4 tokens: {%s4-first_load_of_iteration_min|.1f}-{%s4-first_load_of_iteration_max|.1f} s first, "
          "{%s4-repeat_load_min|.3f}-{%s4-repeat_load_max|.3f} s repeat." % ((m,) * 4),
          device="iPhone 14 Pro Max, iOS 18.3.2; iMac, macOS 15.3.1", model="not named (Llama-3.2-1B-like, fp16)",
          unit="s (inferred)",
          evidence=["XR-4Layer2048Cache1-first_load_of_iteration_min", "XR-4Layer2048Cache1-first_load_of_iteration_max",
                    "XR-4Layer2048Cache1-repeat_load_min", "XR-4Layer2048Cache1-repeat_load_max",
                    "XR-8Layer2048Cache1-first_load_of_iteration_min", "XR-8Layer2048Cache1-first_load_of_iteration_max",
                    "XR-8Layer2048Cache1-repeat_load_min", "XR-8Layer2048Cache1-repeat_load_max",
                    m + "4-first_load_of_iteration_min", m + "4-first_load_of_iteration_max",
                    m + "4-repeat_load_min", m + "4-repeat_load_max"],
          caveats=[C_EARLY, C_XUNIT,
                   "that the slow first load is the on-device (ANE) compilation and the fast ones are cache hits is an "
                   "interpretation; the report only numbers the loads",
                   "first-load times are erratic across reports and do not order by sequence length (iPhone 4-layer "
                   "slices: as little as {XR-iphone4LayerReposrts-256-first_load_of_iteration_min|.1f} s at 256 tokens "
                   "but up to {XR-iphone4LayerReposrts-64-first_load_of_iteration_max|.1f} s at 64 tokens)",
                   "in two iMac reports even later loads took one to two minutes "
                   "(up to {XR-mac16LayerReports-32-repeat_load_max|.1f} s at 32 tokens and "
                   "{XR-mac16LayerReports-2048-repeat_load_max|.1f} s at 2048)"])
    claim("xcode-compile-time", "xcode", "measurement", "quotable-with-caveat", "machine-recorded",
          "The Core ML compile step itself (.mlpackage to .mlmodelc) is short in the Xcode reports: "
          "{XR-4Layer2048Cache1-compile_min|.2f}-{XR-4Layer2048Cache1-compile_max|.2f} s for a 4-layer slice and "
          "{XR-8Layer2048Cache1-compile_min|.2f}-{XR-8Layer2048Cache1-compile_max|.2f} s for 8 layers on the iPhone, "
          "{%s4-compile_min|.2f}-{%s4-compile_max|.2f} s for 16 layers on the iMac." % ((m,) * 2),
          device="iPhone 14 Pro Max; iMac", model="not named (Llama-3.2-1B-like, fp16)", unit="s (inferred)",
          evidence=["XR-4Layer2048Cache1-compile_min", "XR-4Layer2048Cache1-compile_max",
                    "XR-8Layer2048Cache1-compile_min", "XR-8Layer2048Cache1-compile_max",
                    m + "4-compile_min", m + "4-compile_max"],
          caveats=[C_EARLY, C_XUNIT, "this is not the device-specific Neural Engine compilation, which happens at "
                   "first load"])
    claim("xcode-all-ops-prefer-ane", "xcode", "measurement", "quotable-with-caveat", "machine-recorded",
          "In the Xcode reports every operation that has a device assignment prefers the Neural Engine: "
          "{XR-4Layer2048Cache1-ops_preferred_neural_engine} of {XR-4Layer2048Cache1-ops_with_device_usage} (iPhone, "
          "4 layers), {XR-8Layer2048Cache1-ops_preferred_neural_engine} of {XR-8Layer2048Cache1-ops_with_device_usage} "
          "(8 layers), {%s64-ops_preferred_neural_engine} of {%s64-ops_with_device_usage} (iMac, 16 layers). The one "
          "exception in 15 reports is a single operation preferred on the CPU in the iMac 4-token report "
          "({%s4-ops_preferred_cpu} of {%s4-ops_with_device_usage})." % ((m,) * 4),
          device="iPhone 14 Pro Max; iMac", model="not named (Llama-3.2-1B-like, fp16)", unit="operations",
          evidence=["XR-4Layer2048Cache1-ops_preferred_neural_engine", "XR-4Layer2048Cache1-ops_with_device_usage",
                    "XR-8Layer2048Cache1-ops_preferred_neural_engine", "XR-8Layer2048Cache1-ops_with_device_usage",
                    m + "64-ops_preferred_neural_engine", m + "64-ops_with_device_usage",
                    m + "4-ops_preferred_cpu", m + "4-ops_with_device_usage"],
          refs=["data/perf-reports/summary_ops.csv (per-operator counts for all 15 reports)"],
          caveats=[C_EARLY, "'preferred device' is Core ML's placement plan as shown by Xcode, not a trace of where "
                   "each operation actually executed",
                   "constants and other bookkeeping operations carry no device assignment and are not counted",
                   "no such report exists for the final Qwen3 models"])

    claim("limits-undecoded-values", "limits", "conflict", "do-not-quote", "hand-recorded",
          "Values whose meaning could not be decoded: the bare lines '27, 94' and '27, 93'; '1layer load o: {ST2-155}'; "
          "and '10 tokens: {SD-001}' at the top of speeddata.md.",
          evidence=["ST2-137", "ST2-138", "ST2-155", "SD-001"],
          reason="no label, heading or unit identifies what was measured (data/tidy/undecoded.csv; data/README.md, "
                 "'Not decoded')")

    # ----------------------------------------------------------------- absent
    claim("absent-iphone-ane-end-to-end", "absent", "absence", "quotable", "machine-recorded",
          "No end-to-end tokens/s or TTFT of the VectorSpace Neural Engine runtime on any iPhone was recorded. iPhone "
          "evidence consists of per-chunk latencies, load outcomes and MLX-baseline screenshots only.",
          evidence=["SHOT-iPhone14-0.6B-MLX-tps", "SHOT-iPhone16-0.6B-MLX-tps", "ST2-059-E64"],
          refs=["data/screenshots/README.md (all four iPhone screenshots are MLX)",
                "data/tidy/end_to_end.csv (no row with an iPhone device and the VectorSpace runtime)"],
          caveats=["a statement about the records, established by searching the notes, the screenshots folder and the "
                   "git histories for this ledger",
                   "any iPhone tokens/s derived from chunk latencies would be an estimate, not a measurement"])
    claim("absent-energy", "absent", "absence", "quotable", "machine-recorded",
          "No energy, power, battery or thermal measurement exists anywhere in the project records.",
          refs=["search of all six repositories for powermetrics / joule / watt / energy / battery / thermalState "
                "(performed for this ledger): the only hits are speech-synthesis 'energy' tokens and marketing text"],
          caveats=["a statement about the records; absence of evidence, not evidence of any energy behaviour"])
    claim("absent-marketing-energy-one-fifth", "absent", "conflict", "do-not-quote", "hand-recorded",
          "The marketing draft's assertion that energy consumption is one fifth (of an unnamed baseline).",
          refs=["VectorSpaceAppScreenshots/nominations.md lines 7 and 69 (marketing draft; deliberately not copied)"],
          reason="no energy measurement of any kind exists (claim absent-energy)")
    claim("absent-accuracy-benchmark", "absent", "absence", "quotable", "machine-recorded",
          "No task-accuracy benchmark result exists: a notebook runs an MMLU evaluation of the unquantized "
          "Qwen/Qwen3-0.6B checkpoint, but no score is stored in it and the results file was not committed.",
          refs=["data/raw/AneFactory/benchmark.ipynb.outputs.md"],
          caveats=["perplexity on the calibration distribution is the only quality signal in the records"])
    claim("absent-repetitions", "absent", "absence", "quotable", "machine-recorded",
          "Outside the 15 Xcode reports no measurement was repeated as an experiment; the notes hold only incidental "
          "duplicates (two compile times with five enumerated shapes, 1474 and 1577; two pressure counts under one "
          "label, 3 and 1); apart from the stored cell outputs of the one paired perplexity run (perplexity.ipynb, a "
          "per-conversation log), no raw log exists, and every other hand-typed figure is one reading.",
          refs=["data/raw/AneFactory/speedTest.md", "data/raw/AneFactory/speedTest2.md",
                "data/raw/AneFactory/speedTestP.md", "data/perf-reports/samples.csv"],
          caveats=["the tester app averages 50 predictions and Xcode reports a median, so individual figures may be "
                   "internally averaged, but none was repeated as an experiment"])


# ----------------------------------------------------------------------------
def load_tidy() -> dict[str, dict]:
    rows = {}
    for path in sorted(glob.glob(os.path.join(DATA, "tidy", "*.csv"))):
        with open(path, encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if "value_raw" not in row:
                    continue
                row["_file"] = "data/tidy/" + os.path.basename(path)
                if row["id"] in rows:
                    raise SystemExit(f"duplicate tidy id {row['id']}")
                rows[row["id"]] = row
    return rows


def excerpt_lines() -> dict[str, int]:
    out = {}
    with open(os.path.join(DATA, "raw", "excerpts.md"), encoding="utf-8") as handle:
        for number, text in enumerate(handle.read().split("\n"), 1):
            if text.startswith("## "):
                out[text[3:].strip()] = number
    return out


PLACEHOLDER = re.compile(r"\{([^{}|]+)(?:\|([^{}]+))?\}")


def render(text: str, tidy: dict, used: list, derived: list) -> str:
    def value_of(tid: str) -> float:
        if tid not in tidy:
            raise SystemExit(f"unknown tidy id in claim text: {tid}")
        if tidy[tid]["value"] == "":
            raise SystemExit(f"tidy id {tid} has no numeric value")
        return float(tidy[tid]["value"])

    def sub(match: re.Match) -> str:
        expr, fmt = match.group(1), match.group(2)
        if "/" in expr:
            a, b = expr.split("/")
            result = format(value_of(a) / value_of(b), fmt or ".2f")
            for tid in (a, b):
                if tid not in used:
                    used.append(tid)
            derived.append({"expression": f"{a} / {b}", "value": result})
            return result
        if expr not in used:
            used.append(expr)
        if fmt is None:
            value_of(expr)
            return tidy[expr]["value"]
        if fmt.startswith("ms"):
            result = format(value_of(expr) * 1000, fmt[2:])
            derived.append({"expression": f"{expr} * 1000 (s -> ms), rounded", "value": result})
            return result
        result = format(value_of(expr), fmt)
        if result != tidy[expr]["value"]:
            derived.append({"expression": f"{expr} rounded", "value": result})
        return result

    return PLACEHOLDER.sub(sub, text)


def build() -> list[dict]:
    tidy = load_tidy()
    excerpts = excerpt_lines()
    topic_ids = [t for t, _ in TOPICS]
    out, seen = [], set()
    for c in CLAIMS:
        if c["id"] in seen:
            raise SystemExit(f"duplicate claim id {c['id']}")
        seen.add(c["id"])
        if c["status"] not in STATUSES or c["strength"] not in STRENGTHS or c["kind"] not in KINDS:
            raise SystemExit(f"{c['id']}: bad status/strength/kind")
        if c["topic"] not in topic_ids:
            raise SystemExit(f"{c['id']}: bad topic")
        if c["status"] == "do-not-quote" and not c["reason"]:
            raise SystemExit(f"{c['id']}: do-not-quote needs a reason")
        if c["status"] == "quotable-with-caveat" and not c["caveats"]:
            raise SystemExit(f"{c['id']}: quotable-with-caveat needs caveats")
        used, derived = [], []
        statement = render(c["statement"], tidy, used, derived)
        caveats = [render(text, tidy, used, derived) for text in c["caveats"]]
        for tid in c["evidence"]:
            if tid not in tidy:
                raise SystemExit(f"{c['id']}: unknown evidence id {tid}")
            if tid not in used:
                used.append(tid)
        raw_refs = []
        for ref in c["refs"]:
            if ref.startswith("excerpt:"):
                name = ref[len("excerpt:"):]
                if name not in excerpts:
                    raise SystemExit(f"{c['id']}: unknown excerpt {name}")
                raw_refs.append(f"data/raw/excerpts.md:{excerpts[name]} (## {name})")
            else:
                raw_refs.append(ref)
        values, evidence_rows = [], []
        for tid in used:
            row = tidy[tid]
            values.append({"evidence_id": tid, "value": row["value"], "value_raw": row["value_raw"],
                           "unit": row["unit"], "unit_certainty": row["unit_certainty"]})
            evidence_rows.append({"id": tid, "tidy_file": row["_file"], "raw": row["raw_copy"],
                                  "original": f"{row['source_file']}:{row['source_lines']}",
                                  "date": row["commit_date"]})
        out.append({
            "id": c["id"], "topic": c["topic"], "kind": c["kind"], "status": c["status"],
            "reason": c["reason"], "strength": c["strength"], "statement": statement,
            "values": values, "derived_values": derived, "unit": c["unit"], "device": c["device"],
            "model": c["model"], "config": c["config"],
            "evidence": {"tidy_ids": used, "rows": evidence_rows, "raw": raw_refs},
            "caveats": caveats,
        })
    return out


def write_ledger(claims: list[dict]) -> None:
    lines = [
        "# Evidence ledger", "",
        "Generated by `scripts/build_claims.py` from `claims.json`; do not edit by hand.",
        "Every number below is filled in from `tidy/*.csv`, whose values are cut out of the cited line of `raw/`.",
        "To check a number: find its evidence id in the claim, open the listed `raw` location.", "",
        "Status: **quotable** = may be printed as stated; **quotable-with-caveat** = may be printed only together "
        "with the listed caveats (at least the first two); **do-not-quote** = must not appear as a result.", "",
        "Strength: *machine-recorded* (written by a tool into a file kept in git), *hand-recorded* (typed by the "
        "author into a note or comment), *screenshot* (read off an image).", "",
    ]
    counts = {s: sum(1 for c in claims if c["status"] == s) for s in STATUSES}
    lines += [f"{len(claims)} claims: {counts['quotable']} quotable, {counts['quotable-with-caveat']} "
              f"quotable-with-caveat, {counts['do-not-quote']} do-not-quote.", "", "## Index", "",
              "| id | status | strength | topic |", "|---|---|---|---|"]
    names = dict(TOPICS)
    for topic, _ in TOPICS:
        for c in claims:
            if c["topic"] == topic:
                lines.append(f"| [`{c['id']}`](#{c['id']}) | {c['status']} | {c['strength']} | {names[topic]} |")
    lines.append("")
    for topic, title in TOPICS:
        group = [c for c in claims if c["topic"] == topic]
        if not group:
            continue
        lines += [f"## {title}", ""]
        for c in group:
            lines += [f"### {c['id']}", "", f"**{c['status']}** · {c['strength']} · {c['kind']}", "", c["statement"], ""]
            if c["reason"]:
                lines += [f"Why not: {c['reason']}", ""]
            meta = [(k, c[k]) for k in ("device", "model", "config", "unit") if c[k]]
            if meta:
                lines += ["; ".join(f"{k}: {v}" for k, v in meta) + ".", ""]
            if c["caveats"]:
                lines.append("Caveats:")
                lines += [f"- {text}" for text in c["caveats"]]
                lines.append("")
            if c["evidence"]["rows"]:
                lines += ["| evidence id | value (as written) | unit | raw location | recorded (commit or file date) |", "|---|---|---|---|---|"]
                value_by_id = {v["evidence_id"]: v for v in c["values"]}
                for row in c["evidence"]["rows"]:
                    v = value_by_id[row["id"]]
                    unit = v["unit"] + (f" ({v['unit_certainty']})" if v["unit_certainty"] else "")
                    shown = v["value_raw"].replace("|", "\\|")
                    lines.append(f"| `{row['id']}` | {shown} | {unit} | `{row['raw']}` | {row['date']} |")
                lines.append("")
            if c["derived_values"]:
                lines.append("Derived: " + "; ".join(f"{d['expression']} = {d['value']}" for d in c["derived_values"]) + ".")
                lines.append("")
            if c["evidence"]["raw"]:
                lines.append("Further evidence:")
                lines += [f"- {ref}" for ref in c["evidence"]["raw"]]
                lines.append("")
    with open(os.path.join(DATA, "LEDGER.md"), "w", encoding="utf-8") as handle:
        handle.write("\n".join(lines).rstrip() + "\n")


def main() -> int:
    define_claims()
    claims = build()
    document = {
        "schema": {
            "status": list(STATUSES), "strength": list(STRENGTHS), "kind": list(KINDS),
            "note": "values[].value is the author's figure as recorded in tidy/*.csv; derived_values are computed by "
                    "scripts/build_claims.py; evidence.rows[].raw is file:line(s) under data/",
        },
        "topics": [{"id": t, "title": title} for t, title in TOPICS],
        "claims": claims,
    }
    with open(os.path.join(DATA, "claims.json"), "w", encoding="utf-8") as handle:
        json.dump(document, handle, indent=1, ensure_ascii=False)
        handle.write("\n")
    write_ledger(claims)
    counts = {s: sum(1 for c in claims if c["status"] == s) for s in STATUSES}
    print(f"{len(claims)} claims {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
