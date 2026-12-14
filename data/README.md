# data/ — evidence ledger

Everything the VectorSpace project ever measured, in one place, with a path from
each number back to the line where the author wrote it down.

No measurement was made for this release. The author decided to publish only what
already existed in the private development repositories. This directory copies
those records, tidies them, and says plainly how far each one can be trusted.

## What is here

| Path | Content |
|---|---|
| `LEDGER.md` | Human-readable list of every claim the paper may (or must not) print, grouped by topic. Start here. |
| `claims.json` | The same claims, machine-readable: statement, values, device, model, evidence ids, strength, caveats, status. |
| `tidy/*.csv` | One row per measurement (636 rows) with unit, device and model each labelled `stated`, `inferred` or `unknown`. |
| `raw/` | Verbatim copies of the author's notes, superseded versions from git history, labelled source-code excerpts, and the text outputs stored in two notebooks. `raw/README.md` lists the origin of each file. |
| `perf-reports/` | 15 Xcode Core ML performance reports (April 2025) with device identifiers removed, plus generated summaries. |
| `screenshots/` | The eight chat-UI screenshots that carry an end-to-end number, and the one Instruments screenshot that identifies the Mac's chip. |
| `scripts/` | Standard-library Python that produced everything above and a validator that re-checks it. |

`tidy/` files: `end_to_end.csv` (33 rows), `op_timings.csv` (97), `attention_variants.csv` (71),
`palettization_timing.csv` (27), `layer_scaling.csv` (25), `load_and_compile.csv` (37), `memory.csv` (64),
`load_limits.csv` (41), `perplexity.csv` (30), `xcode_reports.csv` (207), `undecoded.csv` (4), and
`perplexity_swift_run_log.csv` (100 conversations of the one paired perplexity run; its own columns).

## Tracing a number in under a minute

1. Find the sentence in `LEDGER.md` (or the claim in `claims.json`).
2. Each number has an evidence id, for example `ST-012`, and next to it a raw location, for example
   `data/raw/AneFactory/speedTest.md:1,12`.
3. Open that file at the last line number given (earlier numbers are the headings the line depends on).
   The digits in the claim are the digits on that line.

Evidence ids encode the source: `ST-` speedTest.md, `ST2-` speedTest2.md, `STP-` speedTestP.md, `PPL-` perplexity.md,
`SD-` speeddata.md, each followed by the line number; `STH-`/`ST2H-`/`PPLH-` superseded versions in `raw/AneFactory/history/`;
`CONV-` a comment in converter.py; `NB-<commit>-` a stored notebook output; `SHOT-` a screenshot; `XR-` an Xcode report.

Numbers are never typed into the scripts. `build_tidy.py` cuts each value out of the cited raw line with a regular
expression and aborts if it is not there; `build_claims.py` fills claim sentences from the tidy tables. The only
hand-transcribed values are the 16 numbers read off the eight screenshots (`screenshots/MANIFEST.csv`).

## How the measurements were made

- By the author alone, during development, between April and October 2025, as working notes, not as an experiment.
- Typed by hand into markdown files, one reading per configuration. No repetitions, no variance, no logs, with two
  exceptions: the 15 Xcode reports (3 iterations x 3 loads x 40 predictions each) and the cell outputs stored in
  `perplexity.ipynb`.
- Devices: an iPhone 14 Pro Max (iOS 18.3.2) and an iMac (macOS 15.3.1) are recorded by the April Xcode reports.
  The notes say only "iPhone 14", "iPhone", "mac" or "Imac". The iMac is identified as an M3 machine by a single
  Instruments screenshot (`screenshots/instruments-trace-M3.png`). OS versions for the July to October measurements
  are not recorded. An "iPhone16" appears only in two MLX baseline screenshots.
- Software: iOS 18 / macOS 15 deployment targets. The April reports were made from models converted with
  coremltools 8.2 (stored in the model metadata); the July converter snapshot pins coremltools 8.3.0
  (`raw/excerpts.md`, `pinned-coremltools-version`). No note records the version it was made with.
- Models: an early Llama-3.2-1B-like fp16 stack (April reports; not named in them), then Qwen3-0.6B and Qwen3-4B
  building blocks and chunks (July to September notes), and Qwen3-0.6B variants for perplexity.

## Units and tools

**U1. Latencies in the hand notes have no unit; they are read as milliseconds per prediction.** Evidence: the author's
tester app multiplies elapsed seconds by 1000 and labels the result "ms" (`raw/excerpts.md`, `tester-timing-ms`,
`tester-timing-label`); figures prefixed "App" come from it and sit beside un-prefixed figures of the same size
(18.91 vs App 18.35, `raw/AneFactory/speedTest.md:219,221`; 5.74 vs App 5.77, `:222-223`; 23.8 vs App 25.00, `:249-250`).
Every such row has `unit_certainty=inferred`.

**U2. The tool behind un-prefixed figures is not written.** They are presumed to be medians from Xcode's Core ML
performance report: the author used that tool in April, the notes select compute units the way that tool does
(CPU / NE / GPU), and one line refers to an "NE report" (`speedTest.md:92`). "App" figures are the tester app's mean of
50 consecutive predictions after one warm-up prediction (the app's label says "20 runs"; the loop runs 50). The tester
app is iOS-only, so an "App" figure implies an iPhone or iPad.

**X1. The Xcode report JSON has no unit field.** Samples are read as seconds: compile samples are about 0.3 to 1 and
first loads 11 to 166, which is only plausible in seconds, and the predict samples then match the millisecond medians
Xcode displays.

**X2. "First load" and "repeat load".** Each report has 3 iterations of compile, 3 loads and 40 predictions. The first
load of an iteration is tens of seconds, the next two a fraction of a second. Reading the first as the device-specific
(Neural Engine) compilation and the others as cache hits is an interpretation; the report only numbers them.
"Steady-state median" in `perf-reports/summary.csv` excludes the first prediction of each iteration and is computed only
for complete reports (120 samples).

Other unit decisions, each flagged in the `notes` column: "225k" style first-load figures are read as milliseconds;
"compileTime" 496 to 1852 as milliseconds; nine-digit memory figures as bytes; `Load` / `cachedLoad` figures have unit
`unknown`.

## Metric definitions

**M1. "TTFT" is time to the first generated token.** In the runtime it is `VSTimer.secondsToSecondToken`: the timestamp
of the first token delivered to the consumer, which is the token produced by the prefill pass, minus the time the
response was requested (`raw/excerpts.md`, `vstimer-current`; in the 2025 history the timestamp is taken in the token
iterator for every delivered token, the first included). It excludes model loading and compilation. Despite the name
("second token"), it times the first token. (Corrected on 2026-12-14; earlier versions of this file said "first
decode-phase token".)

**M2. tokens/s is 1 / mean inter-token interval.** Until 2025-11-10 the mean ran over all generated tokens
(`vstimer-before-2025-11-10`, `timer-at-2025-07-30`). Since commit 3cd7a1e (2025-11-10) the first 10 tokens are skipped
when more than 13 timestamps exist (`vstimer-current`). The context-length table (July 2025) used the old rule; for the
undated Mac screenshots the rule is unknown.

**M3. MLX baseline numbers use a different clock.** They are produced by the app's MLX backend, not by `VSTimer`. The
app repository is not part of this release, so this statement rests on the author's earlier code analysis and was not
re-verified here. Treat VectorSpace-vs-MLX ratios as indicative.

## Perplexity method

**P1. Data.** `neuralmagic/LLM_compression_calibration`, `train` split, the first `max_samples` (100) conversations
(`raw/excerpts.md`, `perplexity-data-loading`).

**P2. Score.** Each conversation is rendered with the Qwen chat template (thinking disabled), the trailing template
tokens are dropped, and exp(mean cross-entropy) is computed per conversation; the notes then report the median and the
mean over conversations (`perplexity-evaluate`). This is not comparable with corpus perplexity on WikiText or similar.

**P3. Runtimes.** "torch" / "Torch" / "In Pytorch" rows are PyTorch: either the unquantized Hugging Face model or the
PyTorch re-implementation of the converted graph loaded from a quantized checkpoint ("nemodel" mode). "Swift" rows run
the converted Core ML model through the Swift runtime with `swift test` on the Mac and read back its logits; conversations
on which the test exceeds its time limit are dropped (`perplexity-evaluate-at-2025-08-30`,
`perplexity-swift-timeout-at-2025-08-30`). Only one run is known to be paired on identical conversations: 94 of 100
(`tidy/perplexity_swift_run_log.csv`). For every other row the number of conversations scored is not recorded.

**P4. The evaluation set is the calibration set.** The palettizer was calibrated on the same dataset and split
(`calibration-dataset-loader`, `palettizer-calibration-config`; a calibration notebook that is not copied here because
it contains credentials uses `train[:512]`). The evaluated conversations are therefore a prefix of the calibration
data. No held-out evaluation exists.

## The pressure test (D-pressure)

Several notes count how many instances of a model "fit". The procedure is not described in the notes; it is
reconstructed from the tester app (`raw/excerpts.md`, `tester-pressure-load`, `tester-pressure-stepper`): a stepper
chooses 1 to 30 models, the app loads that many copies with CPU-and-Neural-Engine compute units, and the author
recorded the largest count that survived. A count of 30 is therefore a lower bound. Columns called "Fits", "memoryN",
"pressureN" and "Memory Load test", and bare integers under the heading "stack", are all read this way; only "Fits" and
"pressureN" make that reasonably explicit.

## Decoding key

| Shorthand | Meaning | Certainty | Evidence |
|---|---|---|---|
| `P64`, `P4000` | prefill model with an enumerated shape of that many tokens | inferred | column headers `P64, E64, P4000, E4000` (`speedTest2.md:58`); "Prefill, P4" vs "Ext, p6" (`speedTest.md:249-252`); "max P length" (`speedTest2.md:82`) |
| `E64`, `E16000` | "ext" (single-token decode) model whose cache/context shape is that many positions | inferred | same headers; "Assuming in Ext", "EXT: q Shape (1, 2048, 1, 1)" (`speedTest.md:33,71`) |
| `PE200` | both prefill and ext models enumerated at that size | inferred | "E1000 with P64" as the contrasting case (`speedTest2.md:73`) |
| `PE200/2000`, `PE64 E2000` | several enumerated shapes | inferred | usage in `speedTest2.md:144-148` |
| `S=8000`, `Seq 127` | sequence length | stated | `speedTest.md:1` "various seq Len"; `:238` |
| `S64` / `P64` in `speedTest2.md:5-33` | `P` = prefill; `S` is never defined (single-token/ext by elimination) | unknown | the 4000 rows of the first block look swapped relative to the other four blocks |
| `CPU`, `NE` / `ANE`, `GPU` | compute unit selected for the run | stated | `speedTest.md:1` "compute unit" |
| `App` | measured in the author's iOS tester app | inferred | U2 above |
| `FULL`, `full` | unquantized (fp16) weights | inferred | "450MB Full" vs "225MB P8" (`speedTest.md:18,24`) |
| `P8`, `p2` ... `p8`, `P4` | palettization with that many bits per weight | inferred | a 15000 x 15000 fp16 weight is 450 MB and 225 MB at 8 bits (`speedTest.md:16-24`); converter config `n_bits: 4` (`raw/excerpts.md`, `palettizer-calibration-config`) |
| `L4`, `l4`, `l8` (after a quantization label) | linear weight quantization with that many bits | inferred | heading "w8a8" (`speedTest2.md:100`); sequence `p4`, `l8`, `l4`, `l4a8`, `p4a8l8` (`:103-107`) |
| `a8`, `a16` | activation quantization with that many bits | inferred | "w8a8" = 8-bit weights, 8-bit activations |
| `11l`, `10l`, `1l`, `2l`, `4l`, `l2`, `l1` | number of layers (context decides between this and the previous two rows) | inferred | "9 layers" / "10l" used interchangeably (`speedTest2.md:41-46, 83-96`); "...l2" doubles time and memory (`speedTestP.md:21`) |
| `G32` | palettization granularity per grouped channel, group size 32 | inferred | group-size table (`speedTest2.md:187-196`); calibration notebooks set `per_grouped_channel`, `group_size=32` (not copied: contain credentials) |
| `Head P3`, `H4`, `H4G32` | LM-head palettization bits (and grouping) | inferred | label sequence in `perplexity.md:7-9, 27, 35` |
| `Emb P6`, `E4G32` | embedding-table palettization bits (and grouping) | inferred | same |
| `post` | post-training palettization rather than calibrated k-means | inferred | calibration notebooks use `PostTrainingPalettizer` for that step (not copied) |
| `-14` | Core ML load error code -14: the model failed to load | stated in code | `raw/excerpts.md`, `load-error-minus-14` |
| `o`, `original` | the original attention implementation (no head splitting) | inferred | "original" then "o" in consecutive blocks (`speedTest2.md:120,127,150`) |
| `splitSize=n`, `splitHeadSize=n`, `split=n`, bare `2:` / `4:` | attention computed on groups of n heads | stated | "split to 16 (splitSIze=1)" for 16 heads (`speedTest2.md:11`) |
| `stack` | per-head tensors stacked back into one tensor before the attention product | inferred | heading use (`speedTest2.md:131,141`; `speedTestP.md:3`); `torch.stack` of per-head caches in the converter's model code |
| `fusedscaled` | head-split variant using the fused scaled-dot-product-attention operator | inferred from the name | `speedTestP.md:9-10` |
| `w/H`, "with head" | LM head included in the chunk | stated | `speedTest2.md:42,114` |
| `unCached` | first load of a model on the device, before the compiled form is cached | inferred | converter comment "uncached load" (`raw/excerpts.md`, `converter-seqlen-comment`); X2 above |
| `k` (as in `225k`) | thousands (of milliseconds, inferred) | inferred | U-notes above |
| `>=6` | at least 6 (test stopped) | stated | as written |

## Not decoded

These are published as written and must not be interpreted in print (`tidy/undecoded.csv` and flagged rows):

- `option2`, `s1`, `a16 indexgame`, "production" shapes: labels of variants whose definition is not recorded.
- "3B 1L" and "1B full" in the wired-memory table (`speedTest2.md:159-161`): no 3B model is otherwise named.
- The second value of each memory pair (`a ; b`, `speedTest2.md:177-184`, `speedTestP.md:21-25`).
- The second number on each line of `speedTestP.md:3-22` (probably a load time; no label, no unit).
- `Load` / `cachedLoad` figures (`speedTest2.md:120-134`): unit unknown.
- The bare lines "27, 94" and "27, 93" (`speedTest2.md:137-138`) and "1layer load o: 26" (`:155`).
- "10 tokens: 67.75" (`speeddata.md:1`).
- The duplicated label "S=4000, CPU" (`speedTest.md:128-129`); the second is probably S=8000.
- Which attention figure the "App, MLP NE" / "App, NLP CPU" lines time (`speedTest.md:208-209`).

## Limitations

1. **Single readings.** Outside the Xcode reports nothing was repeated; apart from the stored outputs of the one
   paired perplexity run, no raw log exists. Differences of a few percent mean nothing.
2. **Units, devices and models are often not written.** Of the 357 hand-recorded rows with a value, 297 have an inferred
   unit, 21 an unknown one, 37 a stated one and 2 none (they record an outcome); the device is stated for 109 of the 403 hand-recorded rows and the model for
   30. The tidy tables label each case; claims inherit the labels.
3. **No end-to-end number for the Neural Engine runtime on an iPhone.** iPhone evidence is per-chunk latency, load
   outcomes and MLX baselines.
4. **End-to-end Mac numbers rest on screenshots identified only by file name** and on an undated note; for the 4B
   model the two disagree by a factor of three and neither may be quoted.
5. **The MLX comparison is not instrument-matched** (M3), the MLX model's quantization is not recorded, and the two
   backends were captured in different sessions.
6. **No energy, power or thermal measurement exists.**
7. **Perplexity was computed on the calibration data** (P4), on a per-conversation definition (P2), with unrecorded
   subsets for all but one run (P3). No task-accuracy benchmark was recorded.
8. **The machine-recorded reports describe an early architecture** (April 2025, Llama-3.2-1B-like, fp16, convolution
   and einsum), not the final Qwen3 pipeline. No Xcode report exists for the final models.
9. **Operator placement is a plan, not a trace.** "Preferred device" in an Xcode report is Core ML's assignment;
   "did not trigger ANE" in the notes is the author's observation, method unrecorded.
10. **Three different iPhone sequence-length ceilings are recorded** and one Mac figure is probably a typing error
    ("16834"); see the `limits-*` claims.
11. **Dates.** Note lines are dated by `git blame` (`raw/LINE_DATES.csv`); a commit date is an upper bound on when a
    line was written. Two repositories were archived in single commits dated 2026-08-29; for them the commit date says
    nothing about the measurement date.

## Regenerating and checking

```
python3 data/scripts/summarize_perf_reports.py   # perf-reports/summary*.csv, samples.csv
python3 data/scripts/build_tidy.py               # tidy/*.csv   (reads raw/, perf-reports/, screenshots/)
python3 data/scripts/build_claims.py             # claims.json, LEDGER.md
python3 data/scripts/validate_ledger.py          # independent consistency and privacy checks
```

All four need only the Python standard library and nothing outside `data/`. `import_raw.py` and
`sanitize_perf_reports.py` produced `raw/` and `perf-reports/` from the private repositories and cannot be re-run
without them; they are included so the edits are inspectable.

## Edits made for publication

Listed in `CHANGES.md`. In short: device identifiers and absolute paths were removed from the Xcode reports and from
notebook outputs; five lines of prompt text that the author had written for a coding assistant were removed from
`speedTestP.md`; nothing else in the notes was altered, and every removal is marked `[elided: reason]` in place.
