# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Build ``tests/results/audit_summary.csv`` from a pytest results table.

Usage (from ``converter/``)::

    ANEFACTORY_TEST_RESULTS=<results.json> pytest
    python tests/results/make_audit_summary.py <results.json> tests/results/audit_summary.csv "<session label>"

The machine line of the header comment describes the 2026-12-14 run; edit it
when transcribing a run made elsewhere.
"""
import csv
import json
import sys

src, dst, session_label = sys.argv[1], sys.argv[2], sys.argv[3]
rows = json.load(open(src))

PROMPTS = {
    "bucket64_short": (5, 8, [64]),
    "bucket64_long": (40, 8, [64]),
    "bucket128": (70, 8, [128]),
    "bucket256": (150, 8, [256]),
    "hop_64_to_128": (60, 10, [64, 128]),
    "hop_128_to_256": (124, 10, [128, 256]),
}
UNIT = {"cpu": "CPU_ONLY (prefill decoders CPU_AND_NE)", "ne": "CPU_AND_NE"}


def b(buckets):
    return "->".join(str(x) for x in buckets)


out = []
seen_sporadic = [r for r in rows if r.get("test") == "SPORADIC_COREML_MISMATCH"]
for r in rows:
    t = r.get("test")
    if t == "coreml_vs_hf" and r["config"].startswith("defaults"):
        n, steps, bk = PROMPTS[r["case"]]
        out.append(dict(section="1 default config vs HF", variant=r["config"], compute_unit=UNIT[r["units"]],
                        prompt_tokens=n, steps=steps, buckets=b(bk), reference="huggingface_fp32",
                        max_abs_logit_err=r["max_abs_logit_err"], forced_agree=r["forced_token_agreement"],
                        free_agree=r["free_run_token_agreement"], case=r["case"]))
    elif t == "torch_emulation_vs_hf":
        if r["config"] not in ("permuted", "original-mask"):
            continue
        n, steps, bk = PROMPTS[r["case"]]
        mk = r['config'].replace('-mask', '')
        out.append(dict(section=("1" if mk == "permuted" else "3") + f" float32 emulation vs HF (mask {mk})",
                        variant=f"torch fp32, mask {mk}",
                        compute_unit="PyTorch float32 (no Core ML)", prompt_tokens=n, steps=steps, buckets=b(bk),
                        reference="huggingface_fp32", max_abs_logit_err=r["max_abs_logit_err"],
                        forced_agree=r["forced_token_agreement"], free_agree="", case=r["case"]))
    elif t == "coreml_vs_hf":
        case = r["case"]
        n, steps, bk = PROMPTS[case] if case in PROMPTS else (None, None, None)
        if case == "hop_64_to_128" and r["config"].startswith("compiled"):
            n, steps, bk = PROMPTS[case]
        out.append(dict(section="2 variants vs HF", variant=r["config"], compute_unit=UNIT[r["units"]],
                        prompt_tokens=n, steps=steps, buckets=b(bk), reference="huggingface_fp32",
                        max_abs_logit_err=r["max_abs_logit_err"], forced_agree=r["forced_token_agreement"],
                        free_agree="", case=case))
    elif t == "cli":
        steps = int(r["forced_token_agreement"].split("/")[1])
        out.append(dict(section="2 variants vs HF", variant="CLI " + r["config"], compute_unit="CPU_AND_NE",
                        prompt_tokens=r["prompt_tokens"], steps=steps, buckets=b(r["buckets"]),
                        reference="huggingface_fp32", max_abs_logit_err=r["max_abs_logit_err"],
                        forced_agree=r["forced_token_agreement"], free_agree="", case=f"cli_{r['prompt_tokens']}"))
    elif t == "coreml_vs_emulation" and r["config"] == "original-mask+where":
        n, steps, bk = PROMPTS[r["case"]]
        out.append(dict(section="3 original mask vs HF", variant="original mask + where", compute_unit=UNIT[r["units"]],
                        prompt_tokens=n, steps=steps, buckets=b(bk), reference="huggingface_fp32",
                        max_abs_logit_err=r["max_abs_logit_err_vs_hf"], forced_agree=r["token_agreement_vs_hf"],
                        free_agree="", case=r["case"]))
        out.append(dict(section="3 original mask vs emulation", variant="original mask + where",
                        compute_unit=UNIT[r["units"]], prompt_tokens=n, steps=steps, buckets=b(bk),
                        reference="torch_emulation_fp32_same_algorithm",
                        max_abs_logit_err=r["max_abs_logit_err_vs_emulation"], forced_agree="", free_agree="",
                        case=r["case"]))
    elif t == "coreml_vs_emulation" and r["config"] == "author-defaults" and r["case"].startswith("prefill_"):
        n = int(r["case"].split("_")[1])
        bk = [64] if n < 64 else [128] if n < 128 else [256]
        out.append(dict(section="3 reproduce-2025 prefill vs emulation", variant="reproduce-2025 (original + slice_update)",
                        compute_unit=UNIT[r["units"]], prompt_tokens=n, steps=1, buckets=b(bk),
                        reference="torch_emulation_fp32_same_algorithm",
                        max_abs_logit_err=r["max_abs_logit_err_vs_emulation"], forced_agree="", free_agree="",
                        case=r["case"]))
    elif t == "coreml_vs_emulation" and r["config"] == "author-defaults" and r["case"] == "decode_40":
        per = r["per_step_max_abs_logit_err"]
        out.append(dict(section="3 reproduce-2025 decode vs emulation (xfail where probe fails)",
                        variant="reproduce-2025 (original + slice_update)", compute_unit=UNIT[r["units"]],
                        prompt_tokens=40, steps=len(per), buckets="64", reference="torch_emulation_fp32_same_algorithm",
                        max_abs_logit_err=max(per), forced_agree="", free_agree="",
                        case="decode_40 per-step " + " ".join(str(v) for v in per)))

ORDER = ["1 default config vs HF", "1 float32 emulation vs HF (mask permuted)", "2 variants vs HF",
         "3 original mask vs HF", "3 original mask vs emulation", "3 float32 emulation vs HF (mask original)",
         "3 reproduce-2025 prefill vs emulation", "3 reproduce-2025 decode vs emulation (xfail where probe fails)"]
out.sort(key=lambda r: ORDER.index(r["section"]))      # stable: test order kept within a section
fields = ["variant", "compute_unit", "prompt_tokens", "steps", "buckets", "max_abs_logit_err", "forced_agree",
          "free_agree", "reference", "section", "case"]
with open(dst, "w", newline="", encoding="utf-8") as f:
    f.write("# Functional audit of the converter (correctness only; no timing, memory or energy was measured).\n")
    f.write(f"# Source: converter/TESTED_VERSIONS.md, run of 2026-12-14, {session_label}; generated by\n")
    f.write("# tests/results/make_audit_summary.py from the results table that the pytest session writes\n")
    f.write("# (ANEFACTORY_TEST_RESULTS). Tiny random Qwen3\n")
    f.write("# (4 layers, hidden 64, vocab 331, seed 0), buckets [64,128,256], 2 chunks unless the variant says\n")
    f.write("# otherwise. max_abs_logit_err = max over steps and vocabulary; forced/free = greedy-token agreement\n")
    f.write("# with the reference under teacher forcing / free running ('' = not recorded for that case).\n")
    f.write("# Machine: Apple M5, macOS 26.5.2 (25F84), Xcode 26.6, coremltools 8.3.0, torch 2.7.1.\n")
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    for row in out:
        w.writerow(row)
print(len(out), "rows;", len(seen_sporadic), "sporadic mismatch records")
