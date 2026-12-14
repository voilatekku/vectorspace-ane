#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Regenerate the summary tables for the Xcode Core ML performance reports.

Reads   data/perf-reports/**/report.json.gz   (sanitised Xcode ``.mlperf`` reports)
Writes  data/perf-reports/summary.csv         one row per report
        data/perf-reports/summary_ops.csv     one row per (report, operator type)
        data/perf-reports/samples.csv         one row per recorded timing sample

Standard library only.  Deterministic: running it twice gives identical files.

    python3 data/scripts/summarize_perf_reports.py            # default paths
    python3 data/scripts/summarize_perf_reports.py REPORT_DIR # other location

How the numbers are derived (no interpretation beyond what is stated here):

* All durations are the report's own ``samples`` arrays, in SECONDS, exactly as
  Xcode stored them.  Nothing is re-measured.
* ``perfRunConfig`` gives experimentIterations (E), loadCount (L) and
  predictionCount (P).  A report is "complete" for a phase when the number of
  samples equals E*L (load) or E*P (predict).
* load:    samples are grouped into consecutive runs of L.  ``load_iter_first_*``
  are the first sample of each run, ``load_iter_other_*`` are the remaining
  ones.  In every complete report the first load of a run takes 11-166 s and
  the others well under 1 s (one exception, see data/README.md); we READ this
  as "first load = on-device compile, not yet cached" versus "cached load".
  That reading is an inference: the JSON does not label the samples.
* predict: ``predict_first_s`` is sample 0.  ``predict_median_all_s`` is the
  median over every sample.  For complete reports ``predict_iter_first_*``
  are samples 0, P, 2P ... and ``predict_steady_*`` are all the others.  For
  incomplete reports the iteration boundaries are unknown, so those columns
  are left empty.
* Operator placement: every operation in ``modelStructure`` that carries a
  ``deviceUsage`` entry is counted by its ``preferred`` device.  Operations
  without ``deviceUsage`` (``const`` and a few others) are counted separately.
  ``cost_weight`` is Xcode's estimated relative cost (weights sum to ~1 per
  report); it is an estimate made by the Core ML planner, NOT a measured
  per-operation time.  Some reports contain no cost field at all.
* ``compile_start_utc`` converts ``deviceResults.compile.startTime`` from
  seconds since 2001-01-01T00:00:00Z (CFAbsoluteTime) to an ISO date.
"""
from __future__ import annotations

import csv
import datetime
import glob
import gzip
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DIR = os.path.normpath(os.path.join(HERE, "..", "perf-reports"))

# MLComputeUnits raw values (CoreML/MLModelConfiguration.h).  The report only
# stores the integer; the name is our decoding.
COMPUTE_UNIT_NAMES = {0: "cpuOnly", 1: "cpuAndGPU", 2: "all", 3: "cpuAndNeuralEngine"}


def fmt(value) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value)


def stats(samples: list[float], prefix: str) -> dict:
    if not samples:
        return {f"{prefix}_n": 0, f"{prefix}_min_s": None, f"{prefix}_median_s": None, f"{prefix}_max_s": None}
    return {
        f"{prefix}_n": len(samples),
        f"{prefix}_min_s": min(samples),
        f"{prefix}_median_s": statistics.median(samples),
        f"{prefix}_max_s": max(samples),
    }


def iter_operations(block: dict):
    for op in block.get("operations", []):
        yield op
        for inner in op.get("blocks", []) or []:
            yield from iter_operations(inner)


def device_name(device: dict | None) -> str:
    if not device:
        return "none"
    kinds = list((device.get("deviceType") or {}).keys())
    return kinds[0] if kinds else "none"


def summarise(path: str, root: str):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        doc = json.load(handle)
    rel = os.path.relpath(os.path.dirname(path), root).replace(os.sep, "/")
    info = doc["deviceInfo"]
    meta = doc["modelMetadata"]
    raw = json.loads(meta["rawMetadata"])[0]
    res = doc["deviceResults"]
    cfg = res["perfRunConfig"]
    n_iter, n_load, n_pred = cfg["experimentIterations"], cfg["loadCount"], cfg["predictionCount"]

    def schema(items):
        return "; ".join(f"{item['name']} {item['shape']} {item['dataType']}" for item in items)

    compile_s = res["compile"]["samples"]
    load_s = res["load"]["samples"]
    pred_s = res["predict"]["samples"]

    load_first = [s for i, s in enumerate(load_s) if i % n_load == 0]
    load_other = [s for i, s in enumerate(load_s) if i % n_load != 0]
    pred_complete = len(pred_s) == n_iter * n_pred
    pred_iter_first = [s for i, s in enumerate(pred_s) if i % n_pred == 0] if pred_complete else []
    pred_steady = [s for i, s in enumerate(pred_s) if i % n_pred != 0] if pred_complete else []

    ops = []
    for function in meta_functions(res):
        ops.extend(iter_operations(function["block"]))
    per_type: dict[str, dict] = {}
    placed = {"neuralEngine": 0, "gpu": 0, "cpu": 0, "none": 0}
    n_with_usage = 0
    has_cost = False
    for op in ops:
        entry = per_type.setdefault(
            op["operatorName"],
            {"n_ops": 0, "n_with_device_usage": 0, "neuralEngine": 0, "gpu": 0, "cpu": 0, "cost": 0.0, "n_cost": 0},
        )
        entry["n_ops"] += 1
        usage = op.get("deviceUsage")
        if usage:
            n_with_usage += 1
            entry["n_with_device_usage"] += 1
            name = device_name(usage.get("preferred"))
            placed[name] = placed.get(name, 0) + 1
            if name in entry:
                entry[name] += 1
        if "cost" in op:
            has_cost = True
            entry["cost"] += op["cost"].get("weight", 0.0)
            entry["n_cost"] += 1

    start = datetime.datetime(2001, 1, 1, tzinfo=datetime.timezone.utc) + datetime.timedelta(
        seconds=res["compile"]["startTime"]
    )
    row = {
        "report": rel,
        "device_model": info.get("modelName"),
        "os": info.get("osNameAndVersionWithoutBuildNumber"),
        "compute_unit_raw": doc.get("computeUnit"),
        "compute_unit_decoded": COMPUTE_UNIT_NAMES.get(doc.get("computeUnit"), "unknown"),
        "compile_start_utc": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model_file": meta.get("fileName"),
        "model_type": meta.get("modelType"),
        "model_size_bytes": meta.get("size"),
        "storage_precision": raw.get("storagePrecision"),
        "coremltools_version": (raw.get("userDefinedMetadata") or {}).get("com.github.apple.coremltools.version"),
        "spec_version": raw.get("specificationVersion"),
        "inputs": schema(raw.get("inputSchema", [])),
        "states": schema(raw.get("stateSchema", [])),
        "outputs": schema(raw.get("outputSchema", [])),
        "cfg_iterations": n_iter,
        "cfg_load_count": n_load,
        "cfg_prediction_count": n_pred,
        "load_complete": len(load_s) == n_iter * n_load,
        "predict_complete": pred_complete,
    }
    row.update(stats(compile_s, "compile"))
    row.update(stats(load_first, "load_iter_first"))
    row.update(stats(load_other, "load_iter_other"))
    row["load_samples_s"] = " ".join(fmt(s) for s in load_s)
    row["predict_n"] = len(pred_s)
    row["predict_first_s"] = pred_s[0] if pred_s else None
    row["predict_min_s"] = min(pred_s) if pred_s else None
    row["predict_median_all_s"] = statistics.median(pred_s) if pred_s else None
    row["predict_max_s"] = max(pred_s) if pred_s else None
    row["predict_iter_first_s"] = " ".join(fmt(s) for s in pred_iter_first)
    row["predict_steady_n"] = len(pred_steady) if pred_complete else None
    row["predict_steady_median_s"] = statistics.median(pred_steady) if pred_steady else None
    row["predict_steady_mean_s"] = statistics.fmean(pred_steady) if pred_steady else None
    row["ops_total"] = len(ops)
    row["ops_with_device_usage"] = n_with_usage
    row["ops_preferred_neural_engine"] = placed["neuralEngine"]
    row["ops_preferred_gpu"] = placed["gpu"]
    row["ops_preferred_cpu"] = placed["cpu"]
    row["has_cost_weights"] = has_cost

    op_rows = []
    for op_type in sorted(per_type):
        entry = per_type[op_type]
        op_rows.append(
            {
                "report": rel,
                "operator": op_type,
                "n_ops": entry["n_ops"],
                "n_with_device_usage": entry["n_with_device_usage"],
                "preferred_neural_engine": entry["neuralEngine"],
                "preferred_gpu": entry["gpu"],
                "preferred_cpu": entry["cpu"],
                "cost_weight_sum": entry["cost"] if entry["n_cost"] else None,
            }
        )
    sample_rows = []
    for phase, samples in (("compile", compile_s), ("load", load_s), ("predict", pred_s)):
        for index, value in enumerate(samples):
            sample_rows.append({"report": rel, "phase": phase, "index": index, "seconds": repr(value)})
    return row, op_rows, sample_rows


def meta_functions(res: dict):
    program = res["modelStructure"]["program"]
    for body in program.values():
        for function in body["functions"].values():
            yield function


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: fmt(value) for key, value in row.items()})


def main(argv: list[str]) -> int:
    root = argv[1] if len(argv) > 1 else DEFAULT_DIR
    paths = sorted(glob.glob(os.path.join(root, "**", "report.json.gz"), recursive=True))
    if not paths:
        print(f"no report.json.gz found under {root}", file=sys.stderr)
        return 1
    summary, op_rows, sample_rows = [], [], []
    for path in paths:
        row, ops, samples = summarise(path, root)
        summary.append(row)
        op_rows.extend(ops)
        sample_rows.extend(samples)
    write_csv(os.path.join(root, "summary.csv"), summary)
    write_csv(os.path.join(root, "summary_ops.csv"), op_rows)
    write_csv(os.path.join(root, "samples.csv"), sample_rows)
    print(f"{len(summary)} reports -> summary.csv ({len(summary)} rows), "
          f"summary_ops.csv ({len(op_rows)} rows), samples.csv ({len(sample_rows)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
