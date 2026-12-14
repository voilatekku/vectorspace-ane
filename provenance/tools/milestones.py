#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Check every provenance milestone against the original AND the scrubbed history and print the table.

For each milestone (repo, original commit, file, quote) it verifies that
  - the quoted text is in that file at the original commit and in NO parent version of the file
    (i.e. the commit introduces it),
  - the commit map gives a scrubbed commit with the same author date,
  - the quoted text is in the same file at the scrubbed commit and in no scrubbed parent.

Usage:
  milestones.py <dir-with-original-repos> <dir-with-scrubbed-bare-repos>      (author; prints JSON)
  milestones.py --scrubbed-only <dir-with-scrubbed-bare-repos> [--commit-maps DIR]
                                                                               (anyone; prints JSON)

<dir-with-scrubbed-bare-repos> must contain AneFactory.git, VectorSpace.git, vscoreml.git, VSQuant.git and
VSModelTester.git (the local working area, or bare clones of the published bundles).

The commit map (original hash -> scrubbed hash) is read from <repo>.git/filter-repo/commit-map when that
file exists (it is written by git-filter-repo and is not part of a bundle), otherwise from
<commit-maps>/<repo>.commit-map.txt; --commit-maps defaults to ../commit-maps next to this script.

--scrubbed-only checks the scrubbed side only: the quoted text is introduced by the scrubbed commit, and
the scrubbed commit's author date is reported. The original side cannot be checked without the private
repositories; the corresponding fields are null.
"""
import json, subprocess, sys, os

M = [
 # key, technique, repo, orig commit, file, quote
 ("swift-first", "First commit of the Swift runtime package", "VectorSpace", "46b631b", "Package.swift", 'name: "VectorSpace",'),
 ("statetype", "Core ML `StateType` KV cache (key/value cache declared as model state at conversion)", "AneFactory", "38c9999", "llama.ipynb", 'states: list[ct.StateType] = ['),
 ("perhead", "Per-head split attention (query/key/value split per head, per-head einsum)", "AneFactory", "38c9999", "llama3ne/attention.py", 'mh_q = query.split(self.head_dim, dim=1) # n_head * (batch_size, head_dim, 1, S)'),
 ("palettize", "LUT palettization (first use, 4-bit, in a notebook)", "AneFactory", "38c9999", "llamaANEtesingreport.ipynb", 'palettization_config = OptimizationConfig(global_config=OpPalettizerConfig(nbits=4))'),
 ("swift-state", "First Core ML state use in Swift (`makeState()` + `prediction(from:using:)`)", "VectorSpace", "35edbb0", "Sources/VectorSpace/CoreMLModel.swift", 'let state = model.makeState()'),
 ("readstate", "Explicit `read_state` / `coreml_update_state` MIL experiments (a small graph that updates a slice of a state buffer)", "AneFactory", "3d035a1", "stateful.ipynb", 'current_buffer = mb.read_state(input=buffer_state)'),
 ("report-first", "Xcode Core ML performance report, first one committed (16-layer stack, iMac)", "AneFactory", "605d330", "unCached/256unCachedDecoders.mlperf/report.json", '"osNameAndVersionWithoutBuildNumber" : "macOS 15.3.1"'),
 ("report-iphone", "Xcode Core ML performance reports, iPhone 14 Pro Max 4-layer series and iMac 16-layer series (12 files)", "AneFactory", "0d56bd1", "unCached/iphone4LayerReposrts/64.mlperf/report.json", '"osNameAndVersionWithoutBuildNumber" : "iOS 18.3.2"'),
 ("report-state", "Xcode reports for graphs that read a Core ML state: 4-layer single-token decoder with a 2047-token key cache state (op histogram has `Ios18.readState`, no state-write op)", "AneFactory", "2a4d7d5", "unCached/4Layer2048Cache1.mlperf/report.json", 'Ios18.readState'),
 ("report-8layer", "Xcode report of a read-only-state decoder: 8 layers, states `keyCache`/`valueCache` only read (`Ios18.readState` x2, no state-write op), new entries returned as outputs `keyToCache`/`valueToCache`", "AneFactory", "f0576a0", "unCached/8Layer2048Cache1.mlperf/report.json", 'keyToCache'),
 ("inprefill", "Prefill graph vs single-token (ext) graph selected by a prefill flag", "AneFactory", "76525af", "llama3ne/attention.py", 'if Constants.in_prefill:'),
 ("enum-first", "`ct.EnumeratedShapes` (first use: prefill length and length 1 in one model)", "AneFactory", "1f5bcc4", "llamaANEtesingreport.ipynb", 'inputIdsShape = ct.EnumeratedShapes('),
 ("cachewriters", "Separate `decoderExt` model plus separate `prefillCache` / `extCache` cache-writer models", "AneFactory", "1f5bcc4", "llama3ne/InferenceHelper.py", 'self.prefillCache = ct.models.MLModel(f"{folder_path}/prefillCache.mlpackage")'),
 ("sharedstate", "One state object created by the cache writer and passed to the decoder (decoder returns new K/V as outputs, writer stores them)", "AneFactory", "1f5bcc4", "llama3ne/InferenceHelper.py", 'output = self.decoderExt.predict(inputs, state)'),
 ("chunk-first", "Layer stack split into two chunks (2 x 8 layers)", "AneFactory", "78b4071", "llama3ne/attention.py", '*[Llama3DecoderLayer(config, layer_idx+8) for layer_idx in range(8)]'),
 ("chunk-pkgs", "Chunked prefill and ext decoders as separate packages (`decoderPrefill1/2`, `decoderExt1/2`)", "AneFactory", "77230db", "llama3ne/InferenceHelper.py", 'self.decoderPrefill1 = ct.models.MLModel(f"{folder_path}/decoderPrefill1.mlpackage")'),
 ("swift-mlstate", "`MLState` type named in Swift", "VectorSpace", "299c7ee", "Sources/VectorSpace/CoreMLModel.swift", 'MLState'),
 ("enum-conv", "`ct.EnumeratedShapes` in the converter module", "AneFactory", "34a4842", "converter.py", 'inputIdsShape = ct.EnumeratedShapes('),
 ("swift-split", "Swift runtime drives chunked prefill/ext decoders and cache writers with a state made by `prefillCache`", "VectorSpace", "5dd6113", "Sources/VectorSpace/VectorSpace.swift", 'state1 = model.subModels["prefillCache"]!.makeState()'),
 ("logrms", "Log-domain RMSNorm (`logsumexp`)", "AneFactory", "61ecf0d", "qwen3ne.py", 'log_variance = torch.logsumexp(log_squared, dim=1, keepdim=True) - math.log(hidden_states.shape[1])'),
 ("seqlens", "Multiple enumerated sequence lengths (list of context lengths -> `ct.EnumeratedShapes`); at this commit the key/value cache enters the decoders as enumerated model inputs (`ct.TensorType`), not as Core ML state", "AneFactory", "ad328a4", "ModelLoader.py", 'def __init__(self, config, seqLens=[64, 256, 512, 1024, 2048]):'),
 ("inprefill2", "`inPrefill` input in the decoder graph (prefill/ext switch inside one traced model)", "AneFactory", "16026c7", "llama3ne/attention.py", 'inPrefill: torch.Tensor'),
 ("swift-windows", "List of context windows in the Swift runtime configuration", "VectorSpace", "82aed27", "Sources/VectorSpace/DataModels/Configs.swift", 'public let contextWindows: [Int]'),
 ("swift-expand", "Runtime growth to the next larger context window during decoding", "VectorSpace", "751569b", "Sources/VectorSpace/VectorSpace.swift", 'func expandExtContextWindow() throws {'),
 ("swift-bucket", "Context-bucket selection in Swift (smallest window larger than the prompt)", "VectorSpace", "5c22b45", "Sources/VectorSpace/VectorSpace.swift", 'if let appropriateWindow = meta.contextWindows.first(where: { $0 > tokenCount }) {'),
 ("swift-count", "Decoder chunk count in the Swift model description", "VectorSpace", "4b633da", "Sources/VectorSpace/DataModels/Configs.swift", 'public let decoderCount: Int = 2'),
 ("seqlens8000", "Converter with `seqLens=[64, 1024, 4000, 8000]` and equal layer groups (`divideTo`)", "AneFactory", "c7789d3", "converter.py", 'def __init__(self, savingPath: str, convertModel: str, seqLens=[64, 1024, 4000, 8000], totalLayerNum=16, divideTo=2):'),
 ("head3", "LM head split into three parts", "AneFactory", "d6368c4", "llama3ne/attention.py", 'logits = torch.cat([logits_1, logits_2, logits_3], dim=1)'),
 ("palettize-conv", "6-bit palettization in the converter module", "AneFactory", "d6368c4", "converter.py", 'op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)'),
 ("outetts", "OuteTTS work begins (reference pipeline notebook)", "AneFactory", "3390999", "outetts.ipynb", 'import outetts'),
 ("dac", "DAC audio decoder rewritten for the Neural Engine (`DacDecoderNE.py`)", "AneFactory", "67b0508", "DacDecoderNE.py", 'class Snake1dNE(nn.Module):'),
 ("vscoreml", "Converter snapshot repository (enumerated `seqLens`, 3-way head, 6-bit palettization in one package)", "vscoreml", "7d39d21", "converter.py", 'op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)'),
 ("grouped-note", "Grouped-channel palettization first mentioned (notebook comment)", "AneFactory", "8cb3164", "qwen.ipynb", "granularity='per_tensor',  # You can change to 'per_grouped_channel' if needed"),
 ("skm", "Sensitive k-means (SKM) palettization of the PyTorch model", "VSQuant", "1621d05", "w8a8New.ipynb", 'from coremltools.optimize.torch.palettization import SKMPalettizer, SKMPalettizerConfig, ModuleSKMPalettizerConfig'),
 ("tester", "Model tester app: first commit", "VSModelTester", "e441f75", "test/testApp.swift", 'struct testApp: App {'),
 ("swift-outetts", "OuteTTS path in the Swift runtime", "VectorSpace", "bde4c0d", "Tests/VectorSpaceTests/OuteTtsTest.swift", 'struct OuteTtsTest {'),
 ("tester-state", "Tester app creates an `MLState` for its timed predictions (the pressure test's loaded copies get no state until 2025-08-18)", "VSModelTester", "3b465bf", "test/MLModelViewModel.swift", 'var state = model.makeState()'),
 ("swap", "Slot-0 swap in the Swift runtime: the last prompt token is moved to slot 0 (gather with swapped indices)", "VectorSpace", "f563bde", "Sources/VectorSpace/VectorSpace.swift", 'if idx == 0 { return Int32(currentIndex) }'),
 ("hop-nocopy", "Bucket hop without a cache copy: the window grows inside one `MLState` (the cache concatenation of 2025-06-19 is removed)", "VectorSpace", "ac7db82", "Sources/VectorSpace/VectorSpace.swift", '// Cache expansion is handled by MLState automatically'),
 ("tuples", "Distinct shape tuples per bucket (`x` widened by the bucket index, the \"index game\")", "AneFactory", "4c951e1", "ModelLoader.py", '[1, 1, self.hidden_size + shapeIndex],'),
 ("ext64", "The 64-token first bucket prefilled by the ext decoders with a separate 64x65 mask model (`maskPrefill64`)", "AneFactory", "263d323", "speedTestP.md", '3. ext decoder models will handle prefill with contextWindow 64. mask is generated using maskPrefill64.mlmodelc'),
 ("tester-states", "Tester app keeps one `MLState` per loaded copy in the pressure test", "VSModelTester", "89650ed", "test/MLModelViewModel.swift", 'states.append(loadedModel.makeState())'),
 ("stateenum-nb", "First decoder that reads a Core ML state and has enumerated context shapes: one-layer notebook experiment, mask key length 64 or the full window, `kvCache` declared as `ct.StateType`", "AneFactory", "a4e2898", "stride.ipynb", '[1, 16, INSEQLEN, SEQLEN]'),
 ("stateenum-conv", "Stateful ext decoder with enumerated context shapes in the converter (`states=[ct.StateType(name=\"kvCache\", ...)]`, enumerated mask key lengths 127 and 64)", "AneFactory", "9a9af2e", "converter.py", 'ctInputs = self.shapeLoader.attention.get_coreml_inputs_stride_ext()'),
 ("mask", "Separate attention-mask generator model (`convertMask`)", "AneFactory", "6bce09c", "converter.py", 'self.convertMask()'),
 ("outputmode", "`OutputMode` (intermediate chunk vs chunk with integrated head)", "AneFactory", "3f9538b", "NEModels.py", 'class OutputMode(Enum):'),
 ("swift-head", "Integrated-head flag in the Swift model description", "VectorSpace", "663fddc", "Sources/VectorSpace/DataModels/Configs.swift", 'public let integratedHead: Bool'),
 ("splitsizes", "Layer-chunk split with explicit sizes (`splitLayerSizes`)", "AneFactory", "b6437a0", "converter.py", 'def __init__(self, savingPath: str, modelPath:str, convertModel: str, seqLens=[2048], splitLayerSizes=[16, 16], integrateHead=False):'),
 ("swift-mask", "Swift runtime loads a separate prefill mask model (commit message: sep prefill)", "VectorSpace", "90fd4b7", "Sources/VectorSpace/ModelLoader.swift", 'let subModelURL = modelDirectory.appending(component: "maskPrefill" + ".mlmodelc", directoryHint: .isDirectory)'),
 ("grouped", "Grouped-channel palettization in the converter", "AneFactory", "bfc424e", "converter.py", 'op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, granularity="per_grouped_channel", weight_threshold=512)'),
 ("qheads", "Per-head projection modules (`q_heads_proj`) in the model code", "AneFactory", "ec4eae1", "qwen3ne.py", 'self.q_heads_proj = nn.ModuleList(['),
 ("gemma", "Gemma 3 model code (`gemma3ne.py`; the file was added empty on 2025-09-06 in 18633f4)", "AneFactory", "2913cf5", "gemma3ne.py", 'class Gemma3NeRmsNorm(nn.Module):'),
 ("reddit", "Draft announcement text for the app (mentions an 8000-token context on the Neural Engine)", "AneFactory", "d6368c4", "reddit.md", '3. 8000 context length.'),
 ("spec", "Speculative-sampling experiments (notebook)", "AneFactory", "4960388", "speculative_sampling_module.ipynb", 'class SpeculativeSamplingModule(nn.Module):'),
]

def git(repo, *a, ok=True):
    p = subprocess.run(["git", "-C", repo, *a], capture_output=True)
    if ok and p.returncode: raise RuntimeError(p.stderr.decode())
    return p

def has(repo, commit, path, quote):
    p = git(repo, "show", f"{commit}:{path}", ok=False)
    if p.returncode: return None
    data = p.stdout.decode("utf-8", "replace")
    return quote in data or quote.replace('"', '\\"') in data      # notebook sources are JSON-escaped

def load_commit_map(sdir, repo, maps_dir):
    fr = os.path.join(sdir, repo + ".git", "filter-repo", "commit-map")
    path = fr if os.path.exists(fr) else os.path.join(maps_dir, repo + ".commit-map.txt")
    return dict(l.split() for l in open(path).read().splitlines()[1:])


def resolve_original(cmap, short):
    hits = [o for o in cmap if o.startswith(short)]
    if len(hits) != 1:
        raise RuntimeError(f"original commit {short} matches {len(hits)} entries of the commit map")
    return hits[0]


def introduced(rp, cc, path, quote):
    here = has(rp, cc, path, quote)
    parents = git(rp, "log", "-1", "--format=%P", cc).stdout.decode().split()
    return bool(here) and not any(bool(has(rp, p, path, quote)) for p in parents)


def main():
    args = sys.argv[1:]
    maps_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "commit-maps")
    if "--commit-maps" in args:
        i = args.index("--commit-maps"); maps_dir = args[i + 1]; del args[i:i + 2]
    scrubbed_only = "--scrubbed-only" in args
    if scrubbed_only:
        args.remove("--scrubbed-only")
        if len(args) != 1: sys.exit(__doc__)
        odir, sdir = None, args[0]
    else:
        if len(args) != 2: sys.exit(__doc__)
        odir, sdir = args
    rows, bad = [], 0
    for key, tech, repo, c, path, quote in M:
        s = os.path.join(sdir, repo + ".git")
        cmap = load_commit_map(sdir, repo, maps_dir)
        if scrubbed_only:
            full = resolve_original(cmap, c)
            od, orig_ok = None, None
        else:
            o = os.path.join(odir, repo)
            full = git(o, "rev-parse", c).stdout.decode().strip()
            od = git(o, "log", "-1", "--format=%aI", full).stdout.decode().strip()
            orig_ok = introduced(o, full, path, quote)
        new = cmap[full]
        sd = git(s, "log", "-1", "--format=%aI", new).stdout.decode().strip()
        scrub_ok = introduced(s, new, path, quote)
        dates_equal = None if scrubbed_only else od == sd
        good = scrub_ok and (scrubbed_only or (orig_ok and dates_equal))
        bad += not good
        rows.append({"key": key, "date": od if od is not None else sd, "repo": repo, "orig": full[:7], "scrubbed": new[:7],
                     "file": path, "technique": tech, "quote": quote, "introduced_in_original": orig_ok,
                     "introduced_in_scrubbed": scrub_ok, "dates_equal": dates_equal, "ok": good})
    rows.sort(key=lambda r: r["date"])
    json.dump(rows, sys.stdout, indent=1)
    sys.stderr.write(f"{len(rows)} milestones, {bad} failed" + (" (scrubbed side only)" if scrubbed_only else "") + "\n")
    for r in rows:
        if not r["ok"]: sys.stderr.write(f"  FAIL {r['key']} orig={r['introduced_in_original']} scrub={r['introduced_in_scrubbed']} dates={r['dates_equal']}\n")
    sys.exit(1 if bad else 0)

main()
