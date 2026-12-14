# Provenance of the VectorSpace Neural Engine work

This file records where the code in this repository comes from and when each technique first appears in the development history. The work was done in five private git repositories during 2025. Scrubbed copies of their full histories were prepared so that the dated record can be published with this release; this file describes those copies, how they were made, and what the record does and does not prove.

All dates are git author dates exactly as recorded (most carry the offset +09:00, a few +08:00). Hashes are abbreviated to seven hexadecimal digits. "Original" hashes identify commits in the private repositories; "scrubbed" hashes identify the same commits in the publishable copies. The two differ because scrubbing rewrites file contents and author fields, which changes every commit hash.

The tools that made the scrubbed copies, their verification logs and the commit maps (original hash to scrubbed hash) are in [`provenance/`](provenance/README.md). The scrubbed repositories themselves are not part of this repository: they are prepared as git bundles, one per repository, whose file names and SHA-256 digests are listed in [`provenance/BUNDLES.md`](provenance/BUNDLES.md). Nothing has been pushed or deposited anywhere yet; whether the scrubbed histories are published, and in what form, is the author's decision (`provenance/README.md` describes the options).

> **Starting point: ANEMLL.** The first commit of the conversion workspace (AneFactory, 2025-03-22) contains a copy of the ANEMLL Llama converter (`llama3ne/anemll.py`, "Copyright (c) 2025, Anemll", MIT licence) and a command file that runs ANEMLL's conversion script. This project did not start from a blank page: it began with ANEMLL's public converter and Apple's published Neural Engine transformer conventions in view. Several basic techniques dated below also exist in that starting material: the copied ANEMLL file holds a key/value cache kept as model state, a prefill mode and a vocabulary projection split into two or eight parts; the command file uses the layer-chunk option of ANEMLL's script; the channels-first layout and per-head attention follow Apple's `ml-ane-transformers`. Section 1 gives the details; the milestone table cites only files written in this project and dates their form there, not the idea.

## 1. What this record can and cannot show

- **Git timestamps are set by the author's computer.** Nothing in a private repository proves that a commit was made on the date it carries. The histories below establish a consistent, detailed record of independent development. They do not establish public priority, and nothing here should be cited as proof of a public disclosure date.
- **Internal consistency is corroboration, not proof.** Timestamps written by tools into committed files agree with the commit dates: the Xcode performance reports carry start times of 2025-04-16 and 2025-04-17 (UTC) and were committed on 2025-04-16 to 2025-04-18; notebook log lines dated 2025-07-02 and 2025-07-09 sit in commits of the same days; the reports name iOS 18.3.2 and macOS 15.3.1 and coremltools 8.2. These values are also under the author's control.
- **Where an independent date could come from.** The private repositories are hosted under the GitHub organisation `voilatekku`; the hosting service keeps its own push records, which the author can request or show. A draft announcement of the app, with a TestFlight link, is in the history at 2025-06-23 (`reddit.md`); whether and when it was posted publicly is not recorded in git. Any such external record is the author's to supply; none has been checked for this file.
- **Bulk commits hide earlier work.** The first AneFactory commit (2025-03-22) already contains 15 files and 6,463 lines, so the conversion work before that day is not individually dated. The first VectorSpace commit (2025-02-24) is an empty package skeleton.
- **AneFactory has two unconnected lines of history.** The branch `main` starts on 2025-07-06 with one snapshot commit and looks, on its own, as if the project began in July. The earlier work is on the branch `old-main`: 103 individually dated commits from 2025-03-22 to 2025-07-06. The snapshot that starts `main` has the same timestamp as the last `old-main` commit and the same files except one generated audio file. Both branches are kept in the scrubbed copy. Milestones before 2025-07-06 are on `old-main`.
- **The starting point included third-party code.** The first AneFactory commit contains a copy of the ANEMLL Llama converter (`llama3ne/anemll.py`, header "Copyright (c) 2025, Anemll", MIT licence) and of Hugging Face `modeling_llama.py` (Apache-2.0), next to the author's own `llama3ne/attention.py`. A command file in the same commit runs the ANEMLL conversion script. The record therefore shows work that began with ANEMLL and Apple's published Neural Engine transformer conventions in view. The milestone table cites only files written in this project, and names the cases where a technique also exists in that third-party code (per-head attention split, multi-part LM head, prefill mode).
- **A first appearance in git is a latest-possible date for the idea, not the date it worked.** Several milestones are first seen in notebooks or in code that was still being debugged. The table says which file holds the evidence so a reader can judge.
- **Scrubbing changed text.** Credentials, device identifiers, personal paths and names were replaced (section 5). The quoted lines in the milestone table were checked to be identical in the original and the scrubbed commit.

## 2. Repositories

| Repository | Purpose | Commits | First commit | Last development commit | Archival commit |
|---|---|---|---|---|---|
| **AneFactory** (branch `old-main`) | Conversion workspace: PyTorch to Core ML converter for Llama 3.2, Qwen3, Gemma 3 and the OuteTTS audio path (`converter.py`, `ModelLoader.py`, `NEModels.py`, `qwen3ne.py`, `gemma3ne.py`, `DacDecoderNE.py`), experiment notebooks, benchmark notes (`speedTest*.md`, `perplexity.md`) and Xcode performance reports (`unCached/`). | 103 | 2025-03-22T12:32:56+09:00 `dab22e2` | 2025-07-06T02:08:49+09:00 `d84e865` | none |
| **AneFactory** (branch `main`) | as above | 191 | 2025-07-06T02:08:49+09:00 `5bc9449` | 2025-11-11T19:15:33+09:00 `ddbab0a` | 2026-08-29T22:46:02+09:00 `88c9252` "Preserve local changes before archival" |
| **VectorSpace** | Swift package: the on-device runtime (model loading and compilation, context-bucket selection, prefill and single-token decoding against a shared `MLState`, sampling, tokenizer, timers, OuteTTS path) and its tests. | 224 | 2025-02-24T15:37:03+09:00 `1563c3e` | 2025-12-28T21:41:22+09:00 `23d92b4` | none |
| **vscoreml** | A packaged snapshot of the converter as it stood on 2025-07-05 (command-line entry point `convertScript.py`, `readme.md`, pinned requirements). | 4 | 2025-07-05T14:35:34+09:00 `958e93f` | 2025-07-05T15:02:11+09:00 `003b28c` | none |
| **VSQuant** | Quantization experiments: sensitive-k-means palettization and post-training quantization notebooks, with locally modified copies of coremltools `k_means.py` and Hugging Face `modeling_qwen3.py`. | 24 | 2025-07-12T14:47:46+09:00 `942a4cc` | 2025-09-05T22:44:20+09:00 `9de6330` | none |
| **VSModelTester** | A small Xcode test app used on device to time single Core ML models and to load many decoder chunks at once ("pressure test"). | 22 | 2025-07-16T18:06:12+09:00 `00486b6` | 2025-08-18T11:35:22+09:00 `0e01faa` | 2026-08-29T22:46:02+09:00 `0e8f509` "Preserve local changes before archival" |

Hashes in this table are scrubbed hashes. Commit counts, per-commit author and committer dates, and parent links are identical in the original and the scrubbed repositories (section 6).

- AneFactory holds 294 commits in total: 103 on `old-main` and 191 on `main`, with no common ancestor.
- The two archival commits dated 2026-08-29 ("Preserve local changes before archival") were made when the repositories were put away, eight to twelve months after development stopped. In AneFactory the commit changes `ModelLoader.py`, `converter.py` and one notebook; in VSModelTester it changes `test/MLModelViewModel.swift`. They are not development milestones.
- A sixth repository of app screenshots and speed notes has a single archival commit dated 2026-08-29. It has no development history and was not scrubbed as a history.

## 3. Milestones

### 3.1 Summary

| Technique | First appearance, then later forms (date, repository, original / scrubbed commit) |
|---|---|
| Swift runtime package: first commit | 2025-02-24 (VectorSpace `46b631b` / `1563c3e`) |
| Core ML `StateType` key/value cache | 2025-03-22 (AneFactory `38c9999` / `dab22e2`) |
| Per-head split attention | 2025-03-22 (AneFactory `38c9999` / `dab22e2`); 2025-08-31 (AneFactory `ec4eae1` / `c773874`) |
| Palettization (bits; grouped-channel) | 2025-03-22 (AneFactory `38c9999` / `dab22e2`); 2025-06-23 (AneFactory `d6368c4` / `b99c874`); 2025-07-12 (VSQuant `1621d05` / `942a4cc`); 2025-08-22 (AneFactory `bfc424e` / `bb421cb`) |
| First Core ML state use in Swift; `MLState` named | 2025-03-24 (VectorSpace `35edbb0` / `8e6ad8c`); 2025-04-28 (VectorSpace `299c7ee` / `470de93`) |
| Xcode performance reports, April 2025 | 2025-04-16 (AneFactory `605d330` / `ac48e84`); 2025-04-17 (AneFactory `0d56bd1` / `afd6910`); 2025-04-17 (AneFactory `2a4d7d5` / `6d9fa17`); 2025-04-18 (AneFactory `f0576a0` / `86d0182`) |
| Separate prefill and single-token (ext) decoder models | 2025-04-18 (AneFactory `76525af` / `3c5fee7`); 2025-04-20 (AneFactory `1f5bcc4` / `3b5bde1`); 2025-04-22 (AneFactory `77230db` / `aee867f`) |
| Read-only decoder with separate `prefillCache` / `extCache` writer models | 2025-04-18 (AneFactory `f0576a0` / `86d0182`); 2025-04-20 (AneFactory `1f5bcc4` / `3b5bde1`); 2025-05-01 (VectorSpace `5dd6113` / `abcce06`) |
| `ct.EnumeratedShapes`; multiple enumerated sequence lengths | 2025-04-20 (AneFactory `1f5bcc4` / `3b5bde1`); 2025-06-15 (AneFactory `ad328a4` / `e97d621`); 2025-06-22 (AneFactory `c7789d3` / `f0dad6d`) |
| Layer-chunk split | 2025-04-21 (AneFactory `78b4071` / `3bb1f96`); 2025-06-22 (AneFactory `c7789d3` / `f0dad6d`); 2025-08-07 (AneFactory `b6437a0` / `9dbdfe5`) |
| Log-domain RMSNorm (`logsumexp`) | 2025-06-06 (AneFactory `61ecf0d` / `bc9609e`) |
| Context-bucket list and selection in Swift | 2025-06-19 (VectorSpace `82aed27` / `aa67ed7`); 2025-06-19 (VectorSpace `751569b` / `3785680`); 2025-06-19 (VectorSpace `5c22b45` / `d25732f`) |
| Decoder that reads a Core ML state and has enumerated context shapes (notebook; converter) | 2025-07-30 (AneFactory `a4e2898` / `8ab43c9`); 2025-07-31 (AneFactory `9a9af2e` / `f184ad6`) |
| Hop without cache copy; slot-0 swap; distinct shape tuples; ext prefill of the 64 bucket | 2025-07-28 (VectorSpace `ac7db82` / `a8129ea`); 2025-08-01 (VectorSpace `f563bde` / `92a3269`); 2025-08-04 (AneFactory `4c951e1` / `7f19d6e`); 2025-08-10 (AneFactory `263d323` / `79248df`) |
| LM-head split (three parts) | 2025-06-23 (AneFactory `d6368c4` / `b99c874`) |
| OuteTTS and DAC decoder work | 2025-07-02 (AneFactory `3390999` / `609f80c`); 2025-07-04 (AneFactory `67b0508` / `e9fd799`); 2025-07-17 (VectorSpace `bde4c0d` / `10b27d8`) |

### 3.2 Evidence table

Each row was checked by script: the quoted text is present in the named file at the commit and absent from that file in the commit's parents, in both the original and the scrubbed repository, and the two commits carry the same author date. Lines quoted from notebooks are shown without the JSON string escaping of the `.ipynb` file. Rows marked \* were added on 2026-12-14 in response to review; for them only the scrubbed side was checked (`provenance/tools/milestones.py --scrubbed-only`, output in `provenance/verification/milestones-scrubbed-only.json`), and the original hash is taken from the commit map. The author's full check against the private repositories is still to be run for these seven rows.

| Date | Repository | Original | Scrubbed | Technique | File | Line that shows it |
|---|---|---|---|---|---|---|
| 2025-02-24T15:37:03+09:00 | VectorSpace | `46b631b` | `1563c3e` | First commit of the Swift runtime package | `Package.swift` | `name: "VectorSpace",` |
| 2025-03-22T12:32:56+09:00 | AneFactory (`old-main`) | `38c9999` | `dab22e2` | Core ML `StateType` KV cache (key/value cache declared as model state at conversion) | `llama.ipynb` | `states: list[ct.StateType] = [` |
| 2025-03-22T12:32:56+09:00 | AneFactory (`old-main`) | `38c9999` | `dab22e2` | Per-head split attention (query/key/value split per head, per-head einsum) | `llama3ne/attention.py` | `mh_q = query.split(self.head_dim, dim=1) # n_head * (batch_size, head_dim, 1, S)` |
| 2025-03-22T12:32:56+09:00 | AneFactory (`old-main`) | `38c9999` | `dab22e2` | LUT palettization (first use, 4-bit, in a notebook) | `llamaANEtesingreport.ipynb` | `palettization_config = OptimizationConfig(global_config=OpPalettizerConfig(nbits=4))` |
| 2025-03-24T16:20:16+09:00 | VectorSpace | `35edbb0` | `8e6ad8c` | First Core ML state use in Swift (`makeState()` + `prediction(from:using:)`) | `Sources/VectorSpace/CoreMLModel.swift` | `let state = model.makeState()` |
| 2025-04-04T21:33:49+09:00 | AneFactory (`old-main`) | `3d035a1` | `fbc8d33` | Explicit `read_state` / `coreml_update_state` MIL experiments (a small graph that updates a slice of a state buffer) | `stateful.ipynb` | `current_buffer = mb.read_state(input=buffer_state)` |
| 2025-04-16T10:56:40+09:00 | AneFactory (`old-main`) | `605d330` | `ac48e84` | Xcode Core ML performance report, first one committed (16-layer stack, iMac) | `unCached/256unCachedDecoders.mlperf/report.json` | `"osNameAndVersionWithoutBuildNumber" : "macOS 15.3.1"` |
| 2025-04-17T11:39:20+09:00 | AneFactory (`old-main`) | `0d56bd1` | `afd6910` | Xcode Core ML performance reports, iPhone 14 Pro Max 4-layer series and iMac 16-layer series (12 files) | `unCached/iphone4LayerReposrts/64.mlperf/report.json` | `"osNameAndVersionWithoutBuildNumber" : "iOS 18.3.2"` |
| 2025-04-17T21:34:54+09:00 | AneFactory (`old-main`) | `2a4d7d5` | `6d9fa17` | Xcode reports for graphs that read a Core ML state: 4-layer single-token decoder with a 2047-token key cache state (op histogram has `Ios18.readState`, no state-write op) | `unCached/4Layer2048Cache1.mlperf/report.json` | `Ios18.readState` |
| 2025-04-18T19:15:40+09:00 | AneFactory (`old-main`) | `f0576a0` | `86d0182` | Xcode report of a read-only-state decoder: 8 layers, states `keyCache`/`valueCache` only read (`Ios18.readState` x2, no state-write op), new entries returned as outputs `keyToCache`/`valueToCache` | `unCached/8Layer2048Cache1.mlperf/report.json` | `keyToCache` |
| 2025-04-18T22:55:04+09:00 | AneFactory (`old-main`) | `76525af` | `3c5fee7` | Prefill graph vs single-token (ext) graph selected by a prefill flag | `llama3ne/attention.py` | `if Constants.in_prefill:` |
| 2025-04-20T00:05:02+09:00 | AneFactory (`old-main`) | `1f5bcc4` | `3b5bde1` | `ct.EnumeratedShapes` (first use: prefill length and length 1 in one model) | `llamaANEtesingreport.ipynb` | `inputIdsShape = ct.EnumeratedShapes(` |
| 2025-04-20T00:05:02+09:00 | AneFactory (`old-main`) | `1f5bcc4` | `3b5bde1` | Separate `decoderExt` model plus separate `prefillCache` / `extCache` cache-writer models | `llama3ne/InferenceHelper.py` | `self.prefillCache = ct.models.MLModel(f"{folder_path}/prefillCache.mlpackage")` |
| 2025-04-20T00:05:02+09:00 | AneFactory (`old-main`) | `1f5bcc4` | `3b5bde1` | One state object created by the cache writer and passed to the decoder (decoder returns new K/V as outputs, writer stores them) | `llama3ne/InferenceHelper.py` | `output = self.decoderExt.predict(inputs, state)` |
| 2025-04-21T15:31:21+09:00 | AneFactory (`old-main`) | `78b4071` | `3bb1f96` | Layer stack split into two chunks (2 x 8 layers) | `llama3ne/attention.py` | `*[Llama3DecoderLayer(config, layer_idx+8) for layer_idx in range(8)]` |
| 2025-04-22T01:24:27+09:00 | AneFactory (`old-main`) | `77230db` | `aee867f` | Chunked prefill and ext decoders as separate packages (`decoderPrefill1/2`, `decoderExt1/2`) | `llama3ne/InferenceHelper.py` | `self.decoderPrefill1 = ct.models.MLModel(f"{folder_path}/decoderPrefill1.mlpackage")` |
| 2025-04-28T15:29:20+09:00 | VectorSpace | `299c7ee` | `470de93` | `MLState` type named in Swift | `Sources/VectorSpace/CoreMLModel.swift` | `MLState` |
| 2025-05-01T17:31:52+09:00 | AneFactory (`old-main`) | `34a4842` | `e116333` | `ct.EnumeratedShapes` in the converter module | `converter.py` | `inputIdsShape = ct.EnumeratedShapes(` |
| 2025-05-01T22:01:07+09:00 | VectorSpace | `5dd6113` | `abcce06` | Swift runtime drives chunked prefill/ext decoders and cache writers with a state made by `prefillCache` | `Sources/VectorSpace/VectorSpace.swift` | `state1 = model.subModels["prefillCache"]!.makeState()` |
| 2025-06-06T17:14:34+09:00 | AneFactory (`old-main`) | `61ecf0d` | `bc9609e` | Log-domain RMSNorm (`logsumexp`) | `qwen3ne.py` | `log_variance = torch.logsumexp(log_squared, dim=1, keepdim=True) - math.log(hidden_states.shape[1])` |
| 2025-06-15T18:09:48+09:00 | AneFactory (`old-main`) | `ad328a4` | `e97d621` | Multiple enumerated sequence lengths (list of context lengths -> `ct.EnumeratedShapes`); at this commit the key/value cache enters the decoders as enumerated model inputs (`ct.TensorType`), not as Core ML state | `ModelLoader.py` | `def __init__(self, config, seqLens=[64, 256, 512, 1024, 2048]):` |
| 2025-06-17T22:11:03+09:00 | AneFactory (`old-main`) | `16026c7` | `73d57f4` | `inPrefill` input in the decoder graph (prefill/ext switch inside one traced model) | `llama3ne/attention.py` | `inPrefill: torch.Tensor` |
| 2025-06-19T16:21:03+09:00 | VectorSpace | `82aed27` | `aa67ed7` | List of context windows in the Swift runtime configuration | `Sources/VectorSpace/DataModels/Configs.swift` | `public let contextWindows: [Int]` |
| 2025-06-19T19:03:34+09:00 | VectorSpace | `751569b` | `3785680` | Runtime growth to the next larger context window during decoding | `Sources/VectorSpace/VectorSpace.swift` | `func expandExtContextWindow() throws {` |
| 2025-06-19T22:10:37+09:00 | VectorSpace | `5c22b45` | `d25732f` | Context-bucket selection in Swift (smallest window larger than the prompt) | `Sources/VectorSpace/VectorSpace.swift` | `if let appropriateWindow = meta.contextWindows.first(where: { $0 > tokenCount }) {` |
| 2025-06-20T00:09:10+09:00 | VectorSpace | `4b633da` | `111a833` | Decoder chunk count in the Swift model description | `Sources/VectorSpace/DataModels/Configs.swift` | `public let decoderCount: Int = 2` |
| 2025-06-22T17:58:18+08:00 | AneFactory (`old-main`) | `c7789d3` | `f0dad6d` | Converter with `seqLens=[64, 1024, 4000, 8000]` and equal layer groups (`divideTo`) | `converter.py` | `def __init__(self, savingPath: str, convertModel: str, seqLens=[64, 1024, 4000, 8000], totalLayerNum=16, divideTo=2):` |
| 2025-06-23T18:55:35+08:00 | AneFactory (`old-main`) | `d6368c4` | `b99c874` | LM head split into three parts | `llama3ne/attention.py` | `logits = torch.cat([logits_1, logits_2, logits_3], dim=1)` |
| 2025-06-23T18:55:35+08:00 | AneFactory (`old-main`) | `d6368c4` | `b99c874` | 6-bit palettization in the converter module | `converter.py` | `op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)` |
| 2025-06-23T18:55:35+08:00 | AneFactory (`old-main`) | `d6368c4` | `b99c874` | Draft announcement text for the app (mentions an 8000-token context on the Neural Engine) | `reddit.md` | `3. 8000 context length.` |
| 2025-07-02T22:13:42+09:00 | AneFactory (`old-main`) | `3390999` | `609f80c` | OuteTTS work begins (reference pipeline notebook) | `outetts.ipynb` | `import outetts` |
| 2025-07-04T11:24:37+09:00 | AneFactory (`old-main`) | `67b0508` | `e9fd799` | DAC audio decoder rewritten for the Neural Engine (`DacDecoderNE.py`) | `DacDecoderNE.py` | `class Snake1dNE(nn.Module):` |
| 2025-07-05T14:35:34+09:00 | vscoreml | `7d39d21` | `958e93f` | Converter snapshot repository (enumerated `seqLens`, 3-way head, 6-bit palettization in one package) | `converter.py` | `op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, weight_threshold=512)` |
| 2025-07-09T15:46:47+09:00 | AneFactory (`main`) | `8cb3164` | `ebe35a3` | Grouped-channel palettization first mentioned (notebook comment) | `qwen.ipynb` | `granularity='per_tensor',  # You can change to 'per_grouped_channel' if needed` |
| 2025-07-12T14:47:46+09:00 | VSQuant | `1621d05` | `942a4cc` | Sensitive k-means (SKM) palettization of the PyTorch model | `w8a8New.ipynb` | `from coremltools.optimize.torch.palettization import SKMPalettizer, SKMPalettizerConfig, ModuleSKMPalettizerConfig` |
| 2025-07-13T16:50:07+09:00 | AneFactory (`main`) | `4960388` | `9120878` | Speculative-sampling experiments (notebook) | `speculative_sampling_module.ipynb` | `class SpeculativeSamplingModule(nn.Module):` |
| 2025-07-16T18:06:12+09:00 | VSModelTester | `e441f75` | `00486b6` | Model tester app: first commit | `test/testApp.swift` | `struct testApp: App {` |
| 2025-07-17T21:56:53+09:00 | VectorSpace | `bde4c0d` | `10b27d8` | OuteTTS path in the Swift runtime | `Tests/VectorSpaceTests/OuteTtsTest.swift` | `struct OuteTtsTest {` |
| 2025-07-20T01:37:07+09:00 | VSModelTester | `3b465bf` | `6acc8e5` | Tester app creates an `MLState` for its timed predictions (the pressure test's loaded copies get no state until 2025-08-18) | `test/MLModelViewModel.swift` | `var state = model.makeState()` |
| 2025-07-28T14:06:55+09:00 | VectorSpace | `ac7db82` | `a8129ea` | Bucket hop without a cache copy: the window grows inside one `MLState` (the cache concatenation of 2025-06-19 is removed)\* | `Sources/VectorSpace/VectorSpace.swift` | `// Cache expansion is handled by MLState automatically` |
| 2025-07-30T03:58:37+09:00 | AneFactory (`main`) | `a4e2898` | `8ab43c9` | First decoder that reads a Core ML state and has enumerated context shapes: one-layer notebook experiment, mask key length 64 or the full window, `kvCache` declared as `ct.StateType`\* | `stride.ipynb` | `[1, 16, INSEQLEN, SEQLEN]` |
| 2025-07-31T12:09:05+09:00 | AneFactory (`main`) | `9a9af2e` | `f184ad6` | Stateful ext decoder with enumerated context shapes in the converter (`states=[ct.StateType(name="kvCache", ...)]`, enumerated mask key lengths 127 and 64)\* | `converter.py` | `ctInputs = self.shapeLoader.attention.get_coreml_inputs_stride_ext()` |
| 2025-08-01T01:51:49+09:00 | VectorSpace | `f563bde` | `92a3269` | Slot-0 swap in the Swift runtime: the last prompt token is moved to slot 0 (gather with swapped indices)\* | `Sources/VectorSpace/VectorSpace.swift` | `if idx == 0 { return Int32(currentIndex) }` |
| 2025-08-03T13:46:43+09:00 | AneFactory (`main`) | `6bce09c` | `74c47a6` | Separate attention-mask generator model (`convertMask`) | `converter.py` | `self.convertMask()` |
| 2025-08-04T09:11:15+09:00 | AneFactory (`main`) | `4c951e1` | `7f19d6e` | Distinct shape tuples per bucket (`x` widened by the bucket index, the "index game")\* | `ModelLoader.py` | `[1, 1, self.hidden_size + shapeIndex],` |
| 2025-08-07T19:34:28+09:00 | AneFactory (`main`) | `3f9538b` | `a93a8a5` | `OutputMode` (intermediate chunk vs chunk with integrated head) | `NEModels.py` | `class OutputMode(Enum):` |
| 2025-08-07T20:13:13+09:00 | VectorSpace | `663fddc` | `7c11acb` | Integrated-head flag in the Swift model description | `Sources/VectorSpace/DataModels/Configs.swift` | `public let integratedHead: Bool` |
| 2025-08-07T20:26:49+09:00 | AneFactory (`main`) | `b6437a0` | `9dbdfe5` | Layer-chunk split with explicit sizes (`splitLayerSizes`) | `converter.py` | `def __init__(self, savingPath: str, modelPath:str, convertModel: str, seqLens=[2048], splitLayerSizes=[16, 16], integrateHead=False):` |
| 2025-08-10T22:31:53+09:00 | AneFactory (`main`) | `263d323` | `79248df` | The 64-token first bucket prefilled by the ext decoders with a separate 64x65 mask model (`maskPrefill64`)\* | `speedTestP.md` | `3. ext decoder models will handle prefill with contextWindow 64. mask is generated using maskPrefill64.mlmodelc` |
| 2025-08-11T03:06:38+09:00 | VectorSpace | `90fd4b7` | `353c7b1` | Swift runtime loads a separate prefill mask model (commit message: sep prefill) | `Sources/VectorSpace/ModelLoader.swift` | `let subModelURL = modelDirectory.appending(component: "maskPrefill" + ".mlmodelc", directoryHint: .isDirectory)` |
| 2025-08-18T11:34:27+09:00 | VSModelTester | `89650ed` | `b548608` | Tester app keeps one `MLState` per loaded copy in the pressure test\* | `test/MLModelViewModel.swift` | `states.append(loadedModel.makeState())` |
| 2025-08-22T23:55:20+09:00 | AneFactory (`main`) | `bfc424e` | `bb421cb` | Grouped-channel palettization in the converter | `converter.py` | `op_config = ct.optimize.coreml.OpPalettizerConfig(nbits=6, granularity="per_grouped_channel", weight_threshold=512)` |
| 2025-08-31T23:49:53+09:00 | AneFactory (`main`) | `ec4eae1` | `c773874` | Per-head projection modules (`q_heads_proj`) in the model code | `qwen3ne.py` | `self.q_heads_proj = nn.ModuleList([` |
| 2025-09-09T00:39:00+09:00 | AneFactory (`main`) | `2913cf5` | `09e3927` | Gemma 3 model code (`gemma3ne.py`; the file was added empty on 2025-09-06 in 18633f4) | `gemma3ne.py` | `class Gemma3NeRmsNorm(nn.Module):` |

Notes on individual rows:

- **Core ML state cache, 2025-03-22.** The first commit declares `keyCache` and `valueCache` as `ct.StateType` in conversion notebooks. This is ordinary use of the coremltools state API. It is the starting point, not a contribution.
- **Per-head attention, 2025-03-22.** The channels-first tensor layout and the per-head einsum in `llama3ne/attention.py` are those of Apple's published `ml-ane-transformers` reference code. The row dates that form in this project's own file and claims no novelty. The ANEMLL file in the same commit also contains split and einsum operations; the two files were not compared line by line. The later `q_heads_proj` form (2025-08-31) uses one projection module per head.
- **Read-only decoder, 2025-04-17/18.** The 8-layer report was produced by Xcode from a compiled model. Its operation histogram lists `Ios18.readState` twice and no state-write operation; the model's states are `keyCache` and `valueCache` and its outputs include `keyToCache` and `valueToCache`. The Python driver that passes one state object to the decoder and to separate `prefillCache` / `extCache` writer models follows on 2025-04-20, and the Swift runtime does the same on 2025-05-01.
- **Enumerated shapes.** The first use (2025-04-20) enumerates two shapes of one input: the prefill length and length 1. A list of several context lengths appears on 2025-06-15 (`[64, 256, 512, 1024, 2048]`) and the list `[64, 1024, 4000, 8000]` on 2025-06-22. In both, the key/value cache enters the decoders as enumerated model inputs (`ct.TensorType`), the form tried in public in 2023; from 2025-06-11 (commit message "removed state") to the end of July only the cache-writer models declare Core ML state. A decoder that reads a Core ML state and has enumerated context shapes first appears in a one-layer notebook experiment on 2025-07-30 and in the converter on 2025-07-31. These rows were found by searching the scrubbed history (text search for `StateType` and `EnumeratedShapes` in the same conversion); an earlier combination outside those searches cannot be excluded.
- **LM-head split, 2025-06-23.** The ANEMLL file present since the first commit already splits the vocabulary projection into two or eight parts (`ENABLE_VACAB_SPLIT`, `ENABLE_VACAB_SPLIT8`) and has a prefill mode. The row dates the three-part head in this project's own model code.
- **Grouped-channel palettization.** First mentioned in a notebook comment on 2025-07-09; first used in the converter on 2025-08-22. Sensitive-k-means palettization of the PyTorch model starts in VSQuant on 2025-07-12.
- **Bucket hop, 2025-06-19 and 2025-07-28.** The first hop in Swift (2025-06-19) grows the key and value caches by concatenating zeros, i.e. it allocates and copies a larger cache; from 2025-07-28 the window grows inside one `MLState` sized for the largest bucket, without a copy.
- **Tester app state, 2025-07-20 and 2025-08-18.** On 2025-07-20 the app creates a state only in its timing function; in the pressure test, the loaded copies are kept without a state until 2025-08-18, when one `MLState` per copy is retained. Every copy in the pressure test is loaded with `.cpuAndNeuralEngine` and `reshapeFrequency = .frequent` from the first commit on.
- **Performance reports.** Fifteen `report.json` files exist at the head of both AneFactory branches. A first report was committed on 2025-04-16 and replaced the next morning by a set of twelve (six from an iPhone 14 Pro Max, six from an iMac); two more followed later on 2025-04-17 and one on 2025-04-18. Their serial number, device identifier and device name fields are replaced in the scrubbed copy.

## 4. SHA-256 of key source files at the head of each scrubbed repository

Digests are of the file content at the head of `main` in the scrubbed repository. The last column says whether that content is byte-identical to the file at the head of the original private repository; where it is not, the only differences are the replacements listed in section 5.

**AneFactory** - scrubbed head `88c9252dd4f32138c1fc4140d4287652612fec99` (original head `c10fd50`)

| File | SHA-256 | Identical to original |
|---|---|---|
| `converter.py` | `c896be91df0d475ceb8b8832853d79cb241c98ad117dadd6666c06b28ef5743d` | yes |
| `ModelLoader.py` | `9844e609e37464b50da19fe99c5df022e4ab9711ab63eb46c9ca9eb127f5ec9f` | yes |
| `NEModels.py` | `5aa755cf248cad7c96e55c943b17ec40807d06964733e603ff5cb4b24274fbdf` | yes |
| `qwen3ne.py` | `30734345dff5da5d10b634878228b0ae0e234318076aae05cce5d00b80d29cbc` | yes |
| `gemma3ne.py` | `49b06129986766d2c69135c8ae15b27ef3d99ce30e3e8d9c6397805bd5fdcdf4` | yes |
| `DacDecoderNE.py` | `ca074ced311991536400aab6b36f1c8bec68a30425ad2f6c2f740c90b83089b3` | yes |
| `ggufML.py` | `f66c7d7056b6f18afdd9ca7924f9a0c24dfd09b4b24352ec3ab437fafef2624e` | yes |
| `constants.py` | `0c5c065bdfeb2e1276705fb39bafe90eabe1613e84022f0eb9256697dd39e1b3` | no |
| `perplexity_evaluator.py` | `d402cce632f1c9be9af5e8300dde4a36dcab213d1987079c534284c67e054fc6` | no |
| `wa8a.py` | `156e854830047745534d3eb74210da30457c6e3e1e7a4eb3f77dff8b81e7b0bb` | no |
| `Qwen3InferenceHelper.py` | `63745f6354ea24ad6fed2b777a919accf9b19c180a72c66f03345d30ec2003a6` | yes |
| `llama3ne/attention.py` | `141a03559b7dd3c7a60e3f4e24ec2b3f5718a131e2c4a6153b9012a0c83f2336` | yes |
| `speedTest.md` | `8d17c04dca4d744a40d523bd7bfaac649a6bfc8400ab8f9709fb46a3df2afbf1` | yes |
| `speedTest2.md` | `93bf79215414dd867190338b76128f967dec6ac06cecf03f286aa043e9a1b7d5` | yes |
| `speedTestP.md` | `842f7bd50d50fcca2bc0566251f0823ba023d0e1c8e7201d6d858db157754aa2` | yes |
| `perplexity.md` | `b716e252164f0e4646a122d5a69059010284be7736e56efc1d8bd12ae973941b` | yes |

**VectorSpace** - scrubbed head `23d92b44d167c85d9faf036ae28f77ea9d0e794d` (original head `129f7ba`)

| File | SHA-256 | Identical to original |
|---|---|---|
| `Package.swift` | `85e529e557fd7d675e515c4ed7163922331d7d58efab0cbca61c64cb000345f6` | yes |
| `Sources/VectorSpace/VectorSpace.swift` | `2d8aa803f4cebd2515bd82f1efd7d322ded117522155e7dfc375694d60740d2b` | yes |
| `Sources/VectorSpace/ModelLoader.swift` | `5c2b8530bb39cc1cdbe30ebe625636dacd12ae80125ad0f619ab7e59cf08bf4d` | no |
| `Sources/VectorSpace/DataModels/Configs.swift` | `20e519ea0add97625963c675baf4542427f6209841b3e1ca47b77a8bd25eab86` | no |
| `Sources/VectorSpace/SamplingHelper.swift` | `74989e7ca1640af6d18c9a2c643d37bef4c179cf333f0c213129cdf1c005016e` | yes |
| `Sources/VectorSpace/Tokenizer.swift` | `2c440028a5af8d03e240ecb7ebd640ce4d5ff23a9874eb50679e7ee5ca2d5448` | yes |
| `Sources/VectorSpace/Speculative.swift` | `d9fa7e162ed447c8a61e70b9a17ffa04b49046ea4f343b5fbabf4d6c6acd77c9` | yes |
| `Sources/VectorSpace/VSTimer.swift` | `4c1518f92a8e724e7dc13b8fb2112616e889e1bd23f0b06261393b122de66817` | no |
| `Sources/VectorSpace/OuteTts/OuteTts.swift` | `f404616feb4957f991c825bfde2c357e7e74935c7112fae426bf667418e151d4` | no |
| `Tests/VectorSpaceTests/VectorSpaceTests.swift` | `4b821693668be133cf7fa38d1190bb883db4ec051db69b7ec7a5d5cf161a4c00` | no |

**vscoreml** - scrubbed head `003b28c673aaa529675327fe5424a650d7d50d5b` (original head `2422c1c`)

| File | SHA-256 | Identical to original |
|---|---|---|
| `converter.py` | `d6b5fe64bda76c0c5fbac82d570674322c4b7b19b988474a0a871dc804b41170` | yes |
| `ModelLoader.py` | `6911cfc6cb1b1a7a20ce02e20105057929412e1f60846734428deed1d2ea50de` | yes |
| `NEModels.py` | `4ea5afa0c5ee9038f0e1ea0e2b680a605dd34eee190b92e83a46e46b9a867f13` | yes |
| `qwen3ne.py` | `08a4efc59168f0453bef54db585d5c94ba9afc6b39a78296edbbfe85ef4ef5d0` | yes |
| `llama3ne/attention.py` | `141a03559b7dd3c7a60e3f4e24ec2b3f5718a131e2c4a6153b9012a0c83f2336` | yes |
| `ggufML.py` | `79b44e5374f63cb4230c89f00fb80fe0fb91a727285fcb4d5d629e89a0c572ae` | yes |
| `convertScript.py` | `0c126e29ff90d30b21d6025f4eb9c9519ad395b57e35d8a2105e3356f4f8d317` | yes |
| `constants.py` | `0c5c065bdfeb2e1276705fb39bafe90eabe1613e84022f0eb9256697dd39e1b3` | no |
| `readme.md` | `b0387dd27b979c3cd83c1c00bac2448513d932d6b777070f9204c50060397868` | no |

**VSQuant** - scrubbed head `9de6330c86f7282578f8c6475fd185257e8c048a` (original head `2e09d11`)

| File | SHA-256 | Identical to original |
|---|---|---|
| `k_means.py` | `5b1e94f8f9551f97abd5eacaf1e5a729ae97a7c69e4ba9b3cad34607831efb4f` | yes |
| `modeling_qwen3.py` | `1b569d6fade58441370fa80a35b9b7c3425cd8130207a2720de623d45a8cbab4` | yes |
| `modeling_qwen3_ext.py` | `6c7f68a8c8792f88e61cf7b8aacc6ffd23e4d5af5f705dd5c3b8af705b302ef9` | yes |
| `setup.sh` | `4d6f0f83ff385a808b7be2a27cdb1dfabe710dbadfb87aea3d19ac99347fea4d` | yes |
| `copy_kmeans.py` | `f7fb36e2caa1731e84a4aad0f749d243ed216e0e3248982db12a92c299d59509` | yes |
| `copy_qwen3.py` | `bc5ba1d4df5981afb435d760dd815ab2b327f2759b607ecaa8e4f842447b8036` | yes |
| `w8a8New.ipynb` | `7f6ee9f70751ec8c101f162ef6caffec0b051f661cb5d3c4ec05475dd9f31dd5` | no |
| `ptq.ipynb` | `030e618bbff9458b8818931009f957932144991a2a80f4f3b7c5864a104c90a0` | no |

**VSModelTester** - scrubbed head `0e8f509bbde7df53cda9f0edd4fb9b89a61cef25` (original head `495627e`)

| File | SHA-256 | Identical to original |
|---|---|---|
| `test/MLModelViewModel.swift` | `07dbb2ebd4a4972f778a76ef99e6f232a36cffafe1aacac0cad37c21d0b688fb` | yes |
| `test/ContentView.swift` | `b45f70149ffdf6f52193808fed7fe7d3527749c852627c00236258ac48e6d5be` | yes |
| `test/PressureTestView.swift` | `62cd2987070eb7c6d5db024a6c69dca9789de059c77c5413cd49e708ac9f4029` | yes |
| `test/CacheModelView.swift` | `b8a80601cd806bb35343464f92e14bb2b7722de2cd5b217d943a1e94aa75154d` | yes |
| `test/SingleModelView.swift` | `d49006d59fb626b0fadbab6d77e2477119c37e5dd4cec03784bff036f0b9687c` | yes |
| `test.xcodeproj/project.pbxproj` | `a763178ebff4170ac0465c7ff5d0413665bc85a67badd5eecebdc26d5153f43e` | no |

## 5. How the histories were scrubbed

Tool: `git-filter-repo` driven by `provenance/tools/scrub_history.py`, run on a fresh `git clone --mirror --no-local` of each private repository. The private repositories were not modified. Sensitive values (names, e-mail addresses, serial numbers, device identifiers, the voice-profile signature) are derived from the original repository while the script runs; they are not stored in the script, in this file, or in any log.

Rules applied to every version of every file in every commit:

1. **Credentials.** Strings matching `ghp_…`, `github_pat_…`, `gho_/ghs_/ghu_/ghr_…` and `hf_…` (20 or more token characters) are replaced with `***REMOVED***`.
2. **Device identifiers.** In the Xcode performance reports the values of `serialNumber`, `deviceID` and `displayName` are replaced with `***REMOVED***`; the same literal values are also replaced wherever else they occur.
3. **Personal paths.** `/Users/<name>/` becomes `/Users/USER/` (also in the JSON-escaped form), `/Volumes/<name>/` becomes `/Volumes/VOLUME/`, and per-user temporary directories become `/var/folders/XX/XXXXXXXX`.
4. **Names.** Xcode file headers "Created by … on <date>" name `voilatekku`. Remaining occurrences of the author's name are replaced with `<name>` (in a text-to-speech test sentence) or `***REMOVED***`; an identifier that contained the name is renamed `personalSpeaker`.
5. **Signing team.** `DEVELOPMENT_TEAM = …;` in the Xcode project is emptied.
6. **Hosted-asset identifiers.** UUIDs noted on their own line under a label in a scratch note are zeroed.
7. **Personal voice profile in notebook output.** Three output lines of one notebook version that printed a speaker profile created from a recording of the author are replaced with `[REDACTED: personal voice profile]`.
8. **Identities.** Every author and committer is rewritten to one fixed placeholder identity of the `voilatekku` organisation (`NEUTRAL_NAME` and `NEUTRAL_EMAIL` in `provenance/tools/scrub_history.py`); the placeholder address is not deliverable and belongs to no person. Dates are untouched. One commit subject that contained the author's name has the name replaced.

Files deleted from all history: the configuration profile (`*.mobileconfig`); the personal voice-profile JSON; every `xcuserdata/` directory; `.DS_Store`; audio files and model-weight formats (one generated `.wav` file existed; no model weights were ever committed); and the directory `Sources/VectorSpace/Models/meta-llama/` of the Swift package, which held a vendored copy of the Llama 3.2 tokenizer and configuration files (third-party files under Meta's licence, 9 MB) and Hugging Face cache metadata.

Kept on purpose: `speakerDict.json` in the Swift package. It is equal, field for field, to the profile that `interface.load_default_speaker("EN-FEMALE-1-NEUTRAL")` of the OuteTTS library printed in two versions of `outetts.ipynb` in AneFactory, so it is the library's default speaker and not a recording of a person. It was not compared with the upstream file itself.

No commit was dropped, including commits left empty by the deletions.

| Repository | Distinct author/committer identities found | Credential strings replaced | Report fields replaced | Path replacements | File headers renamed | Other name replacements | File versions changed | Paths deleted from history |
|---|---|---|---|---|---|---|---|---|
| AneFactory | 3 | 40 | 48 | 341410 | 0 | 9 | 554 | 3 |
| VectorSpace | 3 | 0 | 0 | 915 | 183 | 11 | 281 | 6 |
| vscoreml | 1 | 0 | 0 | 10 | 0 | 0 | 4 | 0 |
| VSQuant | 3 | 34 | 0 | 101 | 0 | 0 | 22 | 0 |
| VSModelTester | 2 | 0 | 0 | 0 | 4 | 0 | 5 | 3 |

Counts are per file version across all history, so one secret committed in several versions of a notebook is counted once per version. Identities are counted as distinct name and e-mail pairs over authors and committers.

**The credentials must still be revoked.** Removing a token from history does not make it safe: two Hugging Face tokens and one GitHub fine-grained token were committed to the private repositories and to their remote. They should be treated as exposed whether or not the histories are published.

## 6. Verification

`provenance/tools/verify_history.py` compares each scrubbed repository with its original. Results (full logs in `provenance/verification/`):

| Repository | Commits original / scrubbed | Dates of every commit equal | Parent links preserved | Identities after | `git fsck --full --strict` | Sensitive-pattern matches in `git log -p --all` | gitleaks, default rules | gitleaks, with documented allow-list |
|---|---|---|---|---|---|---|---|---|
| AneFactory | 294 / 294 | yes | yes | 1 | clean | 0 | 6 | 0 |
| VectorSpace | 224 / 224 | yes | yes | 1 | clean | 0 | 2 | 0 |
| vscoreml | 4 / 4 | yes | yes | 1 | clean | 0 | 0 | 0 |
| VSQuant | 24 / 24 | yes | yes | 1 | clean | 0 | 5 | 0 |
| VSModelTester | 22 / 22 | yes | yes | 1 | clean | 0 | 0 | 0 |

- The pattern search covers 21 patterns over the complete patch history and commit headers: token prefixes, private-key blocks, `/Users/`, `/Volumes/` and `/var/folders/` paths other than the placeholders, `@gmail`, any e-mail address other than the neutral one, `xcuserdata`, `.mobileconfig` and `.DS_Store` as tracked paths, a non-empty signing team, non-redacted report identity fields, file headers naming anyone else, and the literal serial numbers, device identifiers, e-mail addresses, name tokens and voice transcript taken from the original repository. All counts are zero.
- gitleaks 8.30.1 with its default rules reports 13 findings in total, all from the `generic-api-key` rule and all examined: a Python import of two class names in the Hugging Face Qwen3 model file and in notebooks, Core ML operation names printed in a notebook output, and the label of a Swift dictionary initialiser in a unit test. None is a secret. With those three fragments allow-listed (`provenance/tools/gitleaks-allowlist.toml`, which quotes them) gitleaks reports zero findings in every repository. The token-specific rules of gitleaks (GitHub, Hugging Face), which fire on the original repositories, report nothing on the scrubbed ones.
- The commit maps written by git-filter-repo (`provenance/commit-maps/<repo>.commit-map.txt`, original hash then scrubbed hash) are one-to-one.

## 7. Reproducing

With the private repositories (author only):

```sh
# needs: git, git-filter-repo, gitleaks, python3, and read access to the private repositories
python3 provenance/tools/scrub_history.py  /path/to/private/AneFactory  /tmp/AneFactory.git
python3 provenance/tools/verify_history.py /path/to/private/AneFactory  /tmp/AneFactory.git \
        --gitleaks-config provenance/tools/gitleaks-allowlist.toml
```

Without them (anyone who has the bundles): clone each bundle as a bare repository into one directory, then

```sh
python3 provenance/tools/milestones.py --scrubbed-only <dir-with-the-five-<repo>.git> > milestones-check.json
```

checks every row of the evidence table against the scrubbed history alone (quoted line introduced by the scrubbed commit, author date as printed), using the commit maps in `provenance/commit-maps/`. It cannot check the original side, which needs the private repositories; `provenance/README.md` lists what a reader can and cannot verify.

The scrub is deterministic: the same original repository and the same script give the same scrubbed hashes. This was checked by running it twice on every repository.
