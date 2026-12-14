# ModelTester: on-device load and timing harness

A small SwiftUI app for iPhone and iPad that was used during development to answer three
questions about converted Core ML models on a real device:

1. How long does one prediction of a given model chunk take on the Neural Engine?
2. How many model instances can be loaded at the same time before loading fails or the app is
   killed? (the "pressure test")
3. Does a model that writes into a Core ML state actually change the state where it should?

It is a scratch tool: model names and input shapes are hard-coded and were edited by hand for
each experiment, and it records nothing to disk. It is published because the project's
measurement notes rely on it. Numbers labelled "App" in those notes were read off this app's
screen, and the "pressure" / "memory load" counts come from its pressure test. This README
states exactly what the code does so those numbers can be interpreted.

No models are included, and no new measurements were made for this release.

## History and state of the code

* Xcode project created 2025-06-20 (file headers); 22 commits from 2025-07-16 to 2025-08-18 in
  the original private repository, plus one commit on 2026-08-29 that preserved the local
  working copy.
* The sources here are that final working copy. It differs from the 2025-08-18 commit only in
  `MLModelViewModel.swift`: the hard-coded input shapes (hidden size 2560 with 300-token
  shapes before, hidden size 1024 with 64-token shapes now) and two stray lines whose removal
  makes the file compile. The 2025-08-18 commit itself does not compile (checked).
* Because shapes and model names were edited between experiments, the exact code state behind
  any individual number in the measurement notes is not recorded.

## Building

Requirements: iOS 18.0 deployment target, iPhone or iPad, and a recent Xcode. Xcode 16.3 or
later is expected to be necessary because the code has a trailing comma in an argument list (a
Swift 6.1 feature); only Xcode 26.6 was tried for this release. The app uses the `MLTensor` /
`MLState` prediction API of iOS 18.

Signing has been neutralised for publication (see `CHANGES.md`): `DEVELOPMENT_TEAM` is empty and
the bundle identifiers are the placeholders `org.example.ModelTester`,
`org.example.ModelTesterTests` and `org.example.ModelTesterUITests`. To run on a device, select
your own team and a unique bundle identifier in *Signing & Capabilities*.

The app target carries two entitlements (`ModelTester/ModelTester.entitlements`), present since
the first commit:

* `com.apple.developer.kernel.increased-memory-limit`
* `com.apple.developer.kernel.extended-virtual-addressing`

They raise the memory the process may use on supported devices and therefore directly affect
the pressure-test counts. Your provisioning profile must allow them, or they must be removed, in
which case counts are not comparable with the original notes.

Compile check without signing (what was run for this release, see the end of this file):

```bash
xcodebuild -project ModelTester.xcodeproj -scheme ModelTester \
  -destination 'generic/platform=iOS Simulator' \
  -derivedDataPath /tmp/modeltester-build \
  CODE_SIGNING_ALLOWED=NO CODE_SIGNING_REQUIRED=NO CODE_SIGN_IDENTITY="" build
```

The Neural Engine is not available in the Simulator; a Simulator build only shows that the code
compiles.

## Adding models

The app loads compiled models from its own bundle by fixed name:

| Name in bundle | Used by |
| --- | --- |
| `cache.mlmodelc` | "Single Model" and "Cache Model" screens |
| `decoder0.mlmodelc`, `decoder1.mlmodelc`, ... | "Pressure Test" screen |

Copy `.mlpackage` (Xcode compiles them) or `.mlmodelc` files with these names into the
`ModelTester/` folder. The folder is a file-system-synchronised group, so its contents become
part of the app target without editing the project. `.gitignore` keeps model files out of git.
To test *N* copies of one model, add *N* copies named `decoder0` ... `decoder{N-1}`; each
instance is loaded from its own file.

All models are loaded with `computeUnits = .cpuAndNeuralEngine`.

## The screens

### 1. Single Model: per-prediction time

* **Load Single Model** loads `cache.mlmodelc` (the app crashes if it is missing: the lookup
  is force-unwrapped) and shows the model description.
* The segmented control **0 / 1 / 2 / 3** picks one of four hard-coded input sets (default 1).
  All tensors are `Float16`; `x` and `posIds` are uniform random, `mask` is all zeros:

  | Option | `x` | `mask` | `posIds` | Corresponds to |
  | --- | --- | --- | --- | --- |
  | 0 | `[1, 64, 1024]` | `[1, 1, 64, 65]` | `[64, 1]` | prefill of 64 tokens |
  | 1 | `[1, 1, 1024]` | `[1, 1, 1, 64]` | `[1, 1]` | one decode step, context 64 |
  | 2 | `[1, 2000, 1024]` | `[1, 1, 2000, 2001]` | `[2000, 1]` | prefill of 2000 tokens |
  | 3 | `[1, 1, 1025]` | `[1, 1, 1, 4000]` | `[1, 2]` | one decode step, context 4000 |

  Hidden size 1024 is Qwen3-0.6B. In option 3 the extra element in `x` (1025) and `posIds`
  (width 2) is the converter's dummy dimension that makes each enumerated shape unique; it
  selects the second context bucket.
* **Run Predictions (1 + 20)** creates a fresh `MLState`, then:
  1. times **one** prediction: "First prediction". The timed interval also contains a
     `print(inputs)` of the input tensors to the console.
  2. times a loop of **50** further predictions with the same inputs and the same state and
     divides by 50: "Average time". The button and the result label say 20; the loop has run 50
     iterations since 2025-08-06 (20 before that).

  Both values are wall-clock milliseconds from `CFAbsoluteTimeGetCurrent()`. Each loop
  iteration is one `prediction(from:using:)` call. The loop contains a second step (feeding
  an output named `var_7002` into a separate `cacheUpdate` model), but that model is no longer
  loaded (commented out on 2025-08-18), so the step never runs.

  Not measured: model load or compile time, tokenisation, sampling, or anything outside the
  single model chunk in the bundle. Outputs are discarded. Random inputs mean the numbers
  describe compute time for a shape, not model behaviour.

### 2. Pressure Test: how many instances load

Controls: a stepper **Models to load** (*N*, 1 to 30, default 5) and three buttons.

* **Compile All** loads `decoder0` ... `decoder4` one after another and immediately discards
  each (the count is fixed at 5; it was 15 before 2025-08-18; it ignores *N*). Its purpose is to
  trigger the on-device compilation for the Neural Engine once, so that the loads that follow
  are not dominated by it.
* **Load Into Memory** is the test. It first drops any models loaded earlier, then, for
  `i = 0 ... N-1`, sequentially on a background task:
  1. looks up `decoder{i}.mlmodelc` in the bundle; if the file is absent it logs
     "Model decoder{i} not found in bundle" and **skips it without failing**;
  2. creates the `MLModel` with `.cpuAndNeuralEngine` and the optimisation hint
     `reshapeFrequency = .frequent`, and keeps it alive in an array;
  3. calls `makeState()` on it and keeps the `MLState` alive in a second array (added on
     2025-08-18; before that no state was created);
  4. appends "Loaded model {i} into memory" to the on-screen log.

  At the end it logs "Finished loading K models into memory" and the screen shows
  **Models loaded: K**.
* **Release All** drops the models. The array of states is never emptied while the app runs,
  so states from earlier runs stay allocated; relaunch the app between runs for clean numbers.

**What the test counts.** *K* is the number of model instances, each with one state, that
exist in the process at the same moment after loading them one by one. Every pressure count
recorded in the 2025 notes predates 2025-08-18, so for those counts no state was created: they
count model instances only. The notes do not define
their pressure figure; as far as it can be reconstructed from the code, it is the largest *N*
for which a run reached "Finished loading" with *K = N* and the app stayed alive. Points that
matter when reading such a number:

* **No prediction is run** on the loaded instances. The test measures whether instances can be
  *loaded* side by side, not whether they can all run.
* The app shows a failure in only one case: `MLModel(contentsOf:)` throws. Then the error is
  displayed and all instances from that run are released. If the system terminates the app for
  memory instead, there is no message; the app is simply gone. The app does not log which of
  the two happened, nor the last index reached, to disk. The notes' qualifiers (">=", "crashes
  after a while") are the author's observations.
* A reported *K* smaller than *N* without an error means files were missing from the bundle,
  not that loading failed.
* 30 is the stepper's maximum; a count of 30 is a lower bound.
* The result depends on the device, the OS version, the two entitlements above, what else is
  running, and on whether the models had been compiled before.
* Memory figures quoted next to pressure counts in the notes (for example "wired memory") were
  not produced by this app. The one size the app prints, `malloc_size` of the `MLModel` object,
  is the size of that Swift/Objective-C object's own heap block and says nothing about the
  model's memory use.

### 3. Cache Model: does a state write land

* **Load cache.mlmodelc** loads the model and shows its description.
* **Run Prediction** builds inputs `x` = `[1, 1, 1024]` filled with 2.0, `seqStart` = `[100]`
  (`Int32`), and one random `[1, 1, 128]` tensor passed as `cos`, `sin` and `mask`; creates a
  state; runs one prediction; then reads the state named `kvCache` and prints five values from
  each of six locations (`[0|1, 11, 100, 0..4]`, `[0|1, 0, 99, 0..4]`, `[0|1, 11, 99, 0..4]`)
  to the Xcode console.

The check is manual: after a write at position 100, row 100 should hold new values and row 99
should not. Nothing is shown in the app on success; only errors appear on screen. The input
names (`cos`, `sin`, `seqStart`) belong to an intermediate model interface from late July 2025
(this screen was added on 2025-07-24) and differ from the final converter's inputs (`x`,
`mask`, `posIds`), so the screen does not work with current models without editing.

## Layout

```
ModelTester.xcodeproj/        project and one shared scheme ("ModelTester")
ModelTester/                  the app: ContentView (tab bar), SingleModelView, PressureTestView,
                              CacheModelView, MLModelViewModel (all logic), entitlements, assets
ModelTesterTests/             empty unit-test target generated by Xcode
ModelTesterUITests/           unmodified Xcode UI-test templates
```

There is no third-party code. The two test targets are Xcode's templates and test nothing.

## Build verification for this release

Run with Xcode 26.6 (iOS 26.5 SDK), code signing disabled, derived data outside the repository:

| Command | Result |
| --- | --- |
| `build`, destination `generic/platform=iOS Simulator` | BUILD SUCCEEDED |
| `build`, destination `generic/platform=iOS` (device architecture, unsigned) | BUILD SUCCEEDED |
| `build-for-testing`, destination `generic/platform=iOS Simulator` | TEST BUILD SUCCEEDED |

The compiler reports warnings (unused values, a captured variable that Swift 6 language mode
would reject); they are in the original code and were left alone. The app was **not** launched,
on a device or in the Simulator, for this release: no model was loaded and no screen was
exercised. A native macOS destination does not exist for this project (the only Mac destination
is "Designed for iPad"), and it was not tried.
