# Changes relative to the original tester app

Source: the private repository "VSModelTester" at its last commit (2026-08-29, "Preserve local
changes before archival"; the last functional commit is 2025-08-18). The app's behaviour is
unchanged; the seven files that contain its logic and views are byte-identical to the source.

## Removed

| What | Why |
| --- | --- |
| `test.xcodeproj/xcuserdata/**` and `test.xcodeproj/project.xcworkspace/xcuserdata/**` (5 files: interface state of two macOS user accounts, a breakpoint list, two scheme-management lists) | Per-user Xcode state; contains user account names and local paths |
| The `.git` history | Not published |

## Signing and identifiers (behaviour change: the project no longer signs out of the box)

| Setting | Before | After | Why |
| --- | --- | --- | --- |
| `DEVELOPMENT_TEAM` (6 build configurations) | the author's Apple developer team ID | `""` | Personal identifier |
| `PRODUCT_BUNDLE_IDENTIFIER`, app | an identifier under the author's organisation domain, ending in `.test` | `org.example.ModelTester` | Neutral placeholder |
| `PRODUCT_BUNDLE_IDENTIFIER`, unit tests | same domain, ending in `.testTests` | `org.example.ModelTesterTests` | Neutral placeholder |
| `PRODUCT_BUNDLE_IDENTIFIER`, UI tests | same domain, ending in `.testUITests` | `org.example.ModelTesterUITests` | Neutral placeholder |

`CODE_SIGN_STYLE = Automatic`, `CODE_SIGN_IDENTITY = "Apple Development"` and the entitlements
file are unchanged. To run on a device you must pick a team and a unique bundle identifier.

## Renamed (no behaviour change)

The project, its targets and its folders were all called `test`, which is easy to confuse with
a tests directory inside a repository.

| Before | After |
| --- | --- |
| `test.xcodeproj` | `ModelTester.xcodeproj` |
| target / product / module `test` (`test.app`) | `ModelTester` (`ModelTester.app`) |
| targets `testTests`, `testUITests` | `ModelTesterTests`, `ModelTesterUITests` |
| folders `test/`, `testTests/`, `testUITests/` | `ModelTester/`, `ModelTesterTests/`, `ModelTesterUITests/` |
| `test/testApp.swift`, `struct testApp` | `ModelTester/ModelTesterApp.swift`, `struct ModelTesterApp` |
| `test/test.entitlements` | `ModelTester/ModelTester.entitlements` (content identical) |
| `testTests/testTests.swift`, `struct testTests`, `@testable import test` | `ModelTesterTests/ModelTesterTests.swift`, `struct ModelTesterTests`, `@testable import ModelTester` |
| `testUITests/testUITests.swift`, `class testUITests` | `ModelTesterUITests/ModelTesterUITests.swift`, `class ModelTesterUITests` |
| `testUITests/testUITestsLaunchTests.swift`, `class testUITestsLaunchTests` | `ModelTesterUITests/ModelTesterUITestsLaunchTests.swift`, `class ModelTesterUITestsLaunchTests` |

In `project.pbxproj` this is a textual replacement of the three names (paths, product names,
`TEST_HOST`, `TEST_TARGET_NAME`, `INFOPLIST_FILE`, `CODE_SIGN_ENTITLEMENTS`,
`DEVELOPMENT_ASSET_PATHS`, comments). Object identifiers and all other build settings are
untouched.

## Edited

| File | Before | After | Why |
| --- | --- | --- | --- |
| Header comments of the four Xcode-template files (`ModelTesterApp.swift` and the three test files) | `Created by <first name> on 2025/06/20.` | `Created on 2025/06/20.` | Personal name |
| `.gitignore` | `*.mlpackage`, `*.mlmodelc` | adds `*.mlmodel`, `xcuserdata/`, `*.xcuserstate`, `DerivedData/`, `build/`, `.DS_Store` | Keep per-user state and build products out |

## Added

| File | Why |
| --- | --- |
| `ModelTester.xcodeproj/xcshareddata/xcschemes/ModelTester.xcscheme` | The original had only an auto-generated per-user scheme (inside the removed `xcuserdata`). A shared scheme makes `xcodebuild -scheme ModelTester` work from a clean checkout. It builds the app target and uses an auto-created test plan. |
| `README.md`, `CHANGES.md` | Documentation |

## Byte-identical to the source

`CacheModelView.swift`, `ContentView.swift`, `MLModelError.swift`, `MLModelViewModel.swift`,
`PredictionResult.swift`, `PressureTestView.swift`, `SingleModelView.swift`, `Info.plist`, the
entitlements file, the asset catalogues and `project.xcworkspace/contents.xcworkspacedata`.

Known oddities in that code were left as they are and are described in `README.md` (labels that
say 20 runs while the loop does 50, a timed interval that includes a `print`, states that are
never released, a force-unwrapped model lookup, unused code paths).
