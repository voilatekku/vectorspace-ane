# screenshots/ — the images behind the end-to-end numbers

Nine PNG files, byte-identical copies of files in the author's private `VectorSpaceAppScreenshots` repository
(single archival commit `1d93da4`, 2026-08-29). Only the file names were changed (spaces to hyphens, `.PNG` to `.png`).
`MANIFEST.csv` gives the original name, size, pixel dimensions, SHA-256 and the values read off each image.

Every image was looked at before copying. None shows a person's name, an account, a notification, a file path or a
device identifier. Embedded metadata is limited to the word "Screenshot", pixel dimensions, a colour profile and, for
the iPhone images, a capture time.

## What each image shows

All eight chat screenshots show the same thing: the user message "Tell me a joke.", a short reply, and under the
reply a line of the form `TTFT: <x>s  <y> t/s`. **Nothing inside an image names the device, the model or the backend.
Those come from the file name alone.**

| File | Original name | Shows | TTFT | Rate | Capture date |
|---|---|---|---|---|---|
| `mac-0.6B-VS.png` | `Speed UI/mac 0.6B VS.png` | macOS window, dark appearance | 0.05 s | 127.2 t/s | none in file |
| `mac-0.6B-MLX.png` | `Speed UI/mac 0.6B MLX.png` | macOS window, light appearance | 0.06 s | 55.0 t/s | none in file |
| `mac-4B-VS.png` | `Speed UI/mac 4B VS.png` | macOS window, dark appearance | 0.09 s | 26.5 t/s | none in file |
| `mac-4B-MLX.png` | `Speed UI/mac 4B MLX.png` | macOS window, light appearance | 0.22 s | 36.0 t/s | none in file |
| `iPhone14-0.6B-MLX.png` | `Speed UI/iPhone14 0.6B MLX.PNG` | full iPhone screen, 1290 x 2796 px | 0.10 s | 63.5 t/s | 2025-10-28 14:49 |
| `iPhone14-4B-MLX.png` | `Speed UI/iPhone14 4B MLX.PNG` | full iPhone screen, 1290 x 2796 px | 0.53 s | 18.7 t/s | 2025-10-28 14:33 |
| `iPhone16-0.6B-MLX.png` | `Speed UI/iPhone16 0.6B MLX.PNG` | full iPhone screen, 1320 x 2868 px | 0.06 s | 130.2 t/s | 2025-10-28 15:15 |
| `iPhone16-4B-MLX.png` | `Speed UI/iPhone16 4B MLX.PNG` | full iPhone screen, 1320 x 2868 px, on-screen keyboard visible | 0.41 s | 19.3 t/s | 2025-10-28 15:31 |
| `instruments-trace-M3.png` | `mac.png` | Instruments window: Metal Application, GPU, Time Profiler, Core ML and Neural Engine tracks; the GPU and Metal-device rows are labelled "M3"; "167 of 547 Graphs" | n/a | n/a | none in file |

## What can and cannot be concluded

- "VS" in a file name means the VectorSpace (Neural Engine) backend and "MLX" the MLX backend of the same chat app.
  This reading of the file names is the author's convention; the images do not confirm it.
- There are **no VectorSpace screenshots for any iPhone**. All four iPhone images are MLX baselines.
- 1290 x 2796 px is the screen size of the iPhone 14 Pro Max (among others); 1320 x 2868 px is that of the
  iPhone 16 Pro Max. The exact models are not recorded.
- The two "VS" Mac images are in dark appearance with message times of 22:19 to 22:26; the two "MLX" Mac images are in
  light appearance with message times of 01:18 and 14:44 to 14:45. The backends were therefore captured in different sessions.
  The Mac images carry no date.
- `instruments-trace-M3.png` is the only evidence anywhere in the records that the Mac has an M3 chip. It contains no
  number that is used in the ledger and does not say what workload was traced.
- The 4B Mac values contradict the author's note (`../raw/VectorSpaceAppScreenshots/speeddata.md:12-13`); see claims
  `e2e-mac-4b-vs-conflict` and `e2e-mac-4b-mlx-conflict` in `../LEDGER.md`.

## Not copied

Four generated marketing images, a folder of unrelated UI screenshots, a marketing draft and a patent draft from the
same repository: none of them backs a number.
