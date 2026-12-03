# ECT Crack Chat - developer notes

A local desktop app: chat on the left, figures on the right. The user asks (in English or
Vietnamese) to draw, crop borders, boost contrast or detect cracks in ECT scan files (TDMS); a
Claude agent answers in English and its tools draw the figures. The previous Tkinter app is gone
(git tag `legacy-app`).

## Layout

- `data/` - raw TDMS scans. **Read-only** (denied in .claude/settings.json).
- Files the user opens with the 📄 button (desktop.py `pick_scans`, POST /api/scans/open,
  scan.open_file) stay where they are and get the id `opened/<stem>`; `app/state/opened_scans.json`
  maps ids to paths (scan_path/scan_id/catalog read it, also in run_python's child). The
  benchmark, the ONNX check and the smoke test use `catalog(opened=False)` (data/ only).
- `results/labels/` - DRAFT crack labels; only a person edits them (denied too).
- `results/model/crack_yolo.pt` - trained YOLO11n weights (gitignored, keep the file).
  `crack_yolo.onnx` is its export, what the app actually runs (onnxruntime, ~50 MB instead of
  torch's 1+ GB, which made detection crash this PC). After retraining, re-export and verify with
  `python -m app.tools.export_onnx` (needs torch; the CUDA torch in the user's Python often cannot
  load here, so use the CPU-only venv `D:\Claude\ect-onnx-export\venv\Scripts\python`). It must
  print OK: identical boxes to PyTorch on every readable scan. The export is dynamic-shape because
  ultralytics predicts with rect letterboxing (150 x 101 -> 320 x 224), not a square.
- `scripts/` - the lab's own code (dataloader.py: reshape_raster, LPF; plot_all_1Hall_heatmaps.py).
  Reference only; the app re-implements what it needs with scipy.
- `app/backend/ect/` - processing library, pure functions: scan.py (read, serpentine fix,
  catalogue, name resolution), process.py (lpf, crop, detrend, enhance), detect.py (YOLO,
  threshold, measure, labels), render.py (matplotlib PNGs in mm), interactive.py (the same figures
  as data: whole float32 grids, never clipped or resampled, for the viewer).
- `app/backend/agent/` - the chat agent on the Claude Agent SDK: tools.py (MCP tools), hooks.py
  (PreToolUse/PostToolUse/UserPromptSubmit), memory.py, session.py, system_prompt.md,
  python_tool.py (run_python: the agent's own code in a child process; an audit hook limits
  writes to app/state/work/<chat>/ and blocks subprocesses, network and registry writes;
  ECT_PYTHON_TOOL=0 turns it off), sysmem.py (free commit memory).
- `app/agent_home/` - the agent's working folder: CLAUDE.md (its fixed knowledge) and
  `.claude/skills/` (auto-analysis = do the whole pipeline without asking, border-crop, contrast,
  crack-detection, drawing, processing-explained, python-analysis). Those are the agent's
  instructions, not yours; a new skill must also be added to SKILLS in session.py.
  processing-explained quotes numbers from the benchmark: after changing a processing default,
  re-run the benchmark and update the numbers there.
- `app/tools/` - developer scripts: export_onnx.py; benchmark.py (`python -m app.tools.benchmark`,
  ~40 s, every processing step with its alternatives scored against the draft labels, output in
  results/benchmark/, gitignored like the other generated results).
- `app/backend/server.py` - FastAPI, SSE chat stream. Normally started by app/desktop.py on a
  free 127.0.0.1 port inside the desktop program (standalone: port 8765, for debugging).
- `app/desktop.py` - the program: pywebview window (WebView2), splash, js_api for opening /
  saving images. The user wants a desktop program, never a browser link.
- `app/frontend/index.html` - the user's Google AI Studio design, connected to the backend. Its
  original "local simulation" (fake heatmaps and invented numbers) was removed on purpose; never
  bring back simulated results.
- `app/frontend/viewer.js` + `viewer.css` - the interactive figures on the right (plain JS, no
  library, offline): hover readout, pins, zoom, profile, 2D/3D. The maps always fill one screen of
  the stage; the profile and the pin table go under them and the stage scrolls (plain wheel
  scrolls, Ctrl+wheel zooms), so pinning never shrinks a map. The top bar's − 100% + control zooms
  whatever is shown (viewer.js zoomBy/zoomFit/zoomLevel for maps, index.html setImageZoom for pictures). The 3D is a software renderer with
  a depth buffer, on purpose (no GPU, exact picking). Every number comes from interactive.py's
  grids. A tool that draws a map must return both `png` (for the model, saving and the filmstrip)
  and `data` (interactive.figure); a figure without `data` is shown as a picture. The data is
  stored as `<id>.data.gz` next to the PNG and served at /api/images/<id>/data.
- `app/state/` - runtime images, memory.json, logs, run_python work folders (gitignored).

## Run and test

- Python env: `.venv` (created with `--system-site-packages`, so torch/ultralytics come from the
  user's Python 3.14). Always use `.venv/Scripts/python`.
- App: "ECT Crack Chat.lnk" / `run_app.bat` (= `.venv/Scripts/pythonw -m app.desktop`, log in
  app/state/desktop.log). Backend alone for debugging: `.venv/Scripts/python -m app.backend.server`.
- Smoke test: `.venv/Scripts/python -m app.tests.smoke_ect [--yolo]`. A PostToolUse hook runs it
  after every edit under `app/backend/ect/`; fix a failure before moving on.
- Expected values: cambien_4lop_2 R 1.7 V 300 kHz -> z_top5 10.35; P 0.3 V 20 kHz 145x95 -> 9.17.
- Lint: `pylint app`, settings in `.pylintrc` (errors fail, the rest is reported; scripts/ is not
  linted). GitHub Actions runs it on every push (.github/workflows/pylint.yml, Python 3.14, the
  requirements minus ultralytics/onnx). pylint is not in .venv; locally:
  `PYTHONPATH=D:/Claude/ect-pylint/lib .venv/Scripts/python -m pylint app`.

## Rules

- **No API.** The agent runs on this PC's Claude Code login through the SDK's bundled CLI.
  Never add an ANTHROPIC_API_KEY path or the `anthropic` client; server.py strips API keys.
- **Memory is tight on this PC** (2 GB pagefile, commit limit ~17.7 GB, often nearly full).
  Keep `OPENBLAS_NUM_THREADS=2`; don't start extra Python processes (run_python's child is the
  exception: it checks free commit first and exits after each run). Never import torch in the
  app: the CUDA build cannot even load here ("paging file is too small"), and loading it during
  a detection once starved the CLI to death. YOLO runs on onnxruntime; the threshold detector is
  the fallback if that fails.
  Each chat's bundled Claude Code CLI commits ~0.5 GB; with under ~1 GB free commit it dies at
  start-up with exit 0xC0000409 or 0x80000003 and an empty stderr - that is memory, not code.
  So server.py keeps one live CLI (idle chats resume via `resume=`), and session.py starts it
  with CREATE_NO_WINDOW (under pythonw it would otherwise get its own terminal window).
- Run the server without `--reload`: the SDK needs the Proactor event loop on Windows.
- Anti-sawtooth is the lab's method: reshape_raster + direction alignment + LPF (Hamming FIR,
  order 24, cutoff 0.3, pad 50, delay removed) down each column + median 3; bilinear display.
- Coordinates: boxes and mm values are in the ORIGINAL grid frame (before crop) everywhere. Scan
  point i covers [i, i + 1) x pitch; its position is the centre, (i + 0.5) x pitch (render.cell_of,
  viewer.js and the profiles agree on this).
- The frontend contract (SSE events: session, delta, text, tool, image, done, error and the
  /api routes) is shared with docs/google_ai_studio_prompt.md - change both together.
- Everything is English: UI text, figure titles and labels, tool results, agent replies, code,
  comments and agent instructions (switched from Vietnamese on 2026-10-28). The skills keep a few
  Vietnamese phrasings as aliases only, so the agent still understands Vietnamese requests.
