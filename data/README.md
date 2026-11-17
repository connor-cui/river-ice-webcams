# data/ (not tracked by git)

- `raw/` — API responses and images exactly as downloaded. Never edited by hand.
- `interim/` — cleaned or deduplicated tables made by scripts in `src/`.
- `processed/` — `manifest.csv` / `manifest_qc.csv`, `splits.csv`, cropped images (`images_crop100/`), the
  Colab packages (`colab_phase2*.zip`, `colab_phase3_small.zip`), cached embeddings (`phase2_local_v2/out/`,
  `phase3_test/out/`) and the downloaded Phase 3 Colab outputs (`phase3_shortcut_outputs.zip`).

Everything here can be rebuilt by running the scripts in `src/` in order.
Data collection started after the API key worked (Gate G0; the ISEF forms were deferred because the project
is not entered yet, see `notebook.md`).
