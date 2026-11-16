# data/ (not tracked by git)

- `raw/` — API responses and images exactly as downloaded. Never edited by hand.
- `interim/` — cleaned or deduplicated tables made by scripts in `src/`.
- `processed/` — final `manifest.csv`, image crops and the Colab zip.

Everything here can be rebuilt by running the scripts in `src/` in order.
No data is collected until Gate G0 passes (see `notebook.md`).
