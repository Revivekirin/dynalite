# Report figures

From `report/final/figure`, run `uv run --frozen python plot_figures.py`. For one plot, run `uv run --frozen python plot_figures.py --only robocasa`. Other keys are `method`, `cost`, `ranks`, `aloha`, `budget`, and `disagreement`. Then run `../build.sh` to rebuild the paper.

Each plot has a named drawing function. Style settings are in `configure()`. The script uses Times New Roman if available and Matplotlib’s bundled STIXGeneral on headless Linux. The PDF used by LaTeX and a 350-dpi PNG are written together in `plots/`. Captions live in the corresponding section files.

Figures 1, 2, 4, 5 and 6 export one file per panel. The introduction and results sections assemble the panels with LaTeX `subfigure` environments and supply their letters and captions. Figure 6 also exports a separate legend above the two panels.

## Main method figure
Run `uv run --frozen python method_figure.py` to rebuild Fig. 3. The record, replay and selection functions draw the captured scene, the three-future evaluator and the gripper-path calibration example. The script exports `plots/fig03-replay-schedule-search.{svg,pdf,png}`. The SVG embeds the camera image and retains editable text and vector marks. LaTeX includes the PDF in `sections/approach.tex`. After editing the SVG in a vector editor, export it to the same PDF filename and run `../build.sh`. Rerunning the Python script replaces manual edits to those exports.

The RoboCasa example is `calibration/TurnOnMicrowave-00/chunk-04` from `robocasa-joint-search-20261210/output` on UAI. The cropped image comes from the recorded secondary camera. `data/method-robocasa.json` stores the finalist IDs, both winners, their first 16 gripper positions in millimeters, the scene tolerance, and the calibration frontier. We restored the recorded simulator state and checked the reconstructed 3D gap against the archived replay. The drawing shows the y–z projection at equal scale in both axes. A1–A8 are the one-based archive IDs. The two success rates come from the matched Naive and selected joint entries in `data/robocasa_paper_data.json`, on separate closed-loop starts.

## Data provenance

- `data/intro_data.json` contains the paired 165-scene ALOHA scoring draws and timings from the four-GPU introductory comparison.
- `data/aloha_paper_data.json` contains ALOHA schedule selection, evaluation, timing and stage profiles, plus the 15 RoboCasa first-disagreement records. Sources on juyu are the completed runs `aloha-joint-search-20261210`, `aloha-followup-20261210`, and `robocasa-disagreement-20261210` under `~/dynalite/runs/`.
- `data/robocasa_paper_data.json` summarizes 500 fingerprint-matched starts across ten tasks for Naive, immediate selection, and the three selected schedules. Counts use one terminal outcome per start. Latency percentiles pool individual planning decisions within a schedule. UAI sources are `robocasa-joint-search-20261210/output` and `robocasa-extension-priority-20261210/main`; immediate selection comes from `robocasa-immediate-20261211/output` on juyu. The separate 142-decision replay evaluation and the original five-task controls (`ablation_original`, including `robocasa-followup-20261210`) retain their own denominators.
