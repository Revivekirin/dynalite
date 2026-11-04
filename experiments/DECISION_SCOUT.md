# Decision-focused scout and full campaign

Use physical GPUs **0 and 1 only**, until the user changes that policy. Frozen previous experiments remain unchanged. The one-hour scout has a durable wall-clock deadline in `WINDOW.json`; the controller selects and launches one full study only after that deadline and successful actual-runtime preflight.

## Development and untouched evaluation

Reuse the 60 distinct episodes with saved fixed actions/futures from the value-seed study. Split by episode into calibration 10, exploratory selection 10 and full evaluation 40, with every instruction represented. Primary development blocks are 0/1; additional blocks 8–15 are stress repeats. Full uses new blocks 20–23, four per episode. Original blocks 2–7 provide an independent model-score consensus; this is not ground truth. No full episode contributes to method selection.

The scout captures complete native value paths, their prefixes and matched signed/IID alternatives:

- Baseline: original 15-value majority_mean, 42 actual value NFE per candidate.
- Candidate screening: get cheap values for all eight candidates, then compute full native values for only the best 2/4/6 candidates. Reuse only exactly completed predictions with matching candidate/future/schedule/seed.
- Noise coupling: independent candidate seeds versus common random numbers across candidates.
- Pairing: positive plus negative initial Gaussian noise, versus a positive plus independent-noise control with the same query budget.
- Prefix/direct policies: stop original value paths early and optionally fall back when the top-two gap is small. A partial path has no free continuation: if recomputed, its spent calls are charged.

Configured value steps 1/2/3/4/5 use 1/1/3/4/5 actual forwards. All inference calls and cache hits are accounted for. Each completed probe includes 774 planner forwards, original-output checks where prior references exist, and two exact initial-override/condition-frame controls. A separate CPU audit checks cache/recomputation accounting, the official majority threshold and tie semantics.

The internal `independent` label means the original candidate-offset seed convention. Adjacent native candidate seeds can overlap across different draws; it does not assert mutual independence of every candidate/draw. Independent reference blocks are disjoint seed blocks. `common` deliberately shares the same seed across candidates at a matching draw.

## Selection gate and full runtime

Each cheap query family selects a shortlist size or fallback threshold using calibration episodes. The exploratory validation set ranks the resulting candidates. Tier 1 requires >=95% matched-native choice, <=85% of native value calls, no more than five percentage points of loss against the independent model consensus and no more than 0.00005 extra mean model-score loss. Extra-seed stress agreement below 85% disqualifies a Tier 1 winner. If none qualifies, the controller explicitly labels the best affordable held-out run exploratory rather than declaring a validated accelerator.

Full runs the selected policy and native baseline from the actual inference path, twice per case, in alternating order on the same physical GPU. Templates and fixed futures are prepared before timing. Actual execution must match the development simulator's selected candidate and NFE accounting in a two-case preflight. Full then covers 40 held-out episodes x four new seeds, 160 cases. Repeated seeds are not independent episodes.

Timing is **value-stage only**, conditional on saved actions/futures. It is not complete planner E2E or robot success. Runtime reports keep matched-native choice, consensus agreement, model-score loss, actual NFE and paired latency separate. Concurrent engineering-smoke timings are discarded and never included in performance results.

The timed baseline calls the official `get_value_prediction` directly. Raw-value capture, duplicate aggregation and parity assertions run outside timing in preflight, so audit overhead is not attributed to the native baseline.

CPU-vs-GPU float32 score aggregation allows at most four ULP (and four float32 epsilons absolute), supported by an isolated same-input reduction audit. GPU native raw-value reproduction, repeated GPU outputs, selected candidate and actual NFE accounting remain exact checks. A preflight retry preserves the original selection time when its input hashes and selected plan are unchanged.

## Durable artifacts

Runtime root: `/home/hoon/vla/runs/vls_decision_scout_20261104`.

- `SCOUT_CONTRACT.json`, `INPUT_AUDIT.json`, `CPU_POLICY_AUDIT.json`: frozen scope and controls.
- `PROGRESS.json`, per-GPU state/heartbeat: current scout progress.
- `SCOUT_ANALYSIS.json`, `SELECTION.json`: development evidence and selected policy.
- `FULL_CONTRACT.json`, `PREFLIGHT_AUDIT.json`: full policy and actual-path validation.
- `full_gpu*/results.jsonl`, `FULL_REPORT.json`, `FULL_COMPLETE.json`: fsynced held-out evidence and final audit.

The two probe workers stop taking new jobs at the deadline. The controller waits for their current jobs to finish and releases their GPU models before the actual preflight/full. It filters free devices through `[0,1]` and respects foreign real jobs. Dummy GPU-number tmux sessions remain untouched. Disposable unselected probe payloads and successful logs are deleted after retaining selection summaries, hashes and the payloads needed by the chosen preflight. Failure logs remain available for inspection.

## Completed-result audit and figures

```bash
CUDA_VISIBLE_DEVICES='' /home/hoon/vla/vendor/cosmos-policy/.venv/bin/python \
  experiments/plot_decision_full.py \
  --root /home/hoon/vla/runs/vls_decision_scout_20261104 \
  --font /path/to/NotoSansKR-Regular.ttf
```

Checks frozen sources, raw hashes, complete held-out case accounting and exact agreement between refined scores and their native baseline scores. Recomputes latency and choices, locates pruned native winners, and validates the independent model-score reference. Outputs PNG/SVG latency and episode-by-seed selection figures plus `figures/FIGURE_DATA.json`. Bootstrap resamples the 40 episodes, conditional on the four fixed seed blocks; it does not treat 160 cases as independent episodes. Research conclusions remain in Notion.
