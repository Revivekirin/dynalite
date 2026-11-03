# VLS Gate 1: expanded summaries

Frozen follow-up to `VLS_GATE1.md`. No model training or new model/data download. This is a sufficiency falsification test, not a fitted surrogate or accelerated planner. Results and plain-language interpretation live in the separate VLS Notion page.

## Preregistered inputs and interventions

Reuse the same 60 observations (12 distinct episodes for each of five instructions), candidate IDs 0/4 and three saved futures: 360 contexts. Reproduce native seed blocks 0/1 and compare **all five noisy states and clean Value frames bit-for-bit** to the completed first Gate 1. Six residual permutations per block; same original five-step sampler and sigma schedule.

Group noisy coordinates by frame, latent channel, and a fixed spatial grid. Record each group's mean. Permute only inside those groups at initial sigma=80, leaving conditioning and future unchanged. This preserves not only the proposed means, but each group's whole multiset, variance and norm. These fixed coordinate permutations preserve the initial IID Gaussian distribution. No intermediate-state intervention or adaptive feature choice.

| Mode | Permuted frames | Grid per channel | Other noisy frames |
| --- | --- | --- | --- |
| value_channel | Value (10) | 1x1, 784 coordinates/group | held exactly fixed |
| value_grid2 | Value (10) | 2x2, 196/group | held exactly fixed |
| value_grid4 | Value (10) | 4x4, 49/group | held exactly fixed |
| aux_grid2 | Auxiliary (1-5) | 2x2, 196/group | Value held exactly fixed |
| aux_grid4 | Auxiliary (1-5) | 4x4, 49/group | Value held exactly fixed |
| joint_grid2 | Auxiliary + Value | 2x2, 196/group | conditioned frames fixed |
| joint_grid4 | Auxiliary + Value | 4x4, 49/group | conditioned frames fixed |

The joint summaries contain 384 (2x2) or 1,536 (4x4) means versus 75,264 noisy coordinates. Single-component tests intentionally hold the other component in full; only the joint modes test the complete proposed compressed input. These are latent positions/channels, not directly interpretable image regions or semantic channels. Different finite permutations across modes do not guarantee monotonic measured error ranges.

## Controls and decision

Same-input repeat, conditioned-frame-only zeroing, native initial-noise override and terminal conditioned-frame control must all be bit-exact. Positive mean shift is recorded. All permutations must preserve group means to <1e-10, preserve sorted group values exactly, and change >80% of affected coordinates. CPU preflight independently checks spatial means using average pooling, including deliberately incorrect cross-group changes.

Native capture: 10 NFE/context. Per block: 4 instantaneous control calls, two 5-step controls and 42 five-step interventions. Total 458 NFE/context; full study 164,880 NFE, excluding base-policy template generation. This is not accelerator latency evidence.

Retain epsilon=0.0001 and sweeps 0.0005/0.001. For a fixed full summary, the observed endpoint range R implies at least R/2 worst error for a deterministic function on tested inputs. Aggregate maxima within each observation over candidates/futures/anchors, and separately report context/anchor-group counts. The joint 4x4 summary is primary; other modes diagnose missing information and resolution. Execution success does not imply hypothesis success. No automatic Gate 2 launch; no-counterexample results do not establish general sufficiency, few-query identification or speedup.

## Run and durable evidence

```bash
PYTHON=/home/hoon/vla/vendor/cosmos-policy/.venv/bin/python
RUN=/home/hoon/vla/runs/vls_gate1_summary_20261103
$PYTHON experiments/campaign_vls_gate1_summary.py --root "$RUN" --configs configs/vls_gate1_summary --python "$PYTHON" --phase smoke
$PYTHON experiments/campaign_vls_gate1_summary.py --root "$RUN" --configs configs/vls_gate1_summary --python "$PYTHON" --phase full
```

Full requires passing CPU preflight and five-task smoke under identical frozen source hashes. Dummy GPU-number processes are reclaimable; dummy tmux sessions remain untouched. Failed workers are recorded and require inspection before explicit resume. Outputs use fsynced JSONL, feature tensors, progress/heartbeat/ETA, source/parent/raw hashes and final completion audit. Preserve the previous Gate 1 evidence. Delete disposable smoke payloads after retaining smoke audit/report, and delete finished full logs after the final audit succeeds.

## CPU result figures

```bash
CUDA_VISIBLE_DEVICES='' "$PYTHON" experiments/plot_vls_gate1_summary.py \
  --run "$RUN" --font /path/to/NotoSansKR-Regular.ttf
```

Verifies completed reports and raw hashes, matches all 360 contexts and native baseline values against the first Gate 1, and independently recomputes observation-level bounds. Outputs comparison/tolerance PNG and SVG plots plus `figures/FIGURE_DATA.json` with bounds for every expanded-summary mode. Different summary-preserving interventions are descriptive comparisons on the same cohort, not causal accuracy gains; no fitted accelerator, action error or robot success is measured. Final research conclusions are maintained in Notion.
