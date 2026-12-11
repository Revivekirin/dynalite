# Which future latents change Cosmos Policy's action ranking?

DynaLite's proposal asks how much future denoising is needed to choose an action. This study fixes the Cosmos Policy ALOHA action set and value ensemble. All interventions act on the future latents that the value stage actually sees. The demonstration cache supplies observations for five tasks. The alternate generated actions have no execution labels.

## Cross-candidate residual transfer

Within an observation, start the eight future branches from the same noise at each of the native future schedules (1, 3, 5). Write Sᵢ for the first clean estimate of branch i and Dᵢ for its final estimate. Run the full schedules on a preassigned anchor a. Approximate the other candidates with Sᵢ + (Dₐ − Sₐ) in the future slots. Compare all-slot transfer and visual-only transfer. An additive residual leaves differences between non-anchor early latents unchanged apart from rounding. Improvement therefore requires the shared residual to make these early differences more useful to the nonlinear value model.

| Policy | Future denoiser calls | Action + future + value calls |
|---|---:|---:|
| First clean estimate per schedule | 24 | 440 |
| Full anchor only | 30 | 446 |
| Spread six extra calls over six candidates | 30 | 446 |
| Shared anchor residual | 30 | 446 |
| Full schedules per candidate | 72 | 488 |

The budget includes 80 action calls and 336 value calls. These figures count sequential calls, and the largest possible call reduction for this transfer setup is 42/488. Benchmark latency separately on the paths that execute those budgets. The misaligned-noise diagnostic applies an anchor residual estimated from an offset noise seed to each non-anchor branch. The anchor itself keeps its original full result.

## Modality interventions

Within a candidate and noise path, value all four depth combinations of the future camera group and future proprioception. One combination uses deep camera latents and shallow proprioception. The other uses shallow cameras and deep proprioception. Both are diagnostic interventions from a fully computed trace.

A second diagnostic replaces future slots across two action candidates. Use the same observation, initial future noise, value noise, and depth in both arms. Choose the nearest and farthest action by RMS trajectory distance to the preassigned anchor, normalized by dataset action ranges. In each pair, enumerate all eight assignments of three groups to the anchor or alternative action. The groups are both wrist cameras, external camera, and proprioception. Compare preference transfer when switching each group, averaging over the four assignments to the other two groups. Measure this at the first and last clean estimates. Run the same factorial with a fixed action and a different future-noise draw to measure sensitivity to noise alone. Hybrid futures can be out of distribution, so these are statements about the model's response to interventions.

## Pilot and decision

- Freeze one smoke and four pilot episodes per task using a hashed order. Reserve the other episodes for evaluation and run three time points per episode.
- Check exact native final outputs, exact first-estimate replay, matching noise across branches, and the value mask before interpreting the pilot.
- Use independently seeded full value evaluations as reference. Report the raw full-versus-full agreement, the mean reference score lost by choosing each contender, and pairwise rank accuracy on unequal reference pairs. Report top-1 agreement where the reference has a unique winner, alongside the tie count. Bootstrap episodes within task, including all their rows and seeds.
- Residual transfer advances only if its aligned corrections reduce future latent error versus both shallow and misaligned controls, and its reference score loss beats both equal-budget controls on the pilot. A gain in reconstruction alone does not justify a planner claim.
- The modality diagnostic advances if a held-out test can adjudicate a reproducible group or depth effect. Compare early and late on the same pairs. Keep model rank, simulated execution, and real execution claims distinct.
- Keep the final cohort closed while choosing the condition from the pilot. All observations are drawn from recorded demonstrations associated with the checkpoint. Episode partitioning is extra separation for this study.

## Position-command baseline for future arm joints

ALOHA action chunks contain absolute joint commands. At the 50-step horizon, first check on recorded actions how close the last command is to the measured next state. Treat the twelve actuated arm-joint coordinates separately from the two gripper coordinates. Recover the 14-vector in the predicted future slot by averaging the exact repeated coordinates of the training representation. Retain or remove the residual from this projection in separate arms of the comparison.

Apply the last command as a proxy for twelve future arm coordinates, normalized with the checkpoint's proprioception statistics. Keep the predicted grippers and all predicted cameras. Compare unmodified early denoising, projection alone, current arm position, all fourteen commands, and the original full scorer. Use the same scoring seeds and future draws. All early variants have 440 denoiser calls, before counting arithmetic overhead. With a recorded action inserted into the future model's action slot, evaluate normalized arm and gripper error against the real recorded next state. That check establishes forecast error only for executed demonstration chunks.

The position proxy advances as a planner method only if it improves the recorded arm-state error and improves ranking against unmodified early denoising and projection alone in paired model-reference comparisons. A physical error reduction paired with flat or worse ranking is a distinct result about the value readout.

The native eight candidates can be extremely close. Record their trajectory spread, the reference score range, and the size of the value seed variation. For a separate stress test, use one frozen action chunk and a fixed factorial over left and right arm playback speeds (1.0 or 0.75) and gripper delay (0 or 8 steps). Use piecewise linear interpolation so the candidate commands stay within the corresponding original command range. These edits test sensitivity to plausible changes in action trajectories. They have no alternate-task execution labels.

## Separate physical coordinates from variation within their copies

The kinematic panel compares whole states. A complementary diagnosis uses the exact proprioception layout. Let R tile the 14-vector into the future latent frame and D = (RᵀR)⁻¹Rᵀ average its copies. Then P = RD is an orthogonal projection, D(Pz) = Dz, and r = z − Pz averages to zero for every joint. Keep the three shallow camera latents fixed. Exchange the mean and residual between early and late estimates of the same action and schedule, and include two early controls that zero or reverse the residual. Compare with the raw shallow and full runs. If the residual changes value while the decoded joint vector stays fixed, the change is an effect of the latent representation on the value head. It leaves the measured joint estimate unchanged. Only projection, sign reversal, and raw shallow have the true shallow compute budget. The late-component arms read a full trace for diagnosis.

Before opening the evaluation results, the primary correction is the mean-preserving projection of the first clean estimate. Compare it with unmodified shallow and full-budget scoring. Report independent-value and independent-future reference regret and pairwise ranking separately. Use the factorial arms to measure score sensitivity at fixed decoded joints. Compare projected shallow with full at a two-percentage-point pairwise-ranking tolerance on the independent-future reference. Claim ranking non-inferiority only if the lower confidence bound clears that tolerance. Any matched-noise gain remains conditional on the shared noise unless the independent-future result supports it. Evaluate the native candidate set at three points per episode. For the pace test, use the middle observation from every evaluation episode. It has a native comparison at the same observation and preserves the number of independent episodes.

## Related work

[Cosmos Policy](https://arxiv.org/abs/2601.16163) supplies the shared latent layout and separate future/value passes. [ReActWAM](https://arxiv.org/abs/2611.27372) adapts cached predictions across replanning cycles using first-step differences. [Cache or Denoise Less?](https://arxiv.org/abs/2611.19709) compares cross-cycle reuse with shorter denoising. Here the comparison is among different action branches within one observation, with the future-slot exchanges measuring what the frozen downstream value head uses. [How Much Can Best-of-N Help a World Action Model?](https://arxiv.org/abs/2610.37196) estimates selectable headroom with simulator continuations. The ALOHA panel here can test model-score fidelity.

[RoFacto](https://arxiv.org/abs/2607.22535) separates nominal robot motion from scene response when learning a visual world model. The intervention here uses recorded ALOHA setpoints to edit the tiled future-proprioception input to an existing value head at inference time.

Range/null-space decomposition is a standard tool in diffusion restoration. The projection here is defined by the Cosmos Policy proprioception encoder and is applied between the frozen future and value stages. The counterfactuals measure the effect of the residual on the planner's action ordering. [Denoising Diffusion Null-Space Model](https://arxiv.org/abs/2212.00490)

## Reproduction

Use Cosmos Policy revision `18a2accadf4e7a3531e56754102af5a24d2316da` with its CUDA 12.8 and Python 3.10 environment. The evaluator expects the four pinned Hugging Face snapshots in the local cache, including the tokenizer checkpoint required by the vendor. Extract the unmodified historical helper with `git archive a897b04 experiments/ensemble_aloha.py experiments/prepare_aloha.py` into a separate directory. Pass its `experiments/` directory as `--historical`. On a headless host, use opencv-python-headless 4.12.0.88 in place of the GUI OpenCV wheel.

`future_slots.py --job-list` checks deterministic shard sizes without loading the models. `campaign.py launch` snapshots the local scripts, writes the cohort and checkpoint manifest, and launches one tmux worker per GPU. Each worker appends and syncs one complete observation at a time. `summarize_slots.py` computes paired metrics and episode-clustered intervals from the JSONL shards.

The budget tables use the native candidate set. The pace stress test generates a single action chunk before constructing its eight variants, which removes 70 action calls equally from its arms. Its comparisons hold the candidate set fixed.

### CliffStop future-schedule replay

`cliffstop_replay.py replay` keeps the action candidates, value seeds, and official value ensemble fixed. It enumerates all supported placements on a ten-point grid over the checkpoint's native EDM sigma range, with each branch starting at the highest noise level and staying within its native call cap. At four calls this yields nine placements each in branches two and three, plus two native-prefix controls. Explicit schedules use the vendor's 2ab solver. The public sampler's two-step request reaches its one-call special case, so explicit two-call replay performs a solver update followed by the second clean prediction.

Distances are mean tool-center displacement across corresponding timesteps and arms in mm. The tolerance is the greater of the mean displacement over eight future-seed redraws and the displacement under the fine grid. The first native branch predicts the clean sample directly, so the fine reference uses 50 grid points for each of the two branches that integrate a trajectory. All comparisons hold the action candidates and value seeds fixed. Replay checks exact native future latents and all 15 value predictions against the official path.

Use `--phase smoke --case 0 --budget 3 4` for a single probe. Pass `--vendor`, `--historical`, `--robot-xml` and `--output` alongside `--suite aloha`. Fetch the [Menagerie ALOHA XML at 526cc49](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/aloha/aloha.xml). Run `summarize` on the replay JSONL shards. For held-out evaluation, lock the placement selected on calibration episodes with `--phase evaluation --placement NAME` and a different `--seed-block`.

`cliffstop_fastwam.py` checks the Figure 5 offline exceedance calculation using the [released Fast-WAM RoboTwin checkpoint](https://huggingface.co/yuanty/fastwam), the [official policy runtime at 7faa711](https://github.com/yuantianyuan01/FastWAM/tree/7faa71108368fbb3b6885649f112af607427a2d4), and [RoboTwin recordings and robot geometry](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0). All call budgets include the fixed video pass. The explicit full grid must reproduce the native actions exactly. The 2/3/4-call search covers every action placement on the paper's ten-level grid and reports the published 3-call placement separately. Closed-loop success requires the simulator.
