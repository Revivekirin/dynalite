# DynaLite

**How much future prediction does a robot need to choose an action?**

DynaLite studies inference-time compute in video world models. Given a fixed set of candidate actions from [Cosmos Policy](https://arxiv.org/abs/2601.16163), we ask when its intermediate denoising estimates contain enough information to rank those actions. The goal is to reduce planning latency while preserving useful decisions. [Project proposal](report/proposal/proposal.pdf)

## Pilot results

**ALOHA · A shallower forecast with repeated value scoring improved selection stability.** We used one recorded observation from each of 38 episodes reserved from earlier selector studies, with eight shared candidate actions per observation. All three methods used 176 denoiser calls per decision. Candidate and future prediction seeds were fixed while value evaluation seeds varied.

| Method | Same action across two value seed schedules | Agreement with three full-budget winners |
| --- | ---: | ---: |
| Shallow futures, three value evaluations | 33/38 (86.8%) | 55.7% |
| Deeper futures, one value evaluation | 18/38 (47.4%) | 55.7% |
| Screen shallow, refine top four | 26/38 (68.4%) | 64.9% |

Repeated scoring improved reselection by **39.5 percentage points** over deeper prediction (paired 95% bootstrap CI **+18.4 to +57.9**). The three full-budget references agreed on the winner in 19 of 38 episodes. Reference agreement here measures consistency with the model's own scores. The recorded episodes have no execution outcomes for the alternate candidates.

**LIBERO-Plus · Both compute allocations picked the same lower-performing candidate.** We reused 168 simulator continuations from 12 starting states across four tasks in the Robot Initial States split. The seven candidates were the original 16-action chunk and six fixed offsets of ±0.5 in one normalized translation axis, clipped to the control range. Each candidate had two continuation outcomes. At 89 calls per decision, both compute allocations selected −Z at all 12 states with both scoring seeds. That candidate succeeded in **12/24** continuations, compared with **17/24** for the unchanged action chunk (paired difference **−20.8 points**, 95% CI **−37.5 to −4.2**). All tested chunks contained at least one action value outside the checkpoint's training normalization range. The comparison reuses outcomes from one intervention at the start of each episode.

## Reproduce the analysis

With Python 3.10 or newer:

```sh
python -m pip install -r requirements.txt
python analysis/reproduce.py
```

The script runs on CPU and prints JSON with the choice rates, paired contrasts, and 95% intervals. Resampling uses an episode or starting state as the unit and preserves the task strata. The [ALOHA scores](results/aloha.json) and [LIBERO-Plus scores and outcomes](results/liberoplus.json) include cohort identifiers and pinned checkpoint or data revisions. Reproduction starts from saved scores and rollout labels. Generating them from the model and simulator is a separate step.

For ALOHA, each candidate shares three future draws with full schedules of 1, 3, and 5 denoising steps. Shallow scoring reads the first clean estimate from each schedule. The screening method values all candidates once with shallow futures, then refines and scores the four highest-ranked candidates twice. The reported budgets include candidate generation and use denoiser calls as the unit.

## Roadmap

- [x] Measure selection stability under matched denoiser budgets.
- [x] Check the selected actions against paired simulator outcomes on a fixed cohort.
- [ ] Package the inference and simulator evaluation as portable commands with pinned inputs.
- [ ] Validate low-cost scoring against execution outcomes on independent tasks with distinct candidate success rates.
- [ ] Compare adaptive stopping with fixed budgets at matched task success. Include scoring and stopping overhead in end-to-end latency.

## References

- [Cosmos Policy](https://research.nvidia.com/labs/dir/cosmos-policy/)
- [ALOHA-Cosmos-Policy dataset](https://huggingface.co/datasets/nvidia/ALOHA-Cosmos-Policy)
- [LIBERO-Plus benchmark](https://github.com/sylvestf/LIBERO-plus)
