"""Small discovery panel for the decision of Cosmos Policy's ALOHA planner.

Each candidate is run separately. Joint seed blocks use the same random
numbers for all eight candidates. The factorial changes their coupling within
each stage. Every comparison of full and short schedules is noise-paired.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from cliffstop_replay import explicit_future
from future_slots import DATA_REV, SCHEDULES, asset_manifest, clean_paths, episode_panel, read_observation


def seed(case, stage, draw, candidate=-1):
    # Separate per-case, stage, draw and coupling blocks, leaving room for
    # the vendor's within-ensemble offsets. Index -1 denotes common noise.
    assert 0 <= case < 20 and stage in (0, 1) and 0 <= draw < 32 and -1 <= candidate < 8
    return 1000000 + 100000 * case + 40000 * stage + 1000 * draw + 50 * (candidate + 1)


def measure(study, item, case, candidate):
    action = study.action(item, 195 + candidate)
    result = {"actions": np.asarray(action["actions"], dtype=float)}
    def put(key, raw):
        assert len(raw) == 15
        result[key] = np.array([float(v.item()) for v in raw], dtype=np.float32).reshape(3, 5)
        result[key + "_score"] = np.float32(study.aggregate(raw))
    def score_pair(key, early, late, value):
        raw = study.score(action, late, value)
        put(key + "_full", raw)
        put(key + "_short", raw[:5] + study.score(action, early[1:], value))
    v0 = seed(case, 1, 0)
    for f in (0, 1):
        fs = seed(case, 0, 0, candidate if f else -1)
        early, _, late, hashes = clean_paths(study, action, fs)
        result[f"f{f}_hashes"] = np.array(hashes)
        for v in (0, 1):
            vs = seed(case, 1, 0, candidate if v else -1)
            score_pair(f"f{f}v{v}", early, late, vs)
        if f == 0:
            if candidate == 0:
                orig = study.official_futures(action, fs)
                assert all(study.torch.equal(u, w) for u, w in zip(orig, late))
                capped, _, _, _ = clean_paths(study, action, fs, full=False)
                assert all(study.torch.equal(u, w) for u, w in zip(capped, early))
                assert np.array_equal(result['f0v0_short'].ravel(),
                                      [v.item() for v in study.score(action, capped, v0)])
            fine = [late[0]]
            for j in (1, 2):
                sample, trace = explicit_future(study, action, fs+j, np.linspace(0,1,50))
                assert trace["calls"] == 50 and trace["initial_noise_sha256"] == hashes[j]
                fine.append(sample)
            put("fine", study.score(action, fine, v0))
            # A sham ranking with an identical candidate-0 future: the only
            # change between scores is which candidate's value seed is used.
            if candidate == 0:
                result["sham"] = np.array([study.aggregate(study.score(action, late, seed(case,1,0,i)))
                                           for i in range(8)])
    for k in range(1, 9):
        early, _, late, hashes = clean_paths(study, action, seed(case, 0, k))
        result[f"r{k}_hashes"] = np.array(hashes)
        put(f"future{k}", study.score(action, late, v0))
        score_pair(f"joint{k}", early, late, seed(case, 1, k))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ("vendor", "historical", "out"):
        p.add_argument("--" + flag, type=Path, required=True)
    p.add_argument("--candidates", type=int, choices=range(8), nargs="+", required=True)
    args = p.parse_args()
    cache = Path.home()/".cache/huggingface/hub"
    data = cache/"datasets--nvidia--ALOHA-Cosmos-Policy"/"snapshots"/DATA_REV
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    assets = asset_manifest(args.vendor.resolve(), cache)
    panel = episode_panel(data, "pilot")
    code = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sys.path.insert(0,str(args.historical.resolve()))
    from ensemble_aloha import EnsembleStudy
    import cv2
    cv2.setNumThreads(1)
    study = EnsembleStudy(assets)
    for case in [4*t + n for n in (0,1) for t in range(5)]:
        item = read_observation(panel[case],data)
        for i in args.candidates:
            meta = {k:item[k] for k in ('episode','position','frame','task')}
            meta.update(case=case, candidate=i, code=code, vendor=assets['vendor_commit'], data=DATA_REV)
            path = out/f'case{case:02}_candidate{i}.npz'
            if path.exists():
                with np.load(path) as prev:
                    assert meta == json.loads(str(prev['meta']))
                continue
            results, elapsed = study.timed(lambda:measure(study,item,case,i))
            partial = path.with_suffix('.part.npz')
            np.savez_compressed(partial, meta=json.dumps(meta), elapsed_s=elapsed, **results)
            partial.replace(path)
            print("SAVED",case,i,round(elapsed,1),flush=True)

if __name__ == "__main__":
    main()
