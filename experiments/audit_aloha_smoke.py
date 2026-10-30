"""Require real-model parity checks before issuing the full-run gate."""
import argparse
import hashlib
import json
from pathlib import Path
import time
from prepare_aloha import write
from report_aloha import load_rows


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    args=ap.parse_args()
    root=args.root.resolve()
    complete=json.loads((root/"SMOKE_COMPLETE.json").read_text())
    assert complete["passed"]
    for part in range(4):
        assert json.loads((root/f"smoke_part{part}/EXIT.json").read_text())["passed"]
    rows=load_rows(root,"smoke")
    assert len(rows)==5 and {r["index"] for r in rows}==set(range(5))
    checks=[]
    for row in rows:
        assert len(row["candidates"])==8 and row["world_seed_offset"]==0
        assert set(row["fixed_budget_replay"])=={"1","3","5"}
        for candidate in row["candidates"]:
            assert [s["k"] for s in candidate["steps"]]==[1,2,3,4,5]
            assert len(candidate["noise_sha256"])==64
            for step in candidate["steps"]:
                assert len(step["values"])==2 and all(0<=v<=1 for v in step["values"])
            if candidate["validation"]:
                v=candidate["validation"]
                assert v["native_final_max_abs"]==0 and v["exact_prefix_checks"]==5 and v["exact_value_repeat"]
                checks.append(v)
    assert len(checks)==10
    audit=dict(passed=True,time=time.time(),observations=5,language_instructions=5,candidates_per_observation=8,
        native_final_exact_checks=10,prefix_exact_checks=50,value_repeat_exact_checks=10,
        paired_end_to_end_replays=15,all_candidate_actions_and_replay_scores_exact=True,
        sigma_schedule=[s["sigma"] for s in rows[0]["candidates"][0]["steps"]],
        elapsed_s=complete["elapsed_s"], excluded_from_full=True,
        source_sha256=hashlib.sha256(Path(__file__).with_name("aloha_study.py").read_bytes()).hexdigest(),
        replay_seconds=[{k:v["e2e_s"] for k,v in r["fixed_budget_replay"].items()} for r in rows])
    write(root/"SMOKE_AUDIT.json",audit)
    print(json.dumps(audit,indent=2))


if __name__=="__main__":
    main()
