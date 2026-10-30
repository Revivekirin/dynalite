"""Audit a complete or in-progress ALOHA cohort; no robot-success claims."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
import numpy as np
from prepare_aloha import write


def load_rows(root, phase):
    rows = []
    for path in sorted(root.glob(f"{phase}_part*/trajectory.jsonl")):
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                # A worker may currently be appending its last line.
                break
    return rows


def rank(a):
    unique, inverse, counts = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(counts)-0.5*counts)[inverse]


def summarize(root, phase="full", final=False):
    rows = load_rows(root, phase)
    keys = [(r["index"], r["world_seed_offset"]) for r in rows]
    assert len(keys) == len(set(keys)), "Duplicate observation/noise rows"
    result = dict(updated=time.time(), phase=phase, complete=final, rows=len(rows),
                  observations=len({r["index"] for r in rows}), episodes=len({r["episode"] for r in rows}),
                  prefixes={}, fixed_budget_latency={}, limitations=[
        "Public successful training demonstrations, not unseen environments.",
        "Full-budget scores are model predictions, not task-success ground truth.",
        "Single future draw per seed and fixed five-step value evaluation; not the published 3-future/5-value ensemble.",
        "Candidate-swap controls can be off distribution.",
        "Fixed-budget replay is serial on one GPU, not the published multi-GPU serving setup.",
        "Adaptive stopping has not yet been deployed or benchmarked."])
    if not rows:
        write(root / "REPORT.json", result)
        return result
    def values(row, k, seed=0):
        v=np.asarray([c["steps"][k-1]["values"][seed] for c in row["candidates"]])
        assert np.isfinite(v).all()
        return v
    for k in range(1,6):
        agree, other, regret, correlation, ties, margins = [], [], [], [], [], []
        episodes = defaultdict(list)
        for r in rows:
            ref, cur = values(r,5), values(r,k)
            selected = int(cur.argmax())
            match = selected == int(ref.argmax())
            agree.append(match)
            other.append(values(r,k,1).argmax()==values(r,5,1).argmax())
            regret.append(float(ref.max()-ref[selected]))
            a,b=rank(ref),rank(cur)
            if a.std()>0 and b.std()>0:
                correlation.append(float(np.corrcoef(a,b)[0,1]))
            margins.append(float(np.sort(ref)[-1]-np.sort(ref)[-2]))
            ties.append(int(np.sum(cur==cur.max())))
            episodes[r["episode"]].append(match)
        means=np.array([np.mean(x) for x in episodes.values()])
        rng=np.random.default_rng(195)
        boot=np.mean(rng.choice(means,(1000,len(means))),axis=1)
        result["prefixes"][str(k)] = dict(top1_agreement=float(np.mean(agree)),
            alternate_value_seed_agreement=float(np.mean(other)), episode_cluster_ci95=np.quantile(boot,[.025,.975]).tolist(),
            mean_reference_score_loss=float(np.mean(regret)), mean_spearman=float(np.mean(correlation)) if correlation else None,
            mean_top_tie_count=float(np.mean(ties)), median_reference_margin=float(np.median(margins)))
    result["final_value_noise_top1_agreement"] = float(np.mean([values(r,5).argmax()==values(r,5,1).argmax() for r in rows]))
    lookup={(r["index"],r["world_seed_offset"]):r for r in rows}
    common=[i for i in {r["index"] for r in rows} if (i,0) in lookup and (i,10000) in lookup]
    result["final_world_noise_top1_agreement"] = float(np.mean([
        values(lookup[i,0],5).argmax()==values(lookup[i,10000],5).argmax() for i in common])) if common else None
    for k in [1,3,5]:
        prof=[r for r in rows if str(k) in r["fixed_budget_replay"]]
        if prof:
            times=[r["fixed_budget_replay"][str(k)]["e2e_s"] for r in prof]
            result["fixed_budget_latency"][str(k)] = dict(n=len(times), median_s=float(np.median(times)),
                p95_s=float(np.quantile(times,.95)), median_paired_speedup_vs5=float(np.median([
                    r["fixed_budget_replay"]["5"]["e2e_s"]/r["fixed_budget_replay"][str(k)]["e2e_s"] for r in prof])))
    result["swap_controls"]={}
    for mode in ["images","proprio","all_future"]:
        valid=[r for r in rows if mode in r["swap_future_controls"]]
        if valid:
            result["swap_controls"][mode] = dict(n=len(valid), top1_agreement=float(np.mean([
                np.argmax(r["swap_future_controls"][mode])==values(r,5).argmax() for r in valid])),
                mean_abs_score_change=float(np.mean([np.abs(np.array(r["swap_future_controls"][mode])-values(r,5)).mean() for r in valid])))
    if final:
        contract=json.loads((root/"CONTRACT.json").read_text())
        offsets=contract["world_seed_offsets"]
        assert set(keys)=={(i,off) for i in range(contract["observations"]) for off in offsets}
        assert all(len(r["candidates"])==contract["candidates"] for r in rows)
        assert all([s["k"] for s in c["steps"]]==[1,2,3,4,5] and all(len(s["values"])==2 for s in c["steps"])
                   for r in rows for c in r["candidates"])
        result["contract"] = contract
    write(root/"REPORT.json",result)
    md=["# ALOHA 미래 예측 계산량 실험", "", f"상태: {'완료' if final else '진행 중'} · 관측 {result['observations']}개 · episode {result['episodes']}개 · 관측/잡음 조합 {len(rows)}개", "",
        "전체 계산과 같은 행동을 고르는 정도의 비교. 실제 로봇 성공률 결과는 아님.", "",
        "| 미래 예측 호출 수 | 전체 계산과 Top-1 일치율 | 기준 점수 손실 | 순위 상관 |", "| --- | ---: | ---: | ---: |"]
    for k,v in result["prefixes"].items():
        md.append(f"| {k} | {v['top1_agreement']:.1%} | {v['mean_reference_score_loss']:.6f} | {v['mean_spearman'] if v['mean_spearman'] is not None else '해당 없음'} |")
    md += ["", "동일 GPU에서 후보 생성·미래 예측·점수 평가·선택을 포함해 직접 재실행한 시간. 단일 value seed 기준.", "",
           "| 호출 수 | 측정 관측 수 | 중앙값(초) | 5회 대비 paired 속도비 |", "| --- | ---: | ---: | ---: |"]
    for k,v in result["fixed_budget_latency"].items():
        md.append(f"| {k} | {v['n']} | {v['median_s']:.3f} | {v['median_paired_speedup_vs5']:.2f}× |")
    md += ["", f"최종 선택의 value 잡음 seed 간 일치율: {result['final_value_noise_top1_agreement']:.1%}", "",
           "이 수치가 낮으면 prefix 자체의 영향과 평가기의 불안정성을 함께 고려해야 함.", "", "해석 범위:"]
    md += ["- "+x for x in result["limitations"]]
    (root/"REPORT.md").write_text("\n".join(md)+"\n")
    return result


if __name__ == "__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--phase",default="full")
    ap.add_argument("--final",action="store_true")
    args=ap.parse_args()
    report=summarize(args.root,args.phase,args.final)
    print(json.dumps({k:report[k] for k in ["complete","rows","observations","episodes"]}))
