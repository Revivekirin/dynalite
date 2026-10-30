"""Strict final-cohort audit and a concise, shareable report; CPU only."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from prepare_aloha import write


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1024*1024),b""):
            digest.update(chunk)
    return digest.hexdigest()


def values(row, k=5, seed=0):
    return np.asarray([c["steps"][k-1]["values"][seed] for c in row["candidates"]])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--output",type=Path,required=True)
    args=ap.parse_args()
    run=args.run.resolve();out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    repo=Path(__file__).resolve().parents[1]
    report=json.loads((run/"REPORT.json").read_text())
    contract=json.loads((run/"CONTRACT.json").read_text())
    source=json.loads((run/"SOURCE.json").read_text())
    complete=json.loads((run/"FULL_COMPLETE.json").read_text())
    assert complete["passed"] and report["complete"]
    for name,digest in source["source_sha256"].items():
        assert sha(repo/name)==digest,(name,"source changed since execution")
    assert sha(contract["assets"]["observation_bank"])==contract["assets"]["bank_sha256"]
    rows=[];raw_hashes={};worker_seconds=[]
    for part in range(4):
        folder=run/f"full_part{part}"
        exit_record=json.loads((folder/"EXIT.json").read_text())
        finished=json.loads((folder/"COMPLETE.json").read_text())
        cfg=json.loads((folder/"CONFIG.json").read_text())
        assert exit_record["passed"] and exit_record["returncode"]==0
        assert finished["rows"]==270 and exit_record["gpu"]==part
        cfg_sha=hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        assert finished["config_sha256"]==cfg_sha
        raw=folder/"trajectory.jsonl"
        rr=[json.loads(line) for line in raw.read_text().splitlines()]
        assert len(rr)==270 and all(r["index"]%4==part for r in rr)
        rows.extend(rr);raw_hashes[str(raw.relative_to(run))]=sha(raw)
        worker_seconds.append(exit_record["elapsed_s"])
    lookup={(r["index"],r["world_seed_offset"]):r for r in rows}
    assert len(lookup)==len(rows)==1080
    assert set(lookup)=={(i,o) for i in range(540) for o in [0,10000]}
    assert len({r["episode"] for r in rows})==180
    for r in rows:
        assert len(r["candidates"])==8
        for i,c in enumerate(r["candidates"]):
            assert c["candidate"]==i and c["action_seed"]==195+i
            assert c["world_seed"]==195+i+r["world_seed_offset"]
            assert [s["k"] for s in c["steps"]]==[1,2,3,4,5]
            assert np.allclose([s["sigma"] for s in c["steps"]], [80,42.29112243652344,20.972448348999023,9.618250846862793,4])
            for s in c["steps"]:
                assert len(s["values"])==len(s["value_s"])==2
                assert np.isfinite(s["values"]).all() and np.isfinite(s["value_s"]).all()
                assert all(0<=v<=1 for v in s["values"])
            assert c["steps"][-1]["image_rmse_vs_final"]==c["steps"][-1]["proprio_rmse_vs_final"]==0
        for k,replay in r["fixed_budget_replay"].items():
            assert r["index"]%13==0 and r["world_seed_offset"]==0
            assert replay["values"]==values(r,int(k)).tolist()
            assert replay["selected"]==int(values(r,int(k)).argmax()) and replay["e2e_s"]>0
    for i in range(540):
        a,b=lookup[i,0],lookup[i,10000]
        assert a["episode"]==b["episode"] and a["frame"]==b["frame"]
        assert [c["action_sha256"] for c in a["candidates"]]==[c["action_sha256"] for c in b["candidates"]]
    replay_rows=[r for r in rows if r["fixed_budget_replay"]]
    assert len(replay_rows)==42 and {r["index"] for r in replay_rows}==set(range(0,540,13))
    for k in range(1,6):
        measured=float(np.mean([values(r,k).argmax()==values(r).argmax() for r in rows]))
        assert measured==report["prefixes"][str(k)]["top1_agreement"]
    noise_agree=float(np.mean([values(r).argmax()==values(r,seed=1).argmax() for r in rows]))
    assert noise_agree==report["final_value_noise_top1_agreement"]
    by_task={}
    for task in sorted({r["task"] for r in rows}):
        rr=[r for r in rows if r["task"]==task]
        by_task[task]=dict(episodes=len({r["episode"] for r in rr}),rows=len(rr),
            prefix_agreement={str(k):float(np.mean([values(r,k).argmax()==values(r).argmax() for r in rr])) for k in [1,3,4]},
            value_noise_agreement=float(np.mean([values(r).argmax()==values(r,seed=1).argmax() for r in rr])))
    dev=[r for r in rows if r["split"]=="development"]
    ev=[r for r in rows if r["split"]=="evaluation"]
    assert not {r["episode"] for r in dev}&{r["episode"] for r in ev}
    majority=Counter(int(values(r).argmax()) for r in dev).most_common(1)[0][0]
    reductions={str(k):float(np.median([1-r["fixed_budget_replay"][str(k)]["e2e_s"]/r["fixed_budget_replay"]["5"]["e2e_s"] for r in replay_rows])) for k in [1,3]}
    summary=dict(audited=True,audit_time=time.time(),run=str(run),execution_commit=source["commit"],
        wall_minutes=complete["elapsed_s"]/60,worker_gpu_hours=sum(worker_seconds)/3600,
        rows=1080,observations=540,episodes=180,candidates=8,timing_observations=42,
        prefixes=report["prefixes"],latency=report["fixed_budget_latency"],paired_time_reduction=reductions,
        value_noise_top1_agreement=noise_agree,world_noise_top1_agreement=report["final_world_noise_top1_agreement"],
        swap_controls=report["swap_controls"],by_task=by_task,
        choice_counts={str(seed):dict(sorted(Counter(int(values(r,seed=seed).argmax()) for r in rows).items())) for seed in [0,1]},
        posthoc_development_majority_control=dict(candidate=majority,evaluation_agreement=float(np.mean([values(r).argmax()==majority for r in ev])),
            evaluation_rows=len(ev),scope="Post-hoc diagnostic only; predicts this model's reference selection, not task success."),
        raw_sha256=raw_hashes,report_sha256=sha(run/"REPORT.json"),source=source,limitations=report["limitations"])
    write(out/"summary.json",summary)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),layout="constrained")
    x=np.arange(1,6)
    for key,label,color in [("top1_agreement","Value noise A","#2166ac"),("alternate_value_seed_agreement","Value noise B","#d6604d")]:
        axes[0].plot(x,[100*report["prefixes"][str(k)][key] for k in x],"o-",label=label,color=color,lw=2)
    axes[0].set(xlabel="World-model denoiser calls",ylabel="Agreement with 5-call selection (%)",ylim=(0,105),xticks=x,title="Selection agreement")
    axes[0].legend(frameon=False,loc="lower right")
    axes[0].grid(axis="y",alpha=.2)
    budgets=[1,3,5]
    times=[report["fixed_budget_latency"][str(k)]["median_s"] for k in budgets]
    bars=axes[1].bar([str(k) for k in budgets],times,color=["#67a9cf","#a6bddb","#525252"],width=.6)
    axes[1].bar_label(bars,labels=[f"{v:.2f} s" for v in times],padding=4)
    axes[1].set(xlabel="World-model denoiser calls",ylabel="Measured serial planner time (s)",ylim=(0,8),title="Action generation + future + value")
    axes[1].grid(axis="y",alpha=.2)
    fig.suptitle("ALOHA: fixed-budget study | 540 observations, 8 candidates")
    fig.savefig(out/"budget_results.png",dpi=180)
    fig.savefig(out/"budget_results.svg")
    plt.close(fig)

    md=["# ALOHA 첫 실험 결과", "", "**판단: 계산 절감은 확인. 현재 단일 평가 설정에서 안정적인 행동 선택 보존은 미확인. 다음 우선순위는 평가기의 잡음 민감도 확인과 ensemble 기준선 복원.**", "",
        f"완료: 180 episodes · 관측 540개 · 후보 8개 · 관측/미래 잡음 조합 1,080개. GPU 4개, 약 {summary['wall_minutes']:.0f}분. 누락·중복·비정상 값 검사 통과.", "",
        "![고정 계산량 비교](budget_results.png)", "",
        "| 미래 예측 호출 수 | 선택 일치율 A | 선택 일치율 B | 전체 추론 중앙값 | 5회 대비 시간 감소 |", "| --- | ---: | ---: | ---: | ---: |"]
    for k in [1,2,3,4,5]:
        v=report["prefixes"][str(k)];lat=report["fixed_budget_latency"].get(str(k))
        duration=f"{lat['median_s']:.2f}초" if lat else "미측정"
        reduction=f"{100*reductions[str(k)]:.1f}%" if str(k) in reductions else "기준" if k==5 else "미측정"
        md.append(f"| {k} | {v['top1_agreement']:.1%} | {v['alternate_value_seed_agreement']:.1%} | {duration} | {reduction} |")
    md += ["", "A/B는 value 평가 잡음 seed 두 설정. 각 설정에서 5회 계산을 마친 선택과 비교. 5회 행의 100%는 자기 자신과 비교한 값이며 실제 성공률이 아님. 시간은 사전 지정한 관측 42개에서 후보 생성·미래 예측·value·선택을 포함해 같은 GPU로 직접 재실행한 값. 단일 value seed, 후보 8개를 직렬 평가한 구성.", "",
        "## 가장 중요한 발견", "",
        f"**행동 후보와 예측 미래를 그대로 두고 value 평가의 잡음 seed만 바꿔도 최종 선택 일치율 {noise_agree:.1%}.** 계산을 줄이는 영향과 평가기의 stochastic한 선택 변화를 분리해야 하는 상태. 이것은 동일 seed 반복의 재현 실패가 아니며, smoke의 동일 seed 반복은 정확히 일치.", "",
        f"미래 예측 잡음만 바꾼 최종 선택 일치율 {report['final_world_noise_top1_agreement']:.1%}. 미래 이미지 표현을 다른 후보의 것으로 교환하면 기존 선택 유지율 {report['swap_controls']['images']['top1_agreement']:.1%}. 미래 정보가 점수에 영향을 주지만, 이 교환 입력은 분포 밖일 수 있어 실제 행동 품질의 근거로 해석하지 않음.", "",
        "1회 예측은 약 18%의 시간 감소를 보이지만 선택 보존은 평가 seed에 따라 58.9–71.0%. 4회까지 계산해도 72.3–80.8%. 현재 결과로 ‘거의 같은 선택을 훨씬 빠르게’라는 주장에는 근거 부족. 기준 점수 손실이 작다는 사실만으로 실제 로봇 성능 저하가 작다고 해석하지 않음.", "",
        "## 연구 판단과 다음 실험", "",
        "프로젝트를 중단할 근거는 아직 없음. 다만 다음 단계는 adaptive 중단 규칙을 복잡하게 만드는 일보다 기준 평가의 안정성 확인.", "",
        "1. 작은 고정 관측 집합에서 후보별 value 잡음 수를 늘리고, 후보에 공통 잡음을 사용하는 통제와 후보/seed 배정 교환. 계산량별 일치율이 candidate seed 배정에 얼마나 의존하는지 확인.",
        "2. 공식 planning의 future/value ensemble과 집계 설정을 복원한 기준선 확인. 현재 실험은 single-future와 fixed-5-step value 두 진단 seed 사용이며 공식 ensemble 전체 재현은 아님.",
        "3. 안정적인 기준선이 확보되면 미래 예측 예산 비교 재실행. 선택 보존과 실제 시간 이득이 함께 남는 경우에 episode를 분리한 adaptive 규칙 검증 진행.", "",
        "공식 ensemble 구성은 [고정 revision의 ALOHA deploy.py](https://github.com/NVlabs/cosmos-policy/blob/18a2accadf4e7a3531e56754102af5a24d2316da/cosmos_policy/experiments/robot/aloha/deploy.py) 참고. 후속 GPU 실험은 이번 결과 정리 과정에서 실행하지 않음.", "",
        "## 지시별 결과", "", "| 지시 | Episodes | 1회 일치율 A | 3회 일치율 A | 4회 일치율 A | value 잡음 변경 시 일치율 |", "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for task,v in by_task.items():
        p=v["prefix_agreement"]
        md.append(f"| {task} | {v['episodes']} | {p['1']:.1%} | {p['3']:.1%} | {p['4']:.1%} | {v['value_noise_agreement']:.1%} |")
    md += ["", "## 해석 범위와 재현", "",
        "- 공개 데모는 checkpoint 학습에 사용된 자료. 180 episodes를 독립적인 미관측 환경으로 간주하지 않음.",
        "- 1,080개 조합은 540개 관측 × 미래 잡음 2개. 같은 episode의 관측·잡음을 독립 환경 표본으로 세지 않음.",
        "- 행동 선택 일치도는 실제 성공률이 아님. 실물 로봇·시뮬레이터 성공률 평가 및 adaptive 실행은 미수행.",
        "- 후보마다 서로 다른 seed가 고정 배정됨. 높은 동일-seed 일치율을 decision-quality 보존으로 곧바로 해석하지 않음.",
        f"- 사후 진단: 개발 episode에서 정한 최빈 후보 번호 {majority}만 항상 고르는 통제의 평가 episode 일치율 {summary['posthoc_development_majority_control']['evaluation_agreement']:.1%}. 모델의 선택을 예측하는 통제이며 실제 성공률 비교가 아님.",
        "- 원시 로그·실행 설정·완료 기록: `"+str(run)+"`.",
        "- 실행 코드 commit: `"+source["commit"]+"`. 원시 행과 원래 REPORT의 SHA256은 `summary.json`에 기록.",
        "- `REPORT.json`은 원래 자동 집계를 유지. 이 문서는 완료 후 추가 진단을 포함한 결과 정리."]
    (out/"README.md").write_text("\n".join(md)+"\n")
    print(json.dumps(dict(audited=True,rows=len(rows),episodes=180,wall_minutes=summary["wall_minutes"],output=str(out))))


if __name__=="__main__":
    main()
