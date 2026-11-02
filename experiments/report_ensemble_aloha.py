"""Progress/final audit for the native-ensemble ALOHA campaign."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from prepare_aloha import write


def read_rows(root,phase):
    rows=[]
    for path in sorted(root.glob(f'{phase}_part*/ensemble.jsonl')):
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):raw=raw[:raw.rfind(b'\n')+1]
        rows.extend(json.loads(line) for line in raw.splitlines())
    assert len(rows)==len({r['index'] for r in rows})
    return rows


def scores(row,mode):
    return np.array([c['conditions'][mode]['score'] for c in row['candidates']])


def episode_interval(rows,values):
    """Resample whole episodes; the three frames are correlated observations."""
    episodes=sorted({r['episode'] for r in rows})
    totals=np.array([[sum(v for r,v in zip(rows,values) if r['episode']==ep),
                      sum(r['episode']==ep for r in rows)] for ep in episodes])
    draws=np.random.default_rng(20261103).integers(0,len(episodes),size=(2000,len(episodes)))
    sampled=totals[draws].sum(axis=1)
    return np.quantile(sampled[:,0]/sampled[:,1],[0.025,0.975]).tolist()


def summarize(root,phase='full',final=False):
    rows=read_rows(root,phase)
    contract=json.loads((root/'CONTRACT.json').read_text())
    out=dict(updated=time.time(),complete=final,phase=phase,observations=len(rows),
             episodes=len({r['episode'] for r in rows}),comparisons={},timings={},ties={})
    if final:
        expected=set(range(5 if phase=='smoke' else contract['observations']))
        assert {r['index'] for r in rows}==expected
        for part in range(4):
            folder=root/f'{phase}_part{part}'
            assert json.loads((folder/'EXIT.json').read_text())['passed']
            cfg=json.loads((folder/'CONFIG.json').read_text())
            finished=json.loads((folder/'COMPLETE.json').read_text())
            assert finished['config_sha256']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        for r in rows:
            assert len(r['candidates'])==8
            for i,c in enumerate(r['candidates']):
                assert c['candidate']==i and c['action_seed']==195+i
                assert [f['steps'] for f in c['futures']]==[1,3,5]
                assert [f['seed'] for f in c['futures']]==[195+i+j for j in range(3)]
                panel=phase=='smoke' or r['index'] in contract['control_indices']
                modes={'full','value_shift','cap1','cap3'}|({'common_value_seed','rotated_value_seed','future_shift'} if panel else set())
                assert set(c['conditions'])==modes
                for v in c['conditions'].values():
                    assert len(v['raw_values'])==15 and np.isfinite(v['raw_values']).all()
                    assert all(0<=x<=1 for x in v['raw_values']) and np.isfinite(v['score']) and 0<=v['score']<=1
                    assert v['success_votes']==sum(x>0.05 for x in v['raw_values'])
            if r['replay']:
                assert set(r['replay'])=={'official','full','cap1','cap3'}
                for mode,replay in r['replay'].items():
                    ref='full' if mode=='official' else mode
                    assert replay['scores']==scores(r,ref).tolist()
                    assert replay['selected']==int(scores(r,ref).argmax()) and replay['e2e_s']>0
                    assert replay['action_sha256']==[c['action_sha256'] for c in r['candidates']]
        if phase=='full':
            assert {r['index'] for r in rows if r['replay']}==set(contract['profile_indices'])
            out['raw_sha256']={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('full_part*/ensemble.jsonl')}
            out['contract']=contract
    if rows:
        for mode in ['value_shift','cap1','cap3','common_value_seed','rotated_value_seed','future_shift']:
            rr=[r for r in rows if mode in r['candidates'][0]['conditions']]
            if not rr:continue
            agreement=[];tie_agreement=[];loss=[]
            for r in rr:
                ref,cur=scores(r,'full'),scores(r,mode)
                agreement.append(int(ref.argmax())==int(cur.argmax()))
                tie_agreement.append(bool(set(np.flatnonzero(ref==ref.max()))&set(np.flatnonzero(cur==cur.max()))))
                loss.append(float(ref.max()-ref[int(cur.argmax())]))
            out['comparisons'][mode]=dict(n=len(rr),top1_agreement=float(np.mean(agreement)),
                top1_episode_bootstrap_95ci=episode_interval(rr,agreement),
                top_set_overlap=float(np.mean(tie_agreement)),mean_reference_score_loss=float(np.mean(loss)))
        for mode in ['full','value_shift','cap1','cap3']:
            vv=[scores(r,mode) for r in rows]
            out['ties'][mode]=dict(all_zero_fraction=float(np.mean([np.all(x==0) for x in vv])),
                tied_top_fraction=float(np.mean([np.sum(x==x.max())>1 for x in vv])),
                median_top2_margin=float(np.median([np.sort(x)[-1]-np.sort(x)[-2] for x in vv])),
                selection_counts=dict(sorted(Counter(int(x.argmax()) for x in vv).items())))
        prof=[r for r in rows if r['replay']]
        for mode in ['official','full','cap1','cap3']:
            if prof:
                out['timings'][mode]=dict(n=len(prof),median_s=float(np.median([r['replay'][mode]['e2e_s'] for r in prof])),
                    median_paired_speedup_vs_latent_full=float(np.median([r['replay']['full']['e2e_s']/r['replay'][mode]['e2e_s'] for r in prof])))
        out['by_task']={}
        for task in sorted({r['task'] for r in rows}):
            rr=[r for r in rows if r['task']==task]
            out['by_task'][task]=dict(observations=len(rr),episodes=len({r['episode'] for r in rr}),
                value_seed_agreement=float(np.mean([scores(r,'full').argmax()==scores(r,'value_shift').argmax() for r in rr])),
                cap1_agreement=float(np.mean([scores(r,'full').argmax()==scores(r,'cap1').argmax() for r in rr])))
    write(root/('REPORT.json' if phase=='full' else 'SMOKE_REPORT.json'),out)
    if phase=='full':
        labels=dict(value_shift='같은 미래·value seed 변경',cap1='미래 계산 cap 1',cap3='미래 계산 cap 3',
                    common_value_seed='후보 간 공통 value seed',rotated_value_seed='후보 간 value seed 교환',future_shift='future seed 변경')
        md=['# ALOHA 공식 ensemble 기준선', '',f"상태: {'완료·전체 검증 통과' if final else '진행 중'} · 관측 {len(rows)}/{contract['observations']}개 · episodes {out['episodes']}개",'',
            '공식 best-of-8 구성: action 10회, 미래 3개(1·3·5회), 미래당 value 5개(1–5회), 후보당 15개 value의 majority_mean. 실패 다수면 0 반환(임계값 0.05).', '',
            '| 비교 | 관측 수 | 전체 ensemble과 선택 일치율 (95% CI) | 최상위 집합 겹침 | 기준 점수 손실 |','| --- | ---: | ---: | ---: | ---: |']
        for mode,v in out['comparisons'].items():
            lo,hi=v['top1_episode_bootstrap_95ci']
            md.append(f"| {labels[mode]} | {v['n']} | {v['top1_agreement']:.1%} ({lo:.1%}–{hi:.1%}) | {v['top_set_overlap']:.1%} | {v['mean_reference_score_loss']:.6f} |")
        md+=['','cap은 각 공식 미래 sampler 경로를 유지한 채 min(cap, 원래 호출 수)에서 종료하는 설정. 재설정한 1-step/3-step sampler와 구분.','',
             '| 실행 경로 | 관측 수 | 전체 추론 중앙값 | latent full 대비 속도비 |','| --- | ---: | ---: | ---: |']
        for mode,v in out['timings'].items():
            md.append(f"| {mode} | {v['n']} | {v['median_s']:.3f}초 | {v['median_paired_speedup_vs_latent_full']:.2f}× |")
        md+=['','official은 미래 VAE 복원 포함, full/cap은 동등한 latent 입력으로 점수를 계산하는 경로. 같은 GPU에서 후보 8개 직렬 실행. 8-GPU 공식 serving latency 재현으로 해석하지 않음.','',
             '신뢰구간은 episode 단위 bootstrap 2,000회. 같은 episode의 시점 3개를 독립 표본으로 취급하지 않음.','',
             '실제 로봇 성공률 미평가. 공개 학습 데모 분석이며, 선택 일치율은 실제 행동 품질의 정답이 아님. Adaptive 규칙은 이번 실험 범위 밖.','',
             '정상 완료 기준: 모든 worker 성공 + 관측 누락/중복/설정/15-value/재실행 일치 검사 통과.']
        (root/'REPORT.md').write_text('\n'.join(md)+'\n')
    return out


def smoke_audit(root):
    report=summarize(root,'smoke',True)
    rows=read_rows(root,'smoke')
    checks=[v for r in rows for v in r['validation']]
    assert len(checks)==5 and all(v==dict(candidate=0,native_future_exact=3,native_value_exact=15,prefix_exact=6) for v in checks)
    assert all(len(r['replay'])==4 for r in rows)
    source=Path(__file__).with_name('ensemble_aloha.py')
    audit=dict(passed=True,time=time.time(),observations=5,candidates=8,native_future_exact=15,
        native_value_exact=75,prefix_exact=30,end_to_end_replays=20,source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        official_futures=[1,3,5],official_value_steps=[1,2,3,4,5],majority_threshold=0.05,report=report)
    write(root/'SMOKE_AUDIT.json',audit)
    return audit


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--final',action='store_true')
    a=ap.parse_args();r=smoke_audit(a.root) if a.smoke else summarize(a.root,final=a.final)
    print(json.dumps({k:r[k] for k in ['passed','complete','observations'] if k in r}))
