"""Audit and summarize repeated value seeds; observations remain the sample unit."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import time
import numpy as np
import torch
from prepare_aloha import write
from value_budget_aloha import source_rows,native_cpu_aggregate,subset_score


def rows_from(root,phase):
    rows=[]
    for p in sorted(root.glob(f'{phase}_part*/seed_values.jsonl')):
        raw=p.read_bytes()
        if raw and not raw.endswith(b'\n'):raw=raw[:raw.rfind(b'\n')+1]
        rows.extend(json.loads(x) for x in raw.splitlines())
    assert len(rows)==len({r['index'] for r in rows})
    return sorted(rows,key=lambda r:r['index'])


def partitions(size):
    groups=list(combinations(range(8),size));out=[]
    for a in groups:
        for b in groups:
            if a<b and set(a).isdisjoint(b):out.append((a,b))
    return out


def interval(values):
    a=np.array(values);draw=np.random.default_rng(20261103).integers(0,len(a),(2000,len(a)))
    return np.quantile(a[draw].mean(axis=1),[.025,.975]).tolist()


def summarize(root,phase='full',final=False):
    torch.set_num_threads(2)
    c=json.loads((root/'CONTRACT.json').read_text());rows=rows_from(root,phase)
    original,source_report=source_rows(c['reference_run']);reference={r['index']:r for r in original}
    out=dict(complete=final,phase=phase,updated=time.time(),observations=len(rows),episodes=len({r['episode'] for r in rows}),stability={},budget_vs_new_seeds=[])
    if final:
        assert {r['index'] for r in rows}==set(range(5) if phase=='smoke' else c['indices'])
        for i in range(4):
            p=root/f'{phase}_part{i}';cfg=json.loads((p/'CONFIG.json').read_text())
            assert json.loads((p/'EXIT.json').read_text())['passed']
            assert json.loads((p/'COMPLETE.json').read_text())['config_sha256']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        for row in rows:
            assert len(row['candidates'])==8
            for i,cand in enumerate(row['candidates']):
                assert cand['candidate']==i and cand['action_seed']==195+i
                assert set(cand['seed_blocks'])=={str(k) for k in range(8)}
                for val in cand['seed_blocks'].values():
                    assert len(val['raw_values'])==15 and np.isfinite(val['raw_values']).all()
                    assert all(0<=x<=1 for x in val['raw_values']) and 0<=val['score']<=1
                    assert val['success_votes']==sum(x>.05 for x in val['raw_values'])
                if phase=='full':
                    old=reference[row['index']]['candidates'][i]
                    assert cand['action_sha256']==old['action_sha256'] and cand['futures']==old['futures']
                    assert cand['seed_blocks']['0']==old['conditions']['full']
                    assert cand['seed_blocks']['1']==old['conditions']['value_shift']
            artifact=root/f"{phase}_part{next(i for i in range(4) if (root/f'{phase}_part{i}'/'tensors'/row['artifact']).exists())}"/'tensors'/row['artifact']
            assert hashlib.sha256(artifact.read_bytes()).hexdigest()==row['artifact_sha256']
            payload=torch.load(artifact,map_location='cpu',weights_only=False)
            assert payload['actions'].shape==(8,50,14) and torch.isfinite(payload['actions']).all()
            for i,action in enumerate(payload['actions']):
                assert hashlib.sha256(action.numpy().tobytes()).hexdigest()==row['candidates'][i]['action_sha256']
                assert [sorted(p) for p in payload['future_paths'][i]]==[[1],[1,3],[1,3,5]]
                for path in payload['future_paths'][i]:
                    last=path[max(path)]
                    assert all(torch.isfinite(x).all() and torch.equal(x[:,:,:6],last[:,:,:6]) for x in path.values())
            scale=np.maximum(np.asarray(payload['action_scale']),1e-6);a=payload['actions'].numpy()
            pairwise=np.sqrt(np.mean(((a[:,None]-a[None,:])/scale)**2,axis=(-2,-1)))
            assert np.array_equal(pairwise,np.array(row['action_pairwise_normalized_rms']))
        out['raw_sha256']={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob(f'{phase}_part*/seed_values.jsonl')}
    if rows:
        scores=[np.array([[cand['seed_blocks'][str(k)]['score'] for cand in r['candidates']] for k in range(8)]) for r in rows]
        for size in [1,2,4]:
            pairs=partitions(size);agreement=[];distances=[]
            for row,s in zip(rows,scores):
                aa=np.array(row['action_pairwise_normalized_rms']);matches=[]
                for a,b in pairs:
                    i=int(s[list(a)].mean(0).argmax());j=int(s[list(b)].mean(0).argmax())
                    matches.append(i==j)
                    if i!=j:distances.append(float(aa[i,j]))
                agreement.append(float(np.mean(matches)))
            out['stability'][str(size)]=dict(seed_blocks_per_group=size,partitions_per_observation=len(pairs),
                mean_agreement=float(np.mean(agreement)),observation_bootstrap_95ci=interval(agreement),
                median_action_distance_if_disagree=float(np.median(distances)) if distances else None)
        primary=[];distances=[];all_distances=[]
        for row,s in zip(rows,scores):
            a=int(s[[0,2,4,6]].mean(0).argmax());b=int(s[[1,3,5,7]].mean(0).argmax())
            primary.append(a==b);d=np.array(row['action_pairwise_normalized_rms'])
            if a!=b:distances.append(float(d[a,b]))
            all_distances.extend(d[np.triu_indices(8,1)].tolist())
        out['primary_even_vs_odd_4blocks']=dict(agreement=float(np.mean(primary)),observations=len(rows),
             median_action_distance_if_disagree=float(np.median(distances)) if distances else None)
        out['all_candidate_action_distance']=dict(median=float(np.median(all_distances)),p10=float(np.quantile(all_distances,.1)),p90=float(np.quantile(all_distances,.9)))
        out['value_only_followup_gate']=dict(threshold=c['followup_gate'],passed=final and phase=='full' and out['stability']['4']['mean_agreement']>=c['followup_gate'],
            scope='Resource-allocation heuristic only, conditional on fixed future predictions. Not a robot-success or overall-planner-stability criterion.')
        if phase=='full':
            aggregate=native_cpu_aggregate(c['vendor'])
            for future in ['full','cap1','cap3']:
                for budget in [3,6,15]:
                    matches=[];loss=[]
                    for row,s in zip(rows,scores):
                        heldout=s[2:].mean(0);old=reference[row['index']]
                        cur=[subset_score(cand['conditions'][future],budget,aggregate) for cand in old['candidates']]
                        pick=int(np.argmax(cur));matches.append(pick==int(heldout.argmax()));loss.append(float(heldout.max()-heldout[pick]))
                    out['budget_vs_new_seeds'].append(dict(future=future,value_predictions=budget,observations=len(rows),
                         agreement=float(np.mean(matches)),mean_reference_score_loss=float(np.mean(loss))))
    write(root/('REPORT.json' if phase=='full' else 'SMOKE_REPORT.json'),out)
    if phase=='full':
        md=['# 고정 미래·value seed 반복','',f"상태: {'완료·검증 통과' if final else '진행 중'} · 관측 {len(rows)}/60개",'',
            '행동·미래 고정, 서로 다른 value 시작 잡음 8묶음. 각 묶음은 공식 15-value majority_mean. 여러 묶음의 점수 평균은 진단용 변형.','',
            '| 그룹당 seed 묶음 | 서로 겹치지 않는 두 그룹의 선택 일치 | 관측당 분할 수 |','| --- | ---: | ---: |']
        for v in out['stability'].values():md.append(f"| {v['seed_blocks_per_group']} | {v['mean_agreement']:.1%} | {v['partitions_per_observation']} |")
        if rows:
            md+=['',f"사전 지정한 짝수/홀수 4묶음 비교: {out['primary_even_vs_odd_4blocks']['agreement']:.1%}.", '',
                '| 미래 계산 | value 수 | 새 seed 6묶음 평균과 선택 일치 |','| --- | ---: | ---: |']
            for v in out['budget_vs_new_seeds']:md.append(f"| {v['future']} | {v['value_predictions']} | {v['agreement']:.1%} |")
            md+=['','후보당 새 seed 6묶음의 점수 평균은 기준선·저예산 설정과 value 잡음을 공유하지 않는 진단용 기준. 실제 정답이 아님.','',
                 '행동 차이는 관절별 학습 데이터 표준편차로 나눈 trajectory RMS. 행동 hash의 차이만으로 동작이 크게 달라졌다고 판단하지 않음.','',
                 '모든 분할은 같은 관측의 반복 측정. 통계 표본 수는 관측·episode 60개이며 분할 수를 독립 표본 수로 사용하지 않음. 미래 잡음·실제 성공률·속도는 이번 반복 실험에서 평가하지 않음.']
        (root/'REPORT.md').write_text('\n'.join(md)+'\n')
    return out


def smoke_audit(root):
    r=summarize(root,'smoke',True);rows=rows_from(root,'smoke')
    assert len(rows)==5 and all(x['validation']==[dict(native_futures=3,roundtrip_futures=3,repeated_values=15,repeated_actions=1)] for x in rows)
    src=Path(__file__).with_name('value_seed_aloha.py')
    audit=dict(passed=True,time=time.time(),observations=5,native_future_exact=15,roundtrip_future_exact=15,
         repeat_value_exact=75,repeat_action_exact=5,serialized_observations=5,source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),report=r)
    write(root/'SMOKE_AUDIT.json',audit);return audit


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--final',action='store_true')
    a=p.parse_args();out=smoke_audit(a.root) if a.smoke else summarize(a.root,final=a.final)
    print(json.dumps({k:out[k] for k in ['passed','complete','observations'] if k in out}))
