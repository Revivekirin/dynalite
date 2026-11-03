"""Summarize Gate 1 counterexamples; observed ranges are not uniform guarantees."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from prepare_aloha import write

MODES=['value_permutation','auxiliary_swap','joint']


def rows_from(root,phase):
    rows=[]
    for p in sorted(root.glob(f'{phase}_part*/gate1.jsonl')):
        raw=p.read_bytes()
        if raw and not raw.endswith(b'\n'):raw=raw[:raw.rfind(b'\n')+1]
        rows.extend(json.loads(x) for x in raw.splitlines())
    assert len(rows)==len({r['case_id'] for r in rows})
    return rows


def lower_bound(group,mode,metric):
    values=[group['baseline'][metric]]+[x[metric] for x in group['modes'][mode]]
    return (max(values)-min(values))/2


def summarize(root,phase='full',final=False):
    torch.set_num_threads(2)
    rows=rows_from(root,phase);c=json.loads((root/'CONTRACT.json').read_text())
    out=dict(complete=final,updated=time.time(),phase=phase,cases=len(rows),observations=len({r['index'] for r in rows}),
             epsilon=c['epsilon'],primary={},instant_by_sigma={},controls_passed=all(r['controls_passed'] for r in rows))
    if final:
        indices=c['smoke_indices'] if phase=='smoke' else c['indices']
        cs=[0] if phase=='smoke' else c['candidates'];fs=[0] if phase=='smoke' else c['future_members']
        assert {r['case_id'] for r in rows}=={f'{i:04d}_c{x}_f{f}' for i in indices for x in cs for f in fs}
        for i in range(4):
            p=root/f'{phase}_part{i}';cfg=json.loads((p/'CONFIG.json').read_text())
            assert json.loads((p/'EXIT.json').read_text())['passed']
            assert json.loads((p/'COMPLETE.json').read_text())['config_sha256']==hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()).hexdigest()
        for row in rows:
            assert row['controls_passed'] and row['nfe']==460 and row['original_value_parity']==8
            assert row['max_mean_drift64']<1e-10 and len(row['instant'])==10 and len(row['terminal'])==2
            for stage in ['instant','terminal']:
                for group in row[stage]:
                    assert set(group['modes'])==set(MODES)
                    for mode in MODES:
                        assert [v['donor_block'] for v in group['modes'][mode]]==list(range(2,8))
                        for val in [group['baseline']]+group['modes'][mode]:
                            assert all(np.isfinite(val[k]) for k in ['u','preclip','value','coordinate_std']) and 0<=val['value']<=1
            paths=list(root.glob(f'{phase}_part*/states/'+row['artifact']));assert len(paths)==1
            assert hashlib.sha256(paths[0].read_bytes()).hexdigest()==row['artifact_sha256']
            data=torch.load(paths[0],map_location='cpu',weights_only=False)
            assert data['case_id']==row['case_id'] and len(data['noisy_inputs'])==2
            for block in [0,1]:
                assert len(data['noisy_inputs'][block])==5
                for step,x in enumerate(data['noisy_inputs'][block]):
                    assert x.shape==(1,16,11,28,28) and torch.isfinite(x).all()
                    record=next(g for g in row['instant'] if g['anchor_block']==block and g['step']==step)
                    assert abs(float(x[:,:,-1].double().mean())-record['input_mean64'])<1e-10
        out['raw_sha256']={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob(f'{phase}_part*/gate1.jsonl')}
        out['native_value_parity_count']=len(rows)*8;out['verified_control_pairs']=len(rows)*24
        out['native_dit_nfe']=sum(r['nfe'] for r in rows)
    def stats(mode,stage,metric,sigma=None):
        byobs={}
        for row in rows:
            for group in row[stage]:
                if sigma is not None and group['sigma']!=sigma:continue
                byobs.setdefault(row['index'],[]).append(lower_bound(group,mode,metric))
        values=[max(x) for x in byobs.values()]
        return dict(observations=len(values),median_observation_max=float(np.median(values)),
            p95_observation_max=float(np.quantile(values,.95)),max=float(max(values)),
            fraction_observations_exceed={str(e):float(np.mean(np.array(values)>e)) for e in c['epsilon_sweep']})
    if rows:
        for mode in MODES:
            out['primary'][mode]={metric:stats(mode,'terminal',metric) for metric in ['preclip','value']}
            for sigma in [80.,42.29112243652344,20.972448348999023,9.618250846862793,4.]:
                out['instant_by_sigma'].setdefault(str(sigma),{})[mode]=stats(mode,'instant','preclip',sigma)
        frac=out['primary']['joint']['value']['fraction_observations_exceed'][str(c['epsilon'])]
        out['interpretation']=dict(endpoint_counterexamples_observed=frac>0,
            widespread_endpoint_counterexamples=frac>c['widespread_fraction'],
            scope='Conditional on tested future conditions and initial means. Intermediate swaps are stress diagnostics. Neither proof of global scalar sufficiency nor robot-success evaluation.')
    write(root/('REPORT.json' if phase=='full' else 'SMOKE_REPORT.json'),out)
    if phase=='full':
        labels=dict(value_permutation='Value 좌표 순서',auxiliary_swap='보조 noisy 입력',joint='두 요소 함께')
        md=['# VLS Gate 1 — mean-only 응답 가설','',f"상태: {'완료·실행 검증 통과' if final else '진행 중'} · 미래 조건 {len(rows)}/360개 · 관측 {out['observations']}/60개",'',
            '같은 미래·초기 Value 평균에서 6개 개입을 수행한 뒤 native 5-step을 끝까지 재실행. 아래 값은 같은 평균의 최종 응답 범위 R/2이며, 그 입력들을 하나의 scalar 함수로 재현할 때 필요한 최악 오차의 하한.','',
            '| 변경 | 관측별 최대 R/2 중앙값 | 95백분위 | ε=0.0001 초과 관측 |','| --- | ---: | ---: | ---: |']
        for mode,v in out['primary'].items():
            s=v['value'];md.append(f"| {labels[mode]} | {s['median_observation_max']:.7f} | {s['p95_observation_max']:.7f} | {s['fraction_observations_exceed'][str(c['epsilon'])]:.1%} |")
        md+=['','관측별 최대는 해당 관측의 후보 2개·미래 3개·기준 잡음 2개에서의 최대값. 반복 개입이나 미래 조건을 독립 episode로 세지 않음.','',
            '초기 σ=80은 Gaussian 입력의 평균·조건을 유지한 개입. 중간 상태 교체는 결합 분포를 벗어날 수 있어 별도 stress 진단으로 보관. 즉시 응답과 최종 응답도 구분.','',
            'ε는 사전에 정한 탐색 정확도이며 실제 성공률 허용 오차가 아님. 테스트에서 반례가 없더라도 공통 확률 법칙의 존재·식별성·속도 이득을 보장하지 않음.']
        (root/'REPORT.md').write_text('\n'.join(md)+'\n')
    return out


def smoke_audit(root):
    r=summarize(root,'smoke',True);assert r['cases']==5 and r['controls_passed']
    worker=Path(__file__).with_name('vls_gate1_aloha.py')
    out=dict(passed=True,time=time.time(),cases=5,source_sha256=hashlib.sha256(worker.read_bytes()).hexdigest(),
        original_value_parity_count=r['native_value_parity_count'],verified_control_pairs=r['verified_control_pairs'],native_dit_nfe=r['native_dit_nfe'])
    write(root/'SMOKE_AUDIT.json',out);return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--smoke',action='store_true');p.add_argument('--final',action='store_true')
    a=p.parse_args();r=smoke_audit(a.root) if a.smoke else summarize(a.root,final=a.final)
    print(json.dumps({k:r[k] for k in ['passed','complete','cases','observations'] if k in r}))
