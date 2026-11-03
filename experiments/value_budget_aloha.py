"""CPU-only, frozen value subsets of the completed ensemble experiment."""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from prepare_aloha import write


SUBSETS={3:[2,7,12],6:[2,0,7,5,12,10],15:list(range(15))}
VALUE_CALLS={3:9,6:12,15:45}
FUTURE_CALLS={'full':9,'cap1':3,'cap3':7}


def native_cpu_aggregate(vendor):
    """Execute only the pinned official aggregation function, without model imports."""
    source=Path(vendor)/'cosmos_policy/experiments/robot/cosmos_utils.py'
    node=next(n for n in ast.parse(source.read_text()).body
              if isinstance(n,ast.FunctionDef) and n.name=='aggregate_value_predictions')
    scope={'torch':torch,'np':np,'List':list}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(source),'exec'),scope)
    return scope['aggregate_value_predictions']


def subset_score(condition,budget,aggregate):
    if budget==15:return condition['score']
    raw=[torch.tensor([condition['raw_values'][j]],dtype=torch.float32) for j in SUBSETS[budget]]
    return float(aggregate(raw,'majority_mean')[0])


def source_rows(root):
    root=Path(root);report=json.loads((root/'REPORT.json').read_text())
    assert report['complete'] and json.loads((root/'FULL_COMPLETE.json').read_text())['passed']
    rows=[]
    for name,digest in sorted(report['raw_sha256'].items()):
        raw=(root/name/'ensemble.jsonl').read_bytes()
        assert raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest()==digest
        rows.extend(json.loads(line) for line in raw.splitlines())
    assert len(rows)==540 and {r['index'] for r in rows}==set(range(540))
    return sorted(rows,key=lambda r:r['index']),report


def analyze(source,output):
    torch.set_num_threads(2)
    rows,report=source_rows(source);aggregate=native_cpu_aggregate(report['contract']['vendor'])
    results=[]
    for future in ['full','cap1','cap3']:
        for budget in [3,6,15]:
            same=[];independent=[];loss=[];margins=[]
            for row in rows:
                scores=np.array([subset_score(c['conditions'][future],budget,aggregate) for c in row['candidates']])
                ref=np.array([c['conditions']['full']['score'] for c in row['candidates']])
                alt=np.array([c['conditions']['value_shift']['score'] for c in row['candidates']])
                pick=int(scores.argmax());same.append(pick==int(ref.argmax()));independent.append(pick==int(alt.argmax()))
                loss.append(float(ref.max()-ref[pick]));margins.append(float(np.sort(scores)[-1]-np.sort(scores)[-2]))
            results.append(dict(future=future,value_predictions=budget,observations=len(rows),
                same_noise_agreement=float(np.mean(same)),other_value_noise_agreement=float(np.mean(independent)),
                mean_reference_score_loss=float(np.mean(loss)),median_top2_margin=float(np.median(margins)),
                denoiser_calls_per_candidate=10+FUTURE_CALLS[future]+VALUE_CALLS[budget]))
    out=dict(complete=True,source_run=str(source),source_raw_sha256=report['raw_sha256'],
             subsets=SUBSETS,value_calls=VALUE_CALLS,results=results,
             scope='Saved predictions only. CPU aggregation; no measured latency or robot success. References are model scores, not ground truth.')
    write(output/'REPORT.json',out)
    md=['# 저장된 value 예산 비교','',
        '관측 540개, 기존 행동·미래·value 예측 재사용. 각 미래에서 step 3 예측을 선택하면 총 3개, step 3·1 예측이면 총 6개. 개별 예측의 seed·step은 유지.','',
        '| 미래 계산 | value 수 | 같은 value 잡음 기준과 선택 일치 | 별도 value 잡음 기준과 선택 일치 | 후보당 총 denoiser 호출 |',
        '| --- | ---: | ---: | ---: | ---: |']
    for v in results:
        md.append(f"| {v['future']} | {v['value_predictions']} | {v['same_noise_agreement']:.1%} | {v['other_value_noise_agreement']:.1%} | {v['denoiser_calls_per_candidate']} |")
    md+=['','같은 잡음 기준은 공식 full 점수, 별도 잡음 기준은 기존 value seed +1000 점수. 두 기준 모두 실제 정답이 아닌 진단용.','',
         '호출 수는 계산량 지표이며 속도 실측이 아님. CPU float32 집계의 반올림 차이 가능. 15개 설정은 저장된 공식 점수 그대로 사용.']
    output.mkdir(parents=True,exist_ok=True);(output/'REPORT.md').write_text('\n'.join(md)+'\n')
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=analyze(a.source,a.output);print(json.dumps(out['results'],indent=2))
