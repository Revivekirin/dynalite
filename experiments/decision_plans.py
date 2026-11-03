"""Development-only selection plans with explicit cache-aware NFE accounting."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from value_budget_aloha import native_cpu_aggregate

ACTUAL=[1,1,3,4,5]
THRESHOLDS=[0.,.000025,.00005,.0001,.00025,.0005,.001]


def cheap_plans():
    result=[]
    for mode in ['independent','common']:
        for draws in [[0],[2],[4],[0,2],[0,2,4]]:
            for pairing in ['plus','negative','iid']:
                result.append(dict(seed_mode=mode,draws=draws,pairing=pairing,cap=None))
        for cap in [1,2,3]:
            result.append(dict(seed_mode=mode,draws=list(range(5)),pairing='plus',cap=cap))
    return result


def plan_id(plan):
    return hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()[:12]


def cheap_scores(row,plan,aggregate):
    scores=[];calls=0;cached=[]
    for c,candidate in enumerate(row['candidates']):
        values=[];saved=0
        for member in range(3):
            for draw in plan['draws']:
                key=member*5+draw
                variants=['plus'] if plan['pairing']=='plus' else ['plus',plan['pairing']]
                for variant in variants:
                    trace=candidate['plus'][key] if variant=='plus' else candidate[variant][str(key)]
                    used=min(plan['cap'] or len(trace),len(trace))
                    values.append(torch.tensor([trace[used-1]],dtype=torch.float32));calls+=used
                    if variant=='plus' and used==len(trace) and (plan['seed_mode']=='independent' or c==0):
                        saved+=ACTUAL[draw]
        scores.append(float(aggregate(values,'majority_mean')[0]));cached.append(saved)
    return np.array(scores),calls,np.array(cached)


def evaluate(scores,calls,cached,native,reference,method):
    order=np.argsort(-scores,kind='stable');fallback=False
    if method['kind']=='shortlist':
        keep=order[:method['k']]
        final=np.full(8,-np.inf);final[keep]=native[keep]
        pick=int(final.argmax());calls+=int(sum(42-cached[i] for i in keep))
    else:
        pick=int(scores.argmax())
        gap=float(scores[order[0]]-scores[order[1]])
        if gap<method['threshold']:
            fallback=True;pick=int(native.argmax());calls+=336-int(sum(cached))
    return dict(match=pick==int(native.argmax()),reference_match=pick==int(reference.argmax()),
        reference_loss=float(reference.max()-reference[pick]),native_loss=float(native.max()-native[pick]),
        calls=int(calls),selected=pick,fallback=fallback)


def metric(items):
    return {k:float(np.mean([r[k] for r in items])) for k in ['match','reference_match','reference_loss','native_loss','calls','fallback']}


def analyze(root,write=True):
    torch.set_num_threads(2)
    contract=json.loads((root/'SCOUT_CONTRACT.json').read_text());aggregate=native_cpu_aggregate(contract['vendor'])
    probes={}
    for p in (root/'probes').glob('*.json'):
        r=json.loads(p.read_text());assert r['controls_passed'] and r['nfe']==774 and r['physical_gpu'] in [0,1]
        probes[(r['index'],r['block'],r['seed_mode'])]=r
    source={}
    for p in Path(contract['source_run']).glob('full_part*/seed_values.jsonl'):
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if r['index'] in contract['calibration_indices']+contract['validation_indices']:source[r['index']]=r
    pairs={}
    for index in contract['calibration_indices']+contract['validation_indices']:
        for block in contract['primary_blocks']+contract['extra_blocks']:
            a=probes.get((index,block,'independent'));b=probes.get((index,block,'common'))
            if a is None or b is None:continue
            native=np.array([c['full']['score'] for c in a['candidates']])
            reference=np.array([[c['seed_blocks'][str(k)]['score'] for c in source[index]['candidates']] for k in range(2,8)]).mean(0)
            pairs[(index,block)]=(a,b,native,reference)
    cal=[key for key in pairs if key[0] in contract['calibration_indices'] and key[1] in contract['primary_blocks']]
    val=[key for key in pairs if key[0] in contract['validation_indices'] and key[1] in contract['primary_blocks']]
    stress=[key for key in pairs if key[0] in contract['validation_indices'] and key[1] in contract['extra_blocks']]
    def baseline(keys):
        return dict(reference_match=float(np.mean([pairs[k][2].argmax()==pairs[k][3].argmax() for k in keys])) if keys else None,
            reference_loss=float(np.mean([pairs[k][3].max()-pairs[k][3][pairs[k][2].argmax()] for k in keys])) if keys else None)
    base_cal=baseline(cal);base_val=baseline(val);ranked=[]
    for cheap in cheap_plans():
        cached_data={}
        for key,pair in pairs.items():
            row=pair[0] if cheap['seed_mode']=='independent' else pair[1]
            cached_data[key]=cheap_scores(row,cheap,aggregate)
        for kind in ['shortlist','direct']:
            options=[dict(kind=kind,k=k) for k in [2,4,6]] if kind=='shortlist' else [dict(kind=kind,threshold=t) for t in THRESHOLDS]
            candidates=[]
            for method in options:
                def results(keys):
                    return [evaluate(*cached_data[k],pairs[k][2],pairs[k][3],method) for k in keys]
                if not cal:continue
                m=metric(results(cal));passed=m['match']>=.95 and m['reference_match']>=base_cal['reference_match']-.05 and m['reference_loss']<=base_cal['reference_loss']+.00005
                candidates.append((not passed,m['calls'] if passed else -m['match'],m['calls'],method,m))
            if not candidates or not val:continue
            _,_,_,method,calibration=min(candidates,key=lambda x:x[:3])
            vals=[evaluate(*cached_data[k],pairs[k][2],pairs[k][3],method) for k in val]
            validation=metric(vals)
            tier=1 if (validation['match']>=.95 and validation['calls']<=.85*336 and validation['reference_match']>=base_val['reference_match']-.05 and validation['reference_loss']<=base_val['reference_loss']+.00005) else 2
            full_plan=dict(cheap=cheap,**method)
            ranked.append(dict(id=plan_id(full_plan),plan=full_plan,tier=tier,calibration=calibration,validation=validation,
                stress=metric([evaluate(*cached_data[k],pairs[k][2],pairs[k][3],method) for k in stress]) if stress else None))
    ranked.sort(key=lambda r:(r['tier'],r['validation']['calls'] if r['tier']==1 else -r['validation']['match'],
                              -r['validation']['reference_match'],r['validation']['reference_loss'],r['validation']['calls']))
    out=dict(probes=len(probes),paired_cases=len(pairs),calibration_cases=len(cal),validation_cases=len(val),stress_cases=len(stress),
        baseline_validation=base_val,ranked=ranked,ready=len(cal)==20 and len(val)==20,
        scope='Exploratory development selection only; repeated seeds are not independent episodes; full 40 episodes excluded; consensus is a model-based reference, not ground truth.')
    if write:
        from prepare_aloha import write as save
        save(root/'SCOUT_ANALYSIS.json',out)
    return out
