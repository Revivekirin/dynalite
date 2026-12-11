"""Compile a frozen workload from development-only choices and the existing cohort."""
from pathlib import Path
import os,json,hashlib,random,sys
from collections import Counter
D=Path(__file__).resolve().parent
R=Path(os.environ['R'])
EXTRA=['command_eta','command_factual_probe','command_factual_report','command_figure','command_budget','command_norm','command_norm_report','command_full_report','command_stats','command_encoding','command_matrix','command_matrix_report',
       'command_time','time_slots','command_logged','command_logged_report','command_probe','command_design']
MODES=['raw/full','raw/short','raw/cheap','canonical/cheap','mean/cheap','canonical/three']
def prepare(name,source,placements,probes,full):
    randomizer=random.Random(148)
    grouped={}
    for j in source:grouped.setdefault(j[1],[]).append(j)
    for a in grouped.values():randomizer.shuffle(a)
    scenes=[a[k] for k in range(max(map(len,grouped.values()))) for a in grouped.values() if k<len(a)]
    assert len(set(j[0] for j in scenes))==len(scenes)
    primary=[j+['logged'] for j in scenes[:4]] if full else []
    tail=[]
    for k,j in enumerate(scenes):
        primary += [j+['matrix'],j+['controls'],j+['tolerance'],j+['norm']]
        if k>=4 or not full:primary.append(j+['logged'])
        if 'mean:action:radius' in probes:primary.append(j+['factual'])
        if k<40:tail.append(j[:4]+[j[4]+1000000000,'repeat'])
    jobs=primary+tail+[j+['time'] for j in scenes[:20]]
    out=dict(session='dynalite_'+name+'_1207',module='command_full',jobs=jobs,extra=EXTRA,
        resources='four H200s, one serial model worker per GPU',phase='locked evaluation' if full else 'development',probes=probes,placements=sorted(set(placements.values())),
        placement_modes=['raw','canonical'],locked=placements,matrix_blocks=2,reps=2,refs=4,
        timing_modes=MODES+['probe/'+s for s in probes],timing_reps=3,analyzer='command_full_report',
        picture_seed=scenes[0][4],cohort_sha256=hashlib.sha256((D/'proposed_cohort.json').read_bytes()).hexdigest(),
        sampling='within instruction shuffle 148, round robin. repeat and timing use first 8 and 4 per instruction.',
        seeds='pool base+0..7, donors base+100..103, paired test blocks 4,5, references 6..9, tolerance future 10..17 vs value 4, logged 20,21. repeat base +1 billion.',
        assumptions='successful training demonstrations. episodes previously exposed, new frames and candidate seeds.',
        primary=['change/swap_minus_depth/top1','change/perm_minus_depth/top1','pairing/full/pair_gain',
                 'gain/1/ee_mm/common_minus_opposed/nine'])
    return out

if __name__=='__main__':
    c=json.loads((D/'proposed_cohort.json').read_text())
    if sys.argv[1]=='full':
        evidence={k:R/k/'summary.json' for k in ['grid-aloha','matrix','probe','logged','norm','whole','factual','bridge']}
        assert all(json.loads(p.read_text())['n']==20 and not json.loads(p.read_text())['partial'] for p in evidence.values())
        choices=json.loads(evidence['probe'].read_text())['choices']
        targets=json.loads(evidence['grid-aloha'].read_text())['selection']
        probes=sorted(set(v['name'] for v in choices.values() if v['score_check']>v['simple_check'] and v['score_explore']>v['best_simple_explore']))
        if json.loads(evidence['whole'].read_text())['advance']:probes.append('raw:whole:radius')
        out=prepare('full',c['evaluation'],{k:v['locked_four'] for k,v in targets.items()},probes,True)
        out['selection_hashes']={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in evidence.items()}
        out['probe_choices']=choices
        out['transfer']='Grid calibrated using simple tiling. Exact tiling deployed; checked same dev winners for native, short and locked 4 placements in bridge. Recompute K8 and fine tolerance on evaluation.'
        assert not set(j[0] for j in c['evaluation'])&set(j[0] for j in c['calibration'])
    else:
        from cliffstop_replay import search_space
        keys=sorted(search_space({4}))
        out=prepare(sys.argv[1],c['calibration'][0:1],dict(raw=keys[0],canonical=keys[-1]),
                    ['raw:future:4','canonical:action:radius'],False)
    print(json.dumps(out))
