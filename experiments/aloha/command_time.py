"""Real unbatched eight-candidate selection latency on a single H200.

Includes generation of all original commands, input construction, forecast,
value scoring, and choice. Omits camera acquisition and visualization. Paths
use the uninstrumented production scorer inside the timed repetitions.
"""
import copy
from contextlib import ExitStack
from hashlib import sha256
import time
import numpy as np
from command_grid import seeds
from command_probe import bank,scale_action,scale_future,whole_diff
from time_slots import fresh_future


def expected(mode):
    if mode.startswith('probe/'):return [80,8,8]
    return {'full':[80,72,336],'short':[80,24,336],'cheap':[80,8,8],'three':[80,24,24]}[mode.split('/')[1]]


def predict(study,item,base,mode,count=False):
    fs,vs=seeds(base,4)
    if mode.startswith('probe/'):
        bg,layer,size=mode[6:].split(':')
        kind='cheap'
    else:
        bg,kind=mode.split('/')
        layer,size='future','1'
    stamp=[]
    def split():
        study.torch.cuda.synchronize()
        stamp.append(time.perf_counter())
    calls=[0,0,0]
    part=0
    def hook(*_):calls[part]+=1
    with ExitStack() as stack:
        if count:
            for m in (study.base,study.planner):stack.callback(m.net.register_forward_pre_hook(hook).remove)
        split()
        acts=[study.action(item,base+i) for i in range(8)]
        split()
        if bg=='raw' and size=='1':
            xs=acts;lam=1.
        else:
            states,diff,ratio=bank(study,acts,[bg])
            xs=states[bg]
            lam=ratio if size=='radius' else float(size)
            if layer=='action':xs=scale_action(xs,diff,lam)
            if layer=='whole':xs=scale_action(xs,whole_diff(study,xs),lam)
        split()
        part=1
        cap=1 if kind in ('short','three') else None
        ns=[1] if kind=='cheap' else [1,3,5]
        futures=[[fresh_future(study,x,fs+j,n,cap,False)[1] for j,n in enumerate(ns)] for x in xs]
        if layer=='future' and lam!=1:
            assert kind=='cheap'
            futures=[[z] for z in scale_future(study,[f[0] for f in futures],lam)]
        split()
        part=2
        draws=5 if kind in ('full','short') else 1
        scores=[]
        for a,z in zip(acts,futures):
            s=study.native.get_value_prediction(study.cfg,study.planner,copy.deepcopy(a['data_batch']),z,
                  seed=vs,randomize_seed=False,num_denoising_steps_value=draws,use_ensemble_value_predictions=True,
                  num_value_predictions_in_ensemble=draws)
            scores.append(float(s['value_prediction']))
        winner=np.argmax(scores)
        _=acts[winner]['actions']
        split()
    if count:assert calls==expected(mode),(mode,calls)
    h=sha256(np.array([a['actions'] for a in acts]).tobytes()).hexdigest()
    return np.array(scores),np.diff(stamp),h


def run(study,item,job,config,data,progress):
    base=job[4]
    modes=config['timing_modes']
    reps=config.get('timing_reps',3)
    gen=np.random.default_rng(base+95000)
    actual=np.empty((reps,len(modes),4))
    scores=np.empty((len(modes),8))
    order=[]
    sig=None
    for k in range(-1,reps):
        indices=gen.permutation(len(modes))
        order.append(indices)
        for j in indices:
            mode=modes[j]
            s,secs,h=predict(study,item,base,mode,count=k<0)
            if sig is None:sig=h
            assert h==sig
            if k<0:scores[j]=s
            else:
                assert np.array_equal(s,scores[j])
                actual[k,j]=secs
            progress(stage='timing',rep=k+1,mode=mode)
    return dict(times=actual,scores=scores,modes=np.array(modes),order=order,action_hash=sig,
                calls=np.array([expected(m) for m in modes]))
