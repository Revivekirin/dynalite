"""Actual cache-aware decision policy and same-GPU paired value-only timing."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from decision_probe_aloha import ProbeStudy, ACTUAL
from ensemble_aloha import PrefixExit
from prepare_aloha import write
from decision_plans import cheap_scores, evaluate
from value_budget_aloha import native_cpu_aggregate


class RuntimeStudy(ProbeStudy):
    def runtime_draw(self,template,future,seed,steps,cap=None,initial=None):
        batch=copy.deepcopy(template['data_batch']);batch['num_conditional_frames']=10
        batch['mask_current_state_action_for_value_prediction']=True
        original=self.planner.sampler.forward;capture={};calls=0
        def sampler(fn,x,*a,**kw):
            capture['initial']=x.detach().clone()
            def observed(noisy,sigma):
                nonlocal calls
                y=fn(noisy,sigma);calls+=1
                if cap is not None and calls==cap and calls<ACTUAL[steps-1]:
                    raise PrefixExit(y.to(x.dtype))
                return y
            try:return original(observed,x,*a,**kw)
            except PrefixExit as e:return e.sample
        self.planner.sampler.forward=sampler;before=self.nfe
        kwargs={} if initial is None else dict(x_sigma_max=initial.clone())
        try:
            y=self.planner.generate_samples_from_batch(batch,n_sample=1,num_steps=steps,seed=seed,
                is_negative_prompt=False,use_variance_scale=False,skip_vae_encoding=True,
                previous_generated_latent=future.clone(),**kwargs)
        finally:self.planner.sampler.forward=original
        assert self.nfe-before==calls==min(cap or ACTUAL[steps-1],ACTUAL[steps-1])
        return self.value(y),capture['initial'],calls==ACTUAL[steps-1]

    def baseline(self,templates,futures,block):
        before=self.nfe;scores=[]
        for c in range(8):
            predicted=self.native.get_value_prediction(self.cfg,self.planner,
                copy.deepcopy(templates[c]['data_batch']),[x.clone() for x in futures[c]],
                seed=195+c+1000*block,randomize_seed=False,num_denoising_steps_value=5,
                use_ensemble_value_predictions=True,num_value_predictions_in_ensemble=5)['value_prediction']
            scores.append(float(predicted))
        assert self.nfe-before==336
        assert np.isfinite(scores).all()
        return dict(scores=scores,selected=int(np.argmax(scores)),nfe=336)

    def selected(self,templates,futures,block,plan):
        before=self.nfe;cheap=plan['cheap'];scores=[];cache={}
        for c in range(8):
            seed=195+1000*block+(c if cheap['seed_mode']=='independent' else 0)
            values=[]
            for j in range(3):
                for d in cheap['draws']:
                    v,x,complete=self.runtime_draw(templates[c],futures[c][j],seed+d,d+1,cap=cheap['cap'])
                    values.append(v)
                    if complete and (cheap['seed_mode']=='independent' or c==0):cache[(c,j,d)]=v
                    if cheap['pairing']=='negative':
                        v,_,_=self.runtime_draw(templates[c],futures[c][j],seed+d,d+1,cap=cheap['cap'],initial=-x)
                        values.append(v)
                    elif cheap['pairing']=='iid':
                        v,_,_=self.runtime_draw(templates[c],futures[c][j],seed+d+200000,d+1,cap=cheap['cap'])
                        values.append(v)
            scores.append(self.aggregate(values))
        cheap_scores_gpu=np.array(scores);order=np.argsort(-cheap_scores_gpu,kind='stable')
        fallback=False
        if plan['kind']=='shortlist':keep=order[:plan['k']].tolist()
        elif float(cheap_scores_gpu[order[0]]-cheap_scores_gpu[order[1]])<plan['threshold']:
            fallback=True;keep=list(range(8))
        else:keep=[]
        final=np.full(8,-np.inf)
        for c in keep:
            values=[]
            for j in range(3):
                for d in range(5):
                    value=cache.get((c,j,d))
                    if value is None:value,_,_=self.runtime_draw(templates[c],futures[c][j],195+c+1000*block+d,d+1)
                    values.append(value)
            final[c]=self.aggregate(values)
        pick=int(final.argmax()) if keep else int(cheap_scores_gpu.argmax())
        return dict(selected=pick,cheap_scores=scores,refined_candidates=keep,fallback=fallback,
            refined_scores=[float(v) if np.isfinite(v) else None for v in final],nfe=self.nfe-before)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=[0,1],required=True)
    p.add_argument('--phase',choices=['preflight','full'],required=True);a=p.parse_args();root=a.root.resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES')==str(a.gpu)
    contract=json.loads((root/'FULL_CONTRACT.json').read_text());assert contract['allowed_physical_gpus']==[0,1]
    for name,digest in contract['source_sha256'].items():
        assert hashlib.sha256((Path(__file__).parent.parent/name).read_bytes()).hexdigest()==digest,name
    if a.phase=='full':assert json.loads((root/'PREFLIGHT_AUDIT.json').read_text())['passed']
    assets=json.loads(Path(contract['assets']).read_text());study=RuntimeStudy(assets)
    bank=torch.load(assets['observation_bank'],map_location='cpu',weights_only=False)
    source={}
    for path in Path(contract['source_run']).glob('full_part*/seed_values.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line);source[row['index']]=(row,path.parent/'tensors'/row['artifact'])
    out=root/f'{a.phase}_gpu{a.gpu}';out.mkdir(exist_ok=True)
    path=out/'results.jsonl';previous=[json.loads(v) for v in path.read_text().splitlines()] if path.exists() else []
    done={(x['index'],x['block']) for x in previous}
    if a.phase=='preflight':jobs=[(contract['preflight_indices'][a.gpu],0)]
    else:jobs=[(index,block) for rank,(index,block) in enumerate((i,b) for i in contract['full_indices'] for b in contract['full_blocks']) if rank%2==a.gpu]
    started=time.time();plan=contract['selected_plan']
    write(out/'MODEL_READY.json',dict(pid=os.getpid(),physical_gpu=a.gpu,updated=time.time()))
    with torch.inference_mode():
        for index,block in jobs:
            if (index,block) in done:continue
            row,artifact=source[index];assert hashlib.sha256(artifact.read_bytes()).hexdigest()==row['artifact_sha256']
            payload=torch.load(artifact,map_location='cpu',weights_only=False);templates=[];futures=[]
            for c in range(8):
                t=study.action(bank[index],195+c)
                assert hashlib.sha256(np.asarray(t['actions']).tobytes()).hexdigest()==row['candidates'][c]['action_sha256']
                templates.append(t);futures.append([payload['future_paths'][c][j][n].cuda() for j,n in enumerate([1,3,5])])
            # Warm the actual closures before timing, with identical fixed futures.
            if not done:
                study.score(templates[0],futures[0],195)
                study.selected(templates,futures,block,plan)
            timings=[];native=None;selected=None
            for repeat in range(contract['timing_repeats']):
                order=['baseline','selected'] if (index+block+repeat)%2==0 else ['selected','baseline']
                pair={}
                for name in order:
                    result,elapsed=study.timed(lambda:study.baseline(templates,futures,block) if name=='baseline' else study.selected(templates,futures,block,plan))
                    pair[name+'_seconds']=elapsed
                    if name=='baseline':
                        if native is not None:assert native==result,'Repeated native output changed'
                        native=result
                    else:
                        if selected is not None:assert selected==result,'Repeated selected output changed'
                        selected=result
                timings.append(pair)
            reference=np.array([[c['seed_blocks'][str(k)]['score'] for c in row['candidates']] for k in range(2,8)]).mean(0)
            if a.phase=='preflight':
                # Capture/reaggregation assertions are deliberately outside timers.
                audited_raw=[]
                for c in range(8):
                    raw=study.score(templates[c],futures[c],195+c)
                    assert study.aggregate(raw)==native['scores'][c]
                    audited_raw.append([float(v.item()) for v in raw])
                assert audited_raw==[c['seed_blocks']['0']['raw_values'] for c in row['candidates']]
                native['raw_values']=audited_raw
                probe=root/'probes'/f"{index:04d}_{plan['cheap']['seed_mode']}_b00.json"
                captured=json.loads(probe.read_text());agg=native_cpu_aggregate(contract['vendor'])
                cheap,calls,cached=cheap_scores(captured,plan['cheap'],agg)
                expected=evaluate(cheap,calls,cached,np.array(native['scores']),reference,plan)
                assert selected['selected']==expected['selected'],('Offline vs actual policy selection',selected,expected)
                assert selected['nfe']==expected['calls'],('NFE accounting',selected['nfe'],expected['calls'])
                comparison=dict(index=index,actual=selected['cheap_scores'],offline=cheap.tolist(),
                    max_abs_diff=float(np.max(np.abs(np.array(selected['cheap_scores'])-cheap))))
                actual32=np.asarray(selected['cheap_scores'],dtype=np.float32)
                offline32=np.asarray(cheap,dtype=np.float32)
                comparison['max_ulp']=int(np.max(np.abs(actual32.view(np.uint32).astype(np.int64)-
                    offline32.view(np.uint32).astype(np.int64))))
                write(out/'CHEAP_SCORE_AUDIT.json',comparison)
                # Different float32 CPU/GPU reduction orders can differ by 2 ULP.
                # Selection and NFE are still required to match exactly above.
                assert comparison['max_ulp']<=4 and comparison['max_abs_diff']<=4*np.finfo(np.float32).eps,comparison
            result=dict(index=index,block=block,episode=row['episode'],task=row['task'],physical_gpu=a.gpu,
                baseline=native,selected=selected,timings=timings,controls_passed=True,
                matched_native=selected['selected']==native['selected'],
                reference_choice=int(reference.argmax()),baseline_reference_match=native['selected']==int(reference.argmax()),
                selected_reference_match=selected['selected']==int(reference.argmax()),
                selected_reference_loss=float(reference.max()-reference[selected['selected']]),
                baseline_reference_loss=float(reference.max()-reference[native['selected']]))
            with path.open('a') as stream:
                stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
            done.add((index,block));elapsed=time.time()-started
            write(out/'STATE.json',dict(done=len(done),total=len(jobs),physical_gpu=a.gpu,updated=time.time(),
                elapsed_s=elapsed,eta_s=elapsed/max(len(done)-len(previous),1)*(len(jobs)-len(done))))
            print('CASE',index,block,len(done),'/',len(jobs),flush=True)
    assert done==set(jobs)
    write(out/'COMPLETE.json',dict(passed=True,cases=len(done),physical_gpu=a.gpu,finished=time.time()))


if __name__=='__main__':main()
