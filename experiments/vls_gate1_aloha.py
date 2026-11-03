"""Gate 1: mean-preserving interventions on native ALOHA value inference.

Only the initial Gaussian-state interventions support the primary distributional
test. Intermediate-state swaps are labeled stress diagnostics, not native draws.
"""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from ensemble_aloha import EnsembleStudy
from prepare_aloha import write

MODES=['value_permutation','auxiliary_swap','joint']
CONDITIONED=[0,6,7,8,9]


class GateStudy:
    def __init__(self,assets):
        self.study=EnsembleStudy(assets);self.model=self.study.planner;self.nfe=0
        assert not self.model.config.use_flowunipc_scheduler
        forward=self.model.net.forward
        def counted(*a,**kw):
            self.nfe+=1
            return forward(*a,**kw)
        self.model.net.forward=counted

    def readout(self,y):
        idx=torch.full((1,),-1,dtype=torch.int64,device=y.device)
        u=self.study.native.extract_value_from_latent_sequence(y,idx)
        value=(u+1)/2
        result=dict(u=float(u.item()),preclip=float(value.item()),value=float(value.clamp(0,1).item()),
                    coordinate_std=float(y[:,:,-1].std().item()))
        assert all(np.isfinite(x) for x in result.values())
        return result

    def capture(self,template,future,seed):
        original=self.model.sampler.forward;states=[];holder={};before=self.nfe
        def sampler(fn,x,*a,**kw):
            assert kw['num_steps']==5
            holder['fn']=fn
            def observed(noisy,sigma):
                clean=fn(noisy,sigma)
                states.append(dict(x=noisy.detach().clone(),sigma=sigma.detach().clone(),
                                   clean=clean.detach().clone(),readout=self.readout(clean)))
                return clean
            return original(observed,x,*a,**kw)
        self.model.sampler.forward=sampler
        try:
            value=self.study.native.get_value_prediction(self.study.cfg,self.model,copy.deepcopy(template['data_batch']),
                [future.clone()],seed=seed,randomize_seed=False,num_denoising_steps_value=5)['value_prediction']
        finally:self.model.sampler.forward=original
        assert len(states)==5 and self.nfe-before==5
        assert [float(s['sigma'][0]) for s in states]==[80.,42.29112243652344,20.972448348999023,9.618250846862793,4.]
        assert states[-1]['readout']['value']==value
        return dict(states=states,fn=holder['fn'],value=value)

    def replay(self,template,future,seed,x):
        batch=copy.deepcopy(template['data_batch']);batch['num_conditional_frames']=10
        batch['mask_current_state_action_for_value_prediction']=True
        before=self.nfe
        y=self.model.generate_samples_from_batch(batch,n_sample=1,num_steps=5,seed=seed,
            is_negative_prompt=False,use_variance_scale=False,skip_vae_encoding=True,
            previous_generated_latent=future.clone(),x_sigma_max=x.clone())
        assert self.nfe-before==5
        return y,self.readout(y)

    @staticmethod
    def change(x,donor,permutation,mode):
        z=x.clone()
        if mode in ['value_permutation','joint']:
            value=x[:,:,-1];z[:,:,-1]=value.reshape(-1)[permutation].reshape_as(value)
        if mode in ['auxiliary_swap','joint']:z[:,:,1:6]=donor[:,:,1:6]
        assert torch.equal(z[:,:,CONDITIONED],x[:,:,CONDITIONED])
        if mode=='auxiliary_swap':assert torch.equal(z[:,:,-1],x[:,:,-1])
        if mode=='value_permutation':assert torch.equal(z[:,:,:10],x[:,:,:10])
        assert abs(float(z[:,:,-1].double().mean())-float(x[:,:,-1].double().mean()))<1e-10
        return z

    def case(self,item,template,payload,source,candidate,member,out):
        started=time.time();before=self.nfe
        case_id=f"{item['index']:04d}_c{candidate}_f{member}"
        future=payload['future_paths'][candidate][member][[1,3,5][member]].cuda()
        seeds=[199+candidate+1000*k for k in range(8)]
        anchors=[self.capture(template,future,seed) for seed in seeds]
        for k,a in enumerate(anchors):
            expected=source['candidates'][candidate]['seed_blocks'][str(k)]['raw_values'][member*5+4]
            assert a['value']==expected,('Native value changed',case_id,k,a['value'],expected)
        fn=anchors[0]['fn'];instant=[];terminal=[];max_mean_drift=0.
        for block in [0,1]:
            permutations={d:torch.from_numpy(np.random.default_rng(84000+item['index']*1000+candidate*100+member*10+block+d*100000).permutation(12544)).cuda() for d in range(2,8)}
            for step,state in enumerate(anchors[block]['states']):
                x,sigma=state['x'],state['sigma'];base=state['readout']
                repeated=fn(x.clone(),sigma.clone())
                assert torch.equal(repeated,state['clean']),'Same-input repeat changed'
                masked=x.clone();masked[:,:,CONDITIONED]=anchors[2]['states'][step]['x'][:,:,CONDITIONED]
                assert torch.equal(fn(masked,sigma),state['clean']),'Conditioned-frame control changed'
                delta=float(sigma[0])/112.;shifted=[]
                for sign in [-1,1]:
                    z=x.clone();z[:,:,-1]+=sign*delta;shifted.append(self.readout(fn(z,sigma)))
                record=dict(anchor_block=block,step=step,sigma=float(sigma[0]),input_mean64=float(x[:,:,-1].double().mean()),
                            baseline=base,mean_shift_delta=delta,mean_shift_minus=shifted[0],mean_shift_plus=shifted[1],modes={})
                for mode in MODES:
                    values=[]
                    for donor in range(2,8):
                        z=self.change(x,anchors[donor]['states'][step]['x'],permutations[donor],mode)
                        max_mean_drift=max(max_mean_drift,abs(float(z[:,:,-1].double().mean())-record['input_mean64']))
                        values.append(dict(donor_block=donor,**self.readout(fn(z,sigma))))
                    record['modes'][mode]=values
                instant.append(record)
                write(out/'HEARTBEAT.json',dict(case_id=case_id,stage='instant',anchor=block,step=step,updated=time.time(),nfe=self.nfe))
            x=anchors[block]['states'][0]['x']
            y,repeated=self.replay(template,future,seeds[block],x)
            assert torch.equal(y,anchors[block]['states'][-1]['clean']),'Initial-noise override changed native output'
            masked=x.clone();masked[:,:,CONDITIONED]=anchors[2]['states'][0]['x'][:,:,CONDITIONED]
            masked_y,_=self.replay(template,future,seeds[block],masked)
            assert torch.equal(y,masked_y),'Terminal conditioned-frame control changed'
            record=dict(anchor_block=block,input_mean64=float(x[:,:,-1].double().mean()),baseline=repeated,modes={})
            for mode in MODES:
                values=[]
                for donor in range(2,8):
                    z=self.change(x,anchors[donor]['states'][0]['x'],permutations[donor],mode)
                    _,val=self.replay(template,future,seeds[block],z)
                    values.append(dict(donor_block=donor,**val))
                record['modes'][mode]=values
            terminal.append(record)
            write(out/'HEARTBEAT.json',dict(case_id=case_id,stage='terminal',anchor=block,updated=time.time(),nfe=self.nfe))
        assert self.nfe-before==460,(case_id,self.nfe-before)
        artifact=out/'states'/f'{case_id}.pt';artifact.parent.mkdir(exist_ok=True)
        saved=dict(case_id=case_id,seeds=seeds[:2],noisy_inputs=[[s['x'].cpu() for s in a['states']] for a in anchors[:2]],
                   clean_value_frames=[[s['clean'][:,:,-1].cpu() for s in a['states']] for a in anchors[:2]],
                   sigmas=[float(s['sigma'][0]) for s in anchors[0]['states']])
        tmp=artifact.with_suffix('.tmp');torch.save(saved,tmp);tmp.replace(artifact)
        return dict(case_id=case_id,index=item['index'],episode=item['episode'],frame=item['frame'],task=item['task'],
                    candidate=candidate,future_member=member,anchor_seeds=seeds,native_values=[a['value'] for a in anchors],
                    instant=instant,terminal=terminal,original_value_parity=8,controls_passed=True,max_mean_drift64=max_mean_drift,
                    nfe=self.nfe-before,row_wall_s=time.time()-started,artifact=artifact.name,artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();spec=json.loads(a.config.read_text());assets=json.loads(Path(spec['assets']).read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'CONFIG.json').exists():assert json.loads((out/'CONFIG.json').read_text())==spec
    write(out/'CONFIG.json',spec)
    source={}
    for file in Path(spec['source_run']).glob('full_part*/seed_values.jsonl'):
        for line in file.read_text().splitlines():
            r=json.loads(line);source[r['index']]=r
    ids=spec['smoke_indices'] if spec['smoke'] else spec['indices'];ids=[i for rank,i in enumerate(ids) if rank%4==spec['shard']]
    candidates=[0] if spec['smoke'] else spec['candidates'];members=[0] if spec['smoke'] else spec['future_members']
    expected={f'{i:04d}_c{c}_f{f}' for i in ids for c in candidates for f in members};path=out/'gate1.jsonl';previous=[]
    if path.exists():
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):raw=raw[:raw.rfind(b'\n')+1];path.write_bytes(raw)
        previous=[json.loads(x) for x in raw.splitlines()]
    done={r['case_id'] for r in previous};assert len(done)==len(previous) and done<=expected
    gate=GateStudy(assets);bank=torch.load(assets['observation_bank'],map_location='cpu',weights_only=False)
    write(out/'MODEL_READY.json',dict(pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),time=time.time()))
    start=time.time()
    with torch.inference_mode():
        for index in ids:
            todo=[(c,f) for c in candidates for f in members if f'{index:04d}_c{c}_f{f}' not in done]
            if not todo:continue
            item=bank[index];row=source[index]
            artifact=next(Path(spec['source_run']).glob('full_part*/tensors/'+row['artifact']))
            assert hashlib.sha256(artifact.read_bytes()).hexdigest()==row['artifact_sha256']
            payload=torch.load(artifact,map_location='cpu',weights_only=False)
            template=gate.study.action(item,195)
            assert hashlib.sha256(np.asarray(template['actions']).tobytes()).hexdigest()==row['candidates'][0]['action_sha256']
            for candidate,member in todo:
                result=gate.case(item,template,payload,row,candidate,member,out)
                with path.open('a') as stream:
                    stream.write(json.dumps(result,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
                done.add(result['case_id']);elapsed=time.time()-start
                write(out/'STATE.json',dict(done=len(done),total=len(expected),elapsed_s=elapsed,
                    eta_s=elapsed/max(len(done)-len(previous),1)*(len(expected)-len(done)),updated=time.time(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
                print('CASE',result['case_id'],len(done),'/',len(expected),round(elapsed,1),flush=True)
    assert done==expected
    write(out/'COMPLETE.json',dict(cases=len(done),elapsed_s=time.time()-start,
        config_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest(),
        peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))


if __name__=='__main__':main()
