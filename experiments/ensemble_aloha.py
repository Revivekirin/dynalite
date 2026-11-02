"""Official ALOHA best-of-8 ensemble, stability controls, and matched prefixes.

Native future budgets are [1, 3, 5]; each future has value budgets [1..5].
Prefix caps stop inside each original schedule, never replace that schedule.
The original get_value_prediction and majority_mean are used without edits.
"""
import argparse
import contextlib
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

from prepare_aloha import write


class PrefixExit(Exception):
    def __init__(self, sample):
        self.sample = sample


class EnsembleStudy:
    def __init__(self, assets):
        # Match deploy --deterministic True, including seeded VAE encoding.
        os.environ['DETERMINISTIC']='True'
        vendor=Path(assets['vendor'])
        sys.path.insert(0,str(vendor))
        os.chdir(vendor)
        import numpy as np
        import torch
        from cosmos_policy.experiments.robot import cosmos_utils as native
        from cosmos_policy.constants import ACTION_DIM
        from cosmos_policy.utils.utils import set_seed_everywhere
        assert ACTION_DIM==14
        self.np,self.torch,self.native=np,torch,native
        torch.set_num_threads(4)
        set_seed_everywhere(195)
        self.cfg=SimpleNamespace(
            suite='aloha',config='cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__inference_only',
            planning_model_config_name='cosmos_predict2_2b_480p_aloha_185_demos_4_tasks_mixture_foldshirt15_candiesinbowl45_candyinbag45_eggplantchickenonplate80__resumeFrom50K_648_rollouts_Vsprime_value_func__inference_only',
            ckpt_path=assets['base']['checkpoint'],planning_model_ckpt_path=assets['planner']['checkpoint'],
            config_file='cosmos_policy/config/config.py',use_proprio=True,normalize_proprio=True,
            use_wrist_image=True,num_wrist_images=2,use_third_person_image=True,num_third_person_images=1,
            unnormalize_actions=True,use_jpeg_compression=False,trained_with_image_aug=True,
            flip_images=False,use_variance_scale=False,chunk_size=50,num_open_loop_steps=50,
            mask_current_state_action_for_value_prediction=True,value_ensemble_aggregation_scheme='majority_mean')
        self.base,_=native.get_model(self.cfg)
        self.planner,_=native.get_planning_model(self.cfg)
        self.stats=native.load_dataset_stats(assets['base']['statistics'])
        native.init_t5_text_embeddings_cache(assets['base']['embeddings'])
        assert self.base.config.state_t==self.planner.config.state_t==11
        assert self.planner.config.min_num_conditional_frames==5

    def timed(self,fn):
        self.torch.cuda.synchronize();start=time.perf_counter()
        result=fn()
        self.torch.cuda.synchronize()
        return result,time.perf_counter()-start

    def action(self,item,seed):
        r=self.native.get_action(self.cfg,self.base,self.stats,item['observation'],item['instruction'],
            seed=seed,randomize_seed=False,num_denoising_steps_action=10,
            generate_future_state_and_value_in_parallel=False)
        a=self.np.asarray(r['actions'])
        assert a.shape==(50,14) and self.np.isfinite(a).all()
        return r

    @contextlib.contextmanager
    def trace(self,steps,cap=None,capture=False):
        original=self.planner.sampler.forward
        info=dict(calls=0,sigmas=[],samples=[])
        def forward(fn,x,*args,**kwargs):
            assert kwargs['num_steps']==steps
            if capture:
                info['initial_noise_sha256']=hashlib.sha256(x.detach().cpu().numpy().tobytes()).hexdigest()
            def observed(noisy,sigma):
                clean=fn(noisy,sigma)
                info['calls']+=1
                info['sigmas'].append(float(sigma.flatten()[0]))
                if capture:info['samples'].append(clean.detach().to(x.dtype).clone())
                if cap is not None and info['calls']==min(cap,steps):
                    raise PrefixExit(clean.to(x.dtype))
                return clean
            try:return original(observed,x,*args,**kwargs)
            except PrefixExit as result:return result.sample
        self.planner.sampler.forward=forward
        try:yield info
        finally:self.planner.sampler.forward=original

    def future(self,result,seed,steps,cap=None,capture=False):
        batch=copy.deepcopy(result['data_batch'])
        batch['num_conditional_frames']=6
        with self.torch.inference_mode(),self.trace(steps,cap,capture) as info:
            sample=self.planner.generate_samples_from_batch(batch,n_sample=1,num_steps=steps,seed=seed,
                is_negative_prompt=False,use_variance_scale=False,skip_vae_encoding=True,
                previous_generated_latent=result['generated_latent'].clone())
        assert info['calls']==min(steps,cap or steps)
        if capture:assert self.torch.equal(sample,info['samples'][-1])
        return sample,info

    def official_futures(self,result,seed):
        keys=['future_proprio_latent_idx','future_wrist_image_latent_idx','future_wrist_image2_latent_idx','future_image_latent_idx','future_image2_latent_idx']
        r=self.native.get_future_state_prediction(self.cfg,self.planner,copy.deepcopy(result['data_batch']),
            result['generated_latent'].clone(),result['orig_clean_latent_frames'].clone(),
            **{k:result['latent_indices'][k] for k in keys},seed=seed,randomize_seed=False,
            num_denoising_steps_future_state=5,use_ensemble_future_state_predictions=True,
            num_future_state_predictions_in_ensemble=3,future_state_ensemble_aggregation_scheme='average')
        return r['future_state_samples_list']

    def score(self,result,samples,seed):
        original=self.planner.generate_samples_from_batch
        raw=[];calls=[]
        def observed(*args,**kwargs):
            generated=original(*args,**kwargs)
            indices=self.torch.full((1,),-1,dtype=self.torch.int64,device=generated.device)
            val=self.native.extract_value_from_latent_sequence(generated,indices)
            raw.append(((val+1)/2).clamp(0,1).detach().clone())
            calls.append((int(kwargs['seed']),int(kwargs['num_steps'])))
            return generated
        self.planner.generate_samples_from_batch=observed
        try:
            predicted=self.native.get_value_prediction(self.cfg,self.planner,copy.deepcopy(result['data_batch']),
                [x.clone() for x in samples],seed=seed,randomize_seed=False,num_denoising_steps_value=5,
                use_ensemble_value_predictions=True,num_value_predictions_in_ensemble=5)['value_prediction']
        finally:self.planner.generate_samples_from_batch=original
        assert calls==[(seed+i,i+1) for _ in samples for i in range(5)],calls
        assert len(raw)==len(samples)*5
        assert self.aggregate(raw)==float(predicted)
        assert self.np.isfinite([x.item() for x in raw]).all()
        return raw

    def aggregate(self,raw):
        return float(self.native.aggregate_value_predictions(raw,'majority_mean')[0].item())

    def pack(self,raw):
        assert len(raw)==15
        return dict(score=self.aggregate(raw),raw_values=[float(v.item()) for v in raw],
                    success_votes=sum(float(v.item())>0.05 for v in raw))

    def replay(self,item,cap=None,official=False):
        scores=[];hashes=[]
        for i in range(8):
            result=self.action(item,195+i)
            hashes.append(hashlib.sha256(self.np.asarray(result['actions']).tobytes()).hexdigest())
            if official:samples=self.official_futures(result,195+i)
            else:samples=[self.future(result,195+i+j,n,cap=cap)[0] for j,n in enumerate([1,3,5])]
            scores.append(self.aggregate(self.score(result,samples,195+i)))
        return dict(scores=scores,selected=int(self.np.argmax(scores)),action_sha256=hashes)

    def observation(self,item,spec):
        records=[];validation=[];action_times=[];hashes=[]
        panel=spec['smoke'] or item['index'] in spec['control_indices']
        row_start=time.time()
        for i in range(8):
            result,elapsed=self.timed(lambda:self.action(item,195+i))
            action_times.append(elapsed)
            digest=hashlib.sha256(self.np.asarray(result['actions']).tobytes()).hexdigest();hashes.append(digest)
            samples=[];traces=[]
            for j,steps in enumerate([1,3,5]):
                sample,trace=self.future(result,195+i+j,steps,capture=True)
                samples.append(sample);traces.append(trace)
                assert all(self.torch.equal(x[:,:,:6],sample[:,:,:6]) for x in trace['samples'])
            raw=self.score(result,samples,195+i)
            candidate=dict(candidate=i,action_seed=195+i,action_sha256=digest,
                futures=[dict(seed=195+i+j,steps=n,calls=traces[j]['calls'],sigmas=traces[j]['sigmas'],
                         initial_noise_sha256=traces[j]['initial_noise_sha256']) for j,n in enumerate([1,3,5])],
                conditions=dict(full=self.pack(raw)))
            candidate['conditions']['value_shift']=self.pack(self.score(result,samples,1195+i))
            for cap in [1,3]:
                cap_raw=[]
                for j,n in enumerate([1,3,5]):
                    if n<=cap:cap_raw.extend(raw[j*5:(j+1)*5])
                    else:cap_raw.extend(self.score(result,[traces[j]['samples'][cap-1]],195+i))
                candidate['conditions'][f'cap{cap}']=self.pack(cap_raw)
            if panel:
                common=raw if i==0 else self.score(result,samples,195)
                candidate['conditions']['common_value_seed']=self.pack(common)
                rotated_seed=195+(i+1)%8
                candidate['conditions']['rotated_value_seed']=self.pack(self.score(result,samples,rotated_seed))
                other=[self.future(result,10195+i+j,n)[0] for j,n in enumerate([1,3,5])]
                candidate['conditions']['future_shift']=self.pack(self.score(result,other,195+i))
            if spec['smoke'] and i==0:
                official=self.official_futures(result,195+i)
                assert all(self.torch.equal(a,b) for a,b in zip(samples,official)),'Native ensemble future mismatch'
                native_raw=self.score(result,official,195+i)
                assert all(self.torch.equal(a,b) for a,b in zip(raw,native_raw)),'Native value repeat mismatch'
                prefix_checks=0
                for j,n in enumerate([1,3,5]):
                    for cap in [1,3]:
                        actual,_=self.future(result,195+i+j,n,cap=cap)
                        assert self.torch.equal(actual,traces[j]['samples'][min(cap,n)-1]),'Prefix output mismatch'
                        prefix_checks+=1
                validation.append(dict(candidate=i,native_future_exact=3,native_value_exact=15,prefix_exact=prefix_checks))
            records.append(candidate)
            del samples,traces
        replay={}
        if spec['smoke'] or item['index'] in spec['profile_indices']:
            modes=self.np.random.default_rng(8100+item['index']).permutation(['official','full','cap1','cap3']).tolist()
            for mode in modes:
                cap=int(mode[3:]) if mode.startswith('cap') else None
                result,elapsed=self.timed(lambda:self.replay(item,cap=cap,official=mode=='official'))
                ref_mode='full' if mode=='official' else mode
                expected=[c['conditions'][ref_mode]['score'] for c in records]
                assert result['action_sha256']==hashes and result['scores']==expected,'E2E replay parity failed'
                replay[mode]=dict(e2e_s=elapsed,**result)
        return dict(index=item['index'],episode=item['episode'],frame=item['frame'],task=item['task'],split=item['split'],
            candidates=records,action_s=action_times,validation=validation,replay=replay,row_wall_s=time.time()-row_start)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--config',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args();spec=json.loads(args.config.read_text());assets=json.loads(Path(spec['assets']).read_text())
    out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'CONFIG.json').exists():assert json.loads((out/'CONFIG.json').read_text())==spec
    write(out/'CONFIG.json',spec)
    study=EnsembleStudy(assets)
    write(out/'MODEL_READY.json',dict(pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),time=time.time()))
    bank=study.torch.load(assets['smoke_bank'] if spec['smoke'] else assets['observation_bank'],map_location='cpu',weights_only=False)
    items=[r for r in bank if r['index']%4==spec['shard']]
    expected={r['index'] for r in items};previous=[]
    path=out/'ensemble.jsonl'
    if path.exists():
        content=path.read_bytes()
        if content and not content.endswith(b'\n'):
            content=content[:content.rfind(b'\n')+1];path.write_bytes(content)
        previous=[json.loads(x) for x in content.splitlines()]
    done={r['index'] for r in previous};assert len(done)==len(previous) and done<=expected
    warm=study.torch.load(assets['smoke_bank'],map_location='cpu',weights_only=False)[0]
    a=study.action(warm,195);samples=[study.future(a,195+j,n)[0] for j,n in enumerate([1,3,5])]
    study.score(a,samples,195);del a,samples
    start=time.time()
    for item in items:
        if item['index'] in done:continue
        row=study.observation(item,spec)
        with path.open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
        done.add(item['index']);elapsed=time.time()-start
        write(out/'STATE.json',dict(done=len(done),total=len(expected),elapsed_s=elapsed,
            eta_s=elapsed/max(len(done)-len(previous),1)*(len(expected)-len(done)),updated=time.time(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
        print('ROW',item['index'],len(done),'/',len(expected),round(elapsed,1),flush=True)
    assert done==expected
    write(out/'COMPLETE.json',dict(observations=len(done),elapsed_s=time.time()-start,
        config_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest(),
        gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),peak_allocated_gb=study.torch.cuda.max_memory_allocated()/1e9))


if __name__=='__main__':
    main()
