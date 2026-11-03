"""Fixed actions/futures, eight independent value-noise blocks, saved tensors."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import torch
from ensemble_aloha import EnsembleStudy
from prepare_aloha import write


def save_tensor(path,data):
    tmp=path.with_suffix('.tmp');torch.save(data,tmp);tmp.replace(path)


def observation(study,item,spec,out,reference):
    start=time.time();actions=[];paths=[];records=[];validation=[]
    for i in range(8):
        result=study.action(item,195+i);action=np.asarray(result['actions'])
        digest=hashlib.sha256(action.tobytes()).hexdigest();actions.append(torch.from_numpy(action.copy()))
        futures=[];saved_paths=[];metadata=[]
        for j,n in enumerate([1,3,5]):
            sample,trace=study.future(result,195+i+j,n,capture=True)
            assert all(torch.equal(x[:,:,:6],sample[:,:,:6]) for x in trace['samples'])
            futures.append(sample)
            positions=sorted({0,min(2,n-1),n-1})
            saved_paths.append({p+1:trace['samples'][p].detach().cpu() for p in positions})
            metadata.append(dict(seed=195+i+j,steps=n,calls=trace['calls'],sigmas=trace['sigmas'],
                                 initial_noise_sha256=trace['initial_noise_sha256']))
        if reference is not None:
            old=reference['candidates'][i]
            assert digest==old['action_sha256'],'Original action changed'
            assert metadata==old['futures'],'Original future path changed'
        order=np.random.default_rng(32000+item['index']*8+i).permutation(8).tolist()
        values={}
        for block in order:
            raw=study.score(result,futures,195+i+spec['seed_offsets'][block])
            packed=study.pack(raw);values[str(block)]=packed
            if reference is not None and block in [0,1]:
                key='full' if block==0 else 'value_shift'
                assert packed==reference['candidates'][i]['conditions'][key],'Original value predictions changed'
        values={str(k):values[str(k)] for k in range(8)}
        if spec['smoke'] and i==0:
            native=study.official_futures(result,195+i)
            assert len(native)==3 and all(torch.equal(x,y) for x,y in zip(native,futures))
            roundtrip=[p[n].to(futures[j].device) for j,(p,n) in enumerate(zip(saved_paths,[1,3,5]))]
            assert all(torch.equal(x,y) for x,y in zip(roundtrip,futures))
            repeat=study.pack(study.score(result,roundtrip,195+i))
            assert repeat==values['0'],'Saved latent roundtrip/repeated value mismatch'
            replay=study.action(item,195+i)
            assert hashlib.sha256(np.asarray(replay['actions']).tobytes()).hexdigest()==digest
            validation.append(dict(native_futures=3,roundtrip_futures=3,repeated_values=15,repeated_actions=1))
        records.append(dict(candidate=i,action_seed=195+i,action_sha256=digest,futures=metadata,seed_blocks=values))
        paths.append(saved_paths)
        write(out/'HEARTBEAT.json',dict(index=item['index'],candidate_done=i+1,candidates=8,updated=time.time()))
    artifact=out/'tensors'/f"observation_{item['index']:04d}.pt";artifact.parent.mkdir(exist_ok=True)
    payload=dict(index=item['index'],episode=item['episode'],frame=item['frame'],instruction=item['instruction'],
                 actions=torch.stack(actions),future_paths=paths,action_scale=study.stats['actions_std'])
    save_tensor(artifact,payload)
    # Verify serialization now; keep the exact actions/futures for later analysis.
    loaded=torch.load(artifact,map_location='cpu',weights_only=False)
    assert torch.equal(loaded['actions'],payload['actions'])
    for i in range(8):
        for j in range(3):
            for k,x in paths[i][j].items():assert torch.equal(x,loaded['future_paths'][i][j][k])
    action_array=payload['actions'].numpy()
    scale=np.maximum(np.asarray(study.stats['actions_std']),1e-6)
    pairwise=np.sqrt(np.mean(((action_array[:,None]-action_array[None,:])/scale)**2,axis=(-2,-1)))
    return dict(index=item['index'],episode=item['episode'],frame=item['frame'],task=item['task'],split=item['split'],
                candidates=records,validation=validation,artifact=artifact.name,artifact_sha256=hashlib.sha256(artifact.read_bytes()).hexdigest(),
                action_pairwise_normalized_rms=pairwise.tolist(),original_parity=reference is not None,row_wall_s=time.time()-start)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();spec=json.loads(a.config.read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'CONFIG.json').exists():assert json.loads((out/'CONFIG.json').read_text())==spec
    write(out/'CONFIG.json',spec)
    assets=json.loads(Path(spec['assets']).read_text());study=EnsembleStudy(assets)
    write(out/'MODEL_READY.json',dict(pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),time=time.time()))
    bank=torch.load(assets['smoke_bank'] if spec['smoke'] else assets['observation_bank'],map_location='cpu',weights_only=False)
    ids=list(range(len(bank))) if spec['smoke'] else spec['indices']
    items=[bank[index] for rank,index in enumerate(ids) if rank%4==spec['shard']]
    reference={}
    if not spec['smoke']:
        for path in Path(spec['reference_run']).glob('full_part*/ensemble.jsonl'):
            for line in path.read_text().splitlines():
                r=json.loads(line);reference[r['index']]=r
    target={r['index'] for r in items};path=out/'seed_values.jsonl';previous=[]
    if path.exists():
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):
            raw=raw[:raw.rfind(b'\n')+1];path.write_bytes(raw)
        previous=[json.loads(x) for x in raw.splitlines()]
    done={r['index'] for r in previous};assert len(done)==len(previous) and done<=target
    warm=torch.load(assets['smoke_bank'],map_location='cpu',weights_only=False)[0]
    r=study.action(warm,195);f=[study.future(r,195+j,n)[0] for j,n in enumerate([1,3,5])]
    study.score(r,f,195);del r,f
    start=time.time()
    for item in items:
        if item['index'] in done:continue
        row=observation(study,item,spec,out,reference.get(item['index']))
        with path.open('a') as stream:
            stream.write(json.dumps(row,allow_nan=False)+'\n');stream.flush();os.fsync(stream.fileno())
        done.add(item['index']);elapsed=time.time()-start
        write(out/'STATE.json',dict(done=len(done),total=len(target),elapsed_s=elapsed,
              eta_s=elapsed/max(len(done)-len(previous),1)*(len(target)-len(done)),updated=time.time(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
        print('ROW',item['index'],len(done),'/',len(target),round(elapsed,1),flush=True)
    assert done==target
    write(out/'COMPLETE.json',dict(observations=len(done),elapsed_s=time.time()-start,
         config_sha256=hashlib.sha256(json.dumps(spec,sort_keys=True).encode()).hexdigest(),
         gpu=os.environ.get('CUDA_VISIBLE_DEVICES'),peak_allocated_gb=torch.cuda.max_memory_allocated()/1e9))


if __name__=='__main__':main()
