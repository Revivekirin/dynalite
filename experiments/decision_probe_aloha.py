"""Fixed-future decision probes; physical GPUs 0/1 only, resumable job queue."""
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

ACTUAL = [1, 1, 3, 4, 5]


class ProbeStudy(EnsembleStudy):
    def __init__(self, assets):
        super().__init__(assets)
        self.nfe = 0
        original = self.planner.net.forward
        def counted(*a, **kw):
            self.nfe += 1
            return original(*a, **kw)
        self.planner.net.forward = counted

    def value(self, y):
        idx = torch.full((1,), -1, dtype=torch.int64, device=y.device)
        return ((self.native.extract_value_from_latent_sequence(y, idx)+1)/2).clamp(0, 1)

    def capture_score(self, template, futures, seed):
        original = self.planner.sampler.forward
        traces = []; initials = []; clean_last = []
        def sampler(fn, x, *a, **kw):
            values = []; initials.append(x.detach().clone())
            def observed(noisy, sigma):
                clean = fn(noisy, sigma); values.append(float(self.value(clean).item()))
                return clean
            y = original(observed, x, *a, **kw)
            traces.append(values); clean_last.append(y.detach().clone())
            return y
        self.planner.sampler.forward = sampler
        before = self.nfe
        try: raw = self.score(template, futures, seed)
        finally: self.planner.sampler.forward = original
        assert self.nfe-before == 42 and [len(v) for v in traces] == ACTUAL*3
        assert [float(v.item()) for v in raw] == [v[-1] for v in traces]
        return self.pack(raw), traces, initials, clean_last

    def draw(self, template, future, seed, steps, initial=None):
        batch = copy.deepcopy(template['data_batch'])
        batch['num_conditional_frames'] = 10
        batch['mask_current_state_action_for_value_prediction'] = True
        original = self.planner.sampler.forward; values = []
        def sampler(fn, x, *a, **kw):
            def observed(noisy, sigma):
                y = fn(noisy, sigma); values.append(float(self.value(y).item())); return y
            return original(observed, x, *a, **kw)
        self.planner.sampler.forward = sampler
        before = self.nfe
        kwargs = {} if initial is None else {'x_sigma_max':initial.clone()}
        try:
            y = self.planner.generate_samples_from_batch(batch, n_sample=1, num_steps=steps,
                seed=seed, is_negative_prompt=False, use_variance_scale=False, skip_vae_encoding=True,
                previous_generated_latent=future.clone(), **kwargs)
        finally: self.planner.sampler.forward = original
        assert self.nfe-before == ACTUAL[steps-1] == len(values)
        assert float(self.value(y).item()) == values[-1]
        return y, values

    def probe(self, item, payload, source, block, seed_mode, out):
        started = time.time(); before = self.nfe; candidates = []; parity = 0
        for c in range(8):
            template = self.action(item, 195+c)
            digest = hashlib.sha256(np.asarray(template['actions']).tobytes()).hexdigest()
            assert digest == source['candidates'][c]['action_sha256']
            futures = [payload['future_paths'][c][j][n].cuda() for j,n in enumerate([1,3,5])]
            seed = 195 + block*1000 + (c if seed_mode == 'independent' else 0)
            packed, traces, initials, finals = self.capture_score(template, futures, seed)
            if block < 8 and (seed_mode == 'independent' or c == 0):
                assert packed == source['candidates'][c]['seed_blocks'][str(block)]
                parity += 15
            if c == 0:
                y, _ = self.draw(template, futures[0], seed+2, 3, initials[2])
                assert torch.equal(y, finals[2])
                masked = initials[2].clone(); masked[:,:,[0,6,7,8,9]] = 0
                y, _ = self.draw(template, futures[0], seed+2, 3, masked)
                assert torch.equal(y, finals[2])
            negative = {}; iid = {}
            for j, future in enumerate(futures):
                for d in [0,2,4]:
                    key = str(j*5+d)
                    _, negative[key] = self.draw(template, future, seed+d, d+1, -initials[j*5+d])
                    _, iid[key] = self.draw(template, future, seed+d+200000, d+1)
            candidates.append(dict(candidate=c, action_sha256=digest, full=packed,
                plus=traces, negative=negative, iid=iid))
            write(out/'HEARTBEAT.json',dict(index=item['index'],block=block,seed_mode=seed_mode,
                candidate=c,updated=time.time(),nfe=self.nfe))
        assert self.nfe-before == 774, self.nfe-before
        return dict(index=item['index'],episode=item['episode'],task=item['task'],frame=item['frame'],
            block=block,seed_mode=seed_mode,candidates=candidates,controls_passed=True,
            exact_control_pairs=2,native_value_parity=parity,nfe=self.nfe-before,
            physical_gpu=int(os.environ['CUDA_VISIBLE_DEVICES']),row_wall_s=time.time()-started)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gpu',type=int,choices=[0,1],required=True);a=p.parse_args();root=a.root.resolve()
    assert os.environ.get('CUDA_VISIBLE_DEVICES') == str(a.gpu)
    spec=json.loads((root/'SCOUT_CONTRACT.json').read_text());assert spec['allowed_physical_gpus']==[0,1]
    for name,digest in spec['source_sha256'].items():
        assert hashlib.sha256((Path(__file__).parent.parent/name).read_bytes()).hexdigest()==digest
    out=root/f'gpu{a.gpu}';out.mkdir(exist_ok=True)
    assets=json.loads(Path(spec['assets']).read_text());study=ProbeStudy(assets)
    bank=torch.load(assets['observation_bank'],map_location='cpu',weights_only=False)
    source={}
    for path in Path(spec['source_run']).glob('full_part*/seed_values.jsonl'):
        for line in path.read_text().splitlines():
            row=json.loads(line);source[row['index']]=(row,path.parent/'tensors'/row['artifact'])
    write(out/'MODEL_READY.json',dict(pid=os.getpid(),physical_gpu=a.gpu,updated=time.time()))
    started=time.time();done=0
    with torch.inference_mode():
        for job in spec['jobs']:
            if job['lane'] != a.gpu:continue
            if time.time() >= spec['selection_not_before']:break
            name=f"{job['index']:04d}_{job['seed_mode']}_b{job['block']:02d}.json"
            target=root/'probes'/name
            if target.exists():continue
            row,path=source[job['index']]
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row['artifact_sha256']
            payload=torch.load(path,map_location='cpu',weights_only=False)
            result=study.probe(bank[job['index']],payload,row,job['block'],job['seed_mode'],out)
            write(target,result);done+=1
            write(out/'STATE.json',dict(done=done,last_job=name,updated=time.time(),
                physical_gpu=a.gpu,elapsed_s=time.time()-started,deadline=spec['selection_not_before']))
            print('PROBE',name,'done',done,'wall',round(result['row_wall_s'],1),flush=True)
    write(out/'COMPLETE.json',dict(done=done,finished=time.time(),physical_gpu=a.gpu))


if __name__=='__main__':main()
