"""Rank commands holding a residual from an out-of-pool action fixed across candidates."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from decision_audit import seed
from exact_action_audit import exact_swap
from future_slots import DATA_REV, asset_manifest, clean_paths, episode_panel, read_observation


def run(study,item,case):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    acts=[study.action(item,195+i) for i in range(8)]
    donor_seeds=[20000+case*100+j for j in range(3)]
    donors=[study.action(item,i)['generated_latent'] for i in donor_seeds]
    idx=5
    ix=study.torch.tensor([idx],device=donors[0].device)
    def decode(z):return study.native.extract_action_chunk_from_latent_sequence(z,action_shape=(50,14),action_indices=ix)
    def rest(z):
        c=replace_latent_with_action_chunk(z.clone(),decode(z),ix)
        return z[:,:,idx].double()-c[:,:,idx].double()
    scores=np.empty((3,8))
    qualities=np.empty((3,8,3))
    for j,donor in enumerate(donors):
        r=rest(donor)
        for i,a in enumerate(acts):
            z=a['generated_latent']
            w,*q=exact_swap(z,r-rest(z),decode,idx)
            qualities[j,i]=q
            decoded=study.native.unnormalize_actions(decode(w).cpu().numpy(),study.stats)[0]
            assert decoded.tobytes()==np.asarray(a['actions']).tobytes()
            _,_,late,_=clean_paths(study,{**a,'generated_latent':w},seed(case,0,12+j))
            scores[j,i]=study.aggregate(study.score(a,late,seed(case,1,12+j)))
    return dict(scores=scores,quality=qualities,donor_seeds=donor_seeds,actions=np.array([a['actions'] for a in acts]))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('vendor','historical','out'):
        p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--cases',type=int,nargs='+',required=True)
    args=p.parse_args()
    cache=Path.home()/'.cache/huggingface/hub'
    data=cache/'datasets--nvidia--ALOHA-Cosmos-Policy'/'snapshots'/DATA_REV
    out=args.out.resolve()
    assets=asset_manifest(args.vendor.resolve(),cache)
    panel=episode_panel(data,'pilot')
    code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    sys.path.insert(0,str(args.historical.resolve()))
    from ensemble_aloha import EnsembleStudy
    import cv2
    cv2.setNumThreads(1)
    study=EnsembleStudy(assets)
    for case in args.cases:
        assert case in [4*t+n for t in range(5) for n in (0,1)]
        item=read_observation(panel[case],data)
        dest=out/f'donor{case:02}.npz'
        meta={k:item[k] for k in ('episode','position','frame','task')}
        meta.update(case=case,code=code)
        if dest.exists():
            with np.load(dest) as prev:assert meta==json.loads(str(prev['meta']))
            continue
        results=run(study,item,case)
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,meta=json.dumps(meta),**results)
        tmp.replace(dest)
        print('SAVED',case,flush=True)

if __name__=='__main__':main()
