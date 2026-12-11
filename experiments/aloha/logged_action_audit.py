"""Compare forecasts to recorded next proprioception after changing only the encoding of the logged command."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import h5py
import numpy as np
from decision_audit import seed
from exact_action_audit import exact_swap
from future_slots import DATA_REV, asset_manifest, episode_panel, read_observation
from kinematic_slots import condition_on_chunk, normalized_proprio, tile_means


def run(study,item,data,case):
    from cosmos_policy.models.policy_text2world_model import replace_latent_with_action_chunk
    with h5py.File(data/item['episode']) as h:
        frame=item['frame']
        q=h['observations/qpos'][frame+50]
        a=h['action'][frame:frame+50]
    acts=[study.action(item,195+i) for i in range(8)]
    logged=condition_on_chunk(study,acts[0],a)
    base=logged['generated_latent']
    idx=5
    ix=study.torch.tensor([idx],device=base.device)
    def decode(z):return study.native.extract_action_chunk_from_latent_sequence(z,action_shape=(50,14),action_indices=ix)
    normalized=normalized_proprio(study,q,base.device).cpu().numpy().reshape(14)
    actual=study.native.unnormalize_actions(decode(base).cpu().numpy(),study.stats)[0]
    quality=[]
    frames=[base]
    for action in acts:
        z=action['generated_latent']
        tile=replace_latent_with_action_chunk(z.clone(),decode(z),ix)
        diff=z[:,:,idx].double()-tile[:,:,idx].double()
        w,*metrics=exact_swap(base,diff,decode,idx)
        quality.append(metrics)
        frames.append(w)
    out=np.empty((9,2,2,14))
    for i,z in enumerate(frames):
        for k in (1,2):
            late,trace=study.future({**logged,'generated_latent':z},seed(case,0,k)+2,5,capture=True)
            for l,s in enumerate([trace['samples'][0],late]):
                out[i,k-1,l]=tile_means(s,6).cpu().numpy().reshape(14)
    return dict(predicted=out,target=normalized,quality=np.array(quality),logged_quantization_abs_max=np.abs(a-actual).max())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('vendor','historical','out'):p.add_argument('--'+flag,type=Path,required=True)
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
    for case in [4*t+n for t in range(5) for n in (0,1)]:
        item=read_observation(panel[case],data)
        dest=out/f'logged{case:02}.npz'
        meta={k:item[k] for k in ('episode','position','frame','task')}
        meta.update(code=code,case=case)
        if dest.exists():
            with np.load(dest) as prev:assert meta==json.loads(str(prev['meta']))
            continue
        results=run(study,item,data,case)
        tmp=dest.with_suffix('.part.npz')
        np.savez_compressed(tmp,meta=json.dumps(meta),**results)
        tmp.replace(dest)
        print('SAVED',case,flush=True)

if __name__=='__main__':main()
