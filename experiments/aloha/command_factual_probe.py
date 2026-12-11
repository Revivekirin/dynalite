"""Does amplifying the command contrast also help match observed outcomes?

For each neighboring pair, extrapolate around the pair midpoint using
the scale of the generated candidate bank at that observation. Same mean
background, unaltered originals always define the factual pair. One-step
forecast, proprioception and camera errors. This evaluates *forecast*
discrimination, not the value-head ranking or unexecuted outcomes.
"""
import numpy as np
from command_logged import recorded,pixel_loss
from command_grid import inputs,seeds
from command_encoding import replace
from command_probe import bank,scale_action
from kinematic_slots import condition_on_chunk,tile_means

def run(study,item,job,config,data,progress):
    base=job[4]
    t=study.torch
    states,chunks,target,q0,images=recorded(study,item,data)
    min_=np.asarray(study.stats['proprio_min'])
    scale=np.asarray(study.stats['proprio_max'])-min_
    pred=np.empty((2,2,3,2,2,14)) # lag, obs, method, cmd, rep, joint
    pixel=np.empty((2,2,3,2,3,3))
    radii=np.empty((2,2))
    exceeds=np.empty((2,2,2))
    spreads=np.empty((2,2))
    for k,state in enumerate(states):
        acts,zs,decode,canonical,cans,res=inputs(study,state,base)
        mean=t.stack(res).mean(0)
        _,d,r=bank(study,acts,['raw'])
        for h in (0,1):
            if k not in (0,h+1):continue
            l=int(k!=0)
            others=[k,h+1-k] # always factual first
            xs=[];slots=[]
            for j in others:
                a=condition_on_chunk(study,acts[0],chunks[j])
                y=decode(a['generated_latent'])
                a['actions']=study.native.unnormalize_actions(y.cpu().numpy(),study.stats)[0]
                xs.append(replace(study,a,y,mean,decode)[0])
                slots.append(canonical(a['generated_latent'])[:,:,5])
            pair=t.stack(slots)
            diff=pair-pair.mean(0)
            spreads[h,l]=float(diff.square().mean().sqrt()/d.square().mean().sqrt())
            radii[h,l]=r
            for method,batch in enumerate((xs,scale_action(xs,diff,r))):
                exceeds[h,l,method]=np.mean([float((decode(a['generated_latent']).abs()>1).float().mean()) for a in batch])
                qs=[];frames=[]
                for j,a in enumerate(batch):
                    q=[]
                    for b in (0,1):
                        f=study.future(a,seeds(base,20+b)[0],1)[0]
                        q.append(tile_means(f,6).detach().cpu().numpy().reshape(14))
                        if b==0:
                            with t.inference_mode():
                                px=study.native.get_future_images_from_generated_samples(study.planner,f.clone(),study.cfg,
                                      a['orig_clean_latent_frames'],[0,1,5,6],7,8,9,-1)
                            frames.append(np.stack([px[z][0] for z in ('future_wrist_image','future_wrist_image2','future_image')]))
                    qs.append(q)
                q=min_+(np.array(qs)+1)*scale/2
                f=np.asarray(frames,dtype=float)
                pred[h,l,method]=q
                pixel[h,l,method]=pixel_loss(f,*images[k])
                def shrink(x):return x.mean(0)+(x-x.mean(0))/r
                if method:
                    pred[h,l,2]=shrink(q)
                    pixel[h,l,2]=pixel_loss(shrink(f),*images[k])
            progress(stage='factual contrast',lag=h,obs=k)
    return dict(pred=pred,pixel=pixel,scale=scale,target=target,radii=radii,exceeds=exceeds,spreads=spreads)
