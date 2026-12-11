"""Offline command matching on two neighboring *recorded* transitions.

For each observation we know only the factual outcome. We ask whether it is
better matched by a forecast conditioned on its own recorded command or a
neighboring recorded command. Both commands appear as the factual one in turn.
This cannot measure how the alternate command would actually have played out.
"""
import cv2
import h5py
import numpy as np
from command_grid import inputs,seeds
from command_encoding import replace
from future_slots import clean_paths
from kinematic_slots import condition_on_chunk,tile_means

OFFSETS=(0,1,8)
CELLS=((0,0),(0,1),(0,2),(1,0),(1,1),(2,0),(2,2))
TYPES=('canonical','mean','source0','source1')
CAMERAS=['left_wrist_image','right_wrist_image','primary_image']
VIDEO=['cam_left_wrist','cam_right_wrist','cam_high']


def recorded(study,item,data):
    path=data/item['episode']
    with h5py.File(path) as h:
        frames=[item['frame']+off for off in OFFSETS]
        targets=[f+50 for f in frames]
        q=h['observations/qpos']
        state=[q[k].astype(np.float32) for k in frames]
        final=np.asarray([q[k] for k in targets])
        chunks=np.asarray([h['action'][k:k+50] for k in frames])
        assert chunks.shape==(3,50,14)
        n=len(q)
    imgs={t:[] for t in frames+targets}
    for name in VIDEO:
        cap=cv2.VideoCapture(str(path.with_name(path.stem+'_'+name+'.mp4')))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n
        # Decode the entire short interval sequentially to disambiguate near neighbors.
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES,frames[0])
            for k in range(frames[0],targets[-1]+1):
                ok,bgr=cap.read()
                assert ok
                if k in imgs:imgs[k].append(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        finally:cap.release()
    states=[]
    images=[]
    for j,f in enumerate(frames):
        obs=dict(zip(CAMERAS,imgs[f]))
        obs['proprio']=state[j]
        states.append({**item,'observation':obs,'frame':f})
        images.append(np.stack([study.native.prepare_images_for_model(imgs[t],study.cfg) for t in (f,f+50)]))
    assert all(np.array_equal(states[0]['observation'][k],v) for k,v in item['observation'].items())
    return states,chunks,final,np.asarray(state),np.stack(images)


def images_of(study,act,early,late):
    def decode(x):
        with study.torch.inference_mode():
            preds=study.native.get_future_images_from_generated_samples(
                study.planner,x.clone(),study.cfg,act['orig_clean_latent_frames'],[0,1,5,6],7,8,9,-1)
        return np.stack([preds[k][0] for k in ('future_wrist_image','future_wrist_image2','future_image')])
    f=[decode(x) for x in early]
    h=[f[0]]+[decode(x) for x in late[1:]]
    return np.stack([f[0],np.rint(np.mean(f,axis=0)).astype('u1'),np.rint(np.mean(h,axis=0)).astype('u1')])


def pixel_loss(pred,current,target):
    p=pred.astype(np.float32)
    t=target.astype(np.float32)
    w=np.abs(t-current.astype(np.float32)).mean(-1,keepdims=True)
    err=np.abs(p-t)
    dims=(-3,-2,-1)
    return np.stack([err.mean(dims),(err*err).mean(dims),
                     (err*w).sum(dims)/np.maximum(3*w.sum(dims),1e-12)],axis=-1)


def run(study,item,job,config,data,progress):
    base=job[4]
    states,chunks,target,q0,images=recorded(study,item,data)
    min_=np.asarray(study.stats['proprio_min'])
    scale=np.asarray(study.stats['proprio_max'])-min_
    assert scale.shape==(14,) and (scale>0).all()
    pred=np.empty((7,4,2,3,14))
    pixel=np.empty((7,4,3,3,3))
    quality=np.empty((7,4,5))
    err=[]
    picture=config.get('picture_seed')==base
    preview=[]
    for t,state in enumerate(states):
        acts,zs,decode,canonical,cans,res=inputs(study,state,base)
        mean=study.torch.stack(res).mean(0)
        for index,(obs,cmd) in enumerate(CELLS):
            if obs!=t:continue
            raw=condition_on_chunk(study,acts[0],chunks[cmd])
            y=decode(raw['generated_latent'])
            actual=study.native.unnormalize_actions(y.cpu().numpy(),study.stats)[0]
            err.append(float(np.max(np.abs(actual-chunks[cmd]))))
            raw['actions']=actual
            for l,background in enumerate((mean*0,mean,res[0],res[1])):
                a,quality[index,l]=replace(study,raw,y,background,decode)
                for k in (0,1):
                    f,_=seeds(base,20+k)
                    early,_,late,_=clean_paths(study,a,f)
                    def q(x):return tile_means(x,6).detach().cpu().numpy().reshape(14)
                    p=np.stack([q(early[0]),np.mean([q(x) for x in early],axis=0),np.mean([q(x) for x in late],axis=0)])
                    pred[index,l,k]=min_+(p+1)*scale/2
                    if k==0:
                        px=images_of(study,a,early,late)
                        assert px.shape[1:]==images[t,0].shape
                        pixel[index,l]=pixel_loss(px,*images[t])
                        if picture and index==0 and l==0:
                            preview=np.concatenate([images[t],px])
            progress(stage='logged',cell=index+1)
    out=dict(pred=pred,pixel=pixel,quality=quality,chunks=chunks,target=target,q0=q0,scale=scale,
             min_=min_,cast_error=err,copy_pixel=np.stack([pixel_loss(x[0],*x) for x in images]))
    if picture:out['preview']=preview
    return out
