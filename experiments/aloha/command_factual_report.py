from pathlib import Path
import sys,json
import numpy as np
from command_stats import read,episode_summary,json_save
from cliffstop_replay import AlohaKinematics

def scene(x,ref,fk):
    assert np.array_equal(x['target'],ref['target'])
    d={}
    for h,lag in enumerate((1,8)):
        index=np.array([0,h+1])
        ix=np.array([[0,1],[4,3]] if h==0 else [[0,2],[6,5]])
        p=x['pred'][h]
        px=x['pixel'][h]
        assert np.array_equal(p[:,0],ref['pred'][ix,1,:,0])
        assert np.array_equal(px[:,0],ref['pixel'][ix,1,0])
        y=x['target'][index,None,None,None]
        loss=np.abs(p-y)*2/x['scale']
        losses=dict(arm=loss[...,np.r_[0:6,7:13]].mean(-1),grip=loss[...,[6,13]].mean(-1),
                    ee_mm=np.linalg.norm(fk(p)-fk(y),axis=-1).mean(-1))
        for j,k in enumerate(('pixel_mae','pixel_mse','motion_mae')):losses[k]=px[...,j].mean(-1)
        for name,z in losses.items():
            prefix=f'{lag}/{name}/'
            for method,label in enumerate(('plain','probe','shrink')):
                gap=z[:,method,1]-z[:,method,0]
                d[prefix+label+'/match']=float((.5+.5*np.sign(gap)).mean())
                d[prefix+label+'/error']=float(z[:,method,0].mean())
                if method:
                    for key in ('match','error'):
                        d[prefix+label+'_minus_plain/'+key]=d[prefix+label+'/'+key]-d[prefix+'plain/'+key]
        d[f'{lag}/spread_ratio']=float(x['spreads'][h].mean())
        for i,k in enumerate(('plain','probe')):
            d[f'{lag}/{k}_outside']=float(x['exceeds'][h,:,i].mean())
    return d

if __name__=='__main__':
    root,other=map(Path,sys.argv[1:3])
    c=json.loads((root/'manifest.json').read_text())
    fk=AlohaKinematics(Path(c['robot_xml']))
    rows=[]
    for p in sorted((root/'rows').glob('*.npz')):
        x=read(p);y=read(other/'rows'/p.name)
        assert x['meta']['job']==y['meta']['job']
        e,t=x['meta']['job'][:2]
        rows.append((t,e,scene(x,y,fk)))
    assert len(rows)==20
    json_save(root/'summary.json',dict(n=len(rows),partial=False,summary=episode_summary(rows)))
