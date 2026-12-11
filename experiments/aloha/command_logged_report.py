"""Measure factual forecast accuracy and the ordering of neighboring recorded commands."""
import argparse
import json
from pathlib import Path
import numpy as np
from command_stats import read,episode_summary,json_save
from cliffstop_replay import AlohaKinematics

CELLS=np.asarray(((0,0),(0,1),(0,2),(1,0),(1,1),(2,0),(2,2)))
DEPTH=('one','three','nine')
GROUPS=dict(canonical=([0],[0]),mean=([1],[1]),common=([2,3],[2,3]),opposed=([2,3],[3,2]))


def per_domain(d,key,loss):
    # loss is [cell, background, repeat, depth].
    assert loss.shape[:2]==(7,4) and loss.shape[-1]==3 and np.isfinite(loss).all()
    for h,depth in enumerate(DEPTH):
        z=loss[:,:,:,h]
        for name,(i,j) in GROUPS.items():
            if name!='opposed':
                d[f'error/{key}/{name}/{depth}']=float(z[[0,4,6]][:,i].mean())
        for delta,own,other in [(1,[0,4],[1,3]),(8,[0,6],[2,5])]:
            matches={}
            for name,(i,j) in GROUPS.items():
                # Alternate and factual forecasts are both scored against the same measured state.
                gap=z[other][:,j]-z[own][:,i]
                matches[name]=(.5+.5*np.sign(gap)).mean()
                path=f'match/{delta}/{key}/{name}/{depth}'
                d[path]=float(matches[name])
                d[f'gap/{delta}/{key}/{name}/{depth}']=float(gap.mean())
            assert np.isclose(d[f'gap/{delta}/{key}/opposed/{depth}'],d[f'gap/{delta}/{key}/common/{depth}'],rtol=1e-10,atol=1e-10)
            for name in ('mean','common','canonical'):
                d[f'gain/{delta}/{key}/{name}_minus_opposed/{depth}']=float(matches[name]-matches['opposed'])
    for name in ('canonical','mean','common'):
        d[f'change/{key}/{name}/three_minus_nine']=d[f'error/{key}/{name}/three']-d[f'error/{key}/{name}/nine']
    for depth in DEPTH:
        for name in ('mean','canonical'):
            d[f'change/{key}/{name}_minus_common/{depth}']=d[f'error/{key}/{name}/{depth}']-d[f'error/{key}/common/{depth}']


def scene(x,fk):
    d={}
    obs,cmd=CELLS.T
    gt=x['target']
    assert gt.shape==(3,14) and x['pred'].shape==(7,4,2,3,14)
    err=np.abs(x['pred']-gt[obs,None,None,None])
    scale=2/x['scale']
    arm=np.r_[0:6,7:13]
    gripper=[6,13]
    endpoint=x['chunks'][cmd,-1]
    bases={}
    for label,idx in [('arm',arm),('grip',gripper)]:
        loss=(err*scale)[...,idx].mean(-1)
        per_domain(d,label,loss)
        d['copy/'+label]=float((np.abs(x['q0']-gt)*scale)[:,idx].mean())
        bases[label]=(np.abs(endpoint-gt[obs])*scale)[:,idx].mean(-1)
    xyz=fk(gt)
    delta=lambda a,b:np.linalg.norm(a-b,axis=-1).mean(-1)
    per_domain(d,'ee_mm',delta(fk(x['pred']),xyz[obs,None,None,None]))
    bases['ee_mm']=delta(fk(endpoint),xyz[obs])
    for name,b in bases.items():
        d['endpoint/'+name]=float(b[[0,4,6]].mean())
        for step,own,other in [(1,[0,4],[1,3]),(8,[0,6],[2,5])]:
            d[f'endpoint_match/{step}/{name}']=float((.5+.5*np.sign(b[other]-b[own])).mean())
    for j,lag in [(1,1),(2,8)]:
        d[f'target_separation_mm/{lag}']=float(delta(xyz[0],xyz[j]))
        d[f'command_separation_mm/{lag}']=float(delta(fk(x['chunks'][0]),fk(x['chunks'][j])).mean())
    for k,label in enumerate(('pixel_mae','pixel_mse','motion_mae')):
        per_domain(d,label,x['pixel'][...,k].mean(-1)[:,:,None,:])
        d['copy/'+label]=float(x['copy_pixel'][...,k].mean())
    for j,cam in enumerate(('left','right','external')):
        per_domain(d,'pixel_'+cam,x['pixel'][:,:,:,j,0][:,:,None,:])
    d['quantization_error']=float(x['cast_error'].max())
    return d


def report(root,partial=False):
    c=json.loads((root/'manifest.json').read_text())
    fk=AlohaKinematics(Path(c['robot_xml']))
    rows=[]
    for p in sorted((root/'rows').glob('*.npz')):
        x=read(p)
        e,t=x['meta']['job'][:2]
        rows.append((t,e,scene(x,fk)))
    assert rows and (partial or len(rows)==len(c['jobs']))
    return dict(n=len(rows),partial=partial,summary=episode_summary(rows,200 if partial else 3000))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    r=report(a.root,a.partial)
    json_save(a.root/('partial.json' if a.partial else 'summary.json'),r)
    print(r['n'])
