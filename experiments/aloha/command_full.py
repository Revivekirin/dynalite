"""Locked offline study. Families share a candidate pool but run as atomic jobs."""
import numpy as np
import command_matrix as matrix
import command_logged as logged
import command_time as timing
from command_probe import probe_set
from command_grid import seeds
from cliffstop_replay import explicit_future

def tolerance(study,item,job,config,data,progress):
    base=job[4]
    acts,mods,meta=matrix.build(study,item,base,0)
    out={'actions':meta['actions']}
    fs,vs=seeds(base,4)
    for kind in ('raw','canonical'):
        arr=[]
        hashes={}
        for i,act in enumerate(acts):
            a=act if kind=='raw' else mods[kind,i]
            fine=[study.future(a,fs,1)[0]]
            for j in (1,2):
                z,tr=explicit_future(study,a,fs+j,np.linspace(0,1,50))
                assert tr['calls']==50
                assert hashes.setdefault(j,tr['initial_noise_sha256'])==tr['initial_noise_sha256']
                fine.append(z)
            scores=[study.aggregate(study.score(a,fine,vs))]
            for b in range(10,18):
                score,h=matrix.full(study,a,seeds(base,b)[0],vs)
                assert hashes.setdefault(b,h)==h
                scores.append(score)
            arr.append(scores)
            progress(stage='tolerance '+kind,candidate=i+1)
        out[kind]=np.asarray(arr).T
        out[kind+'_fine_hash']=np.array([hashes[j] for j in (1,2)])
        out[kind+'_redraw_hash']=np.array([hashes[j] for j in range(10,18)])
    return out

def run(study,item,job,config,data,progress):
    base,kind=job[4:6]
    if kind=='factual':
        from command_factual_probe import run as probe
        return probe(study,item,job,config,data,progress)
    if kind=='norm':
        import command_norm
        return command_norm.run(study,item,job,config,data,progress)
    if kind=='logged':return logged.run(study,item,job,config,data,progress)
    if kind=='time':return timing.run(study,item,job,config,data,progress)
    if kind=='tolerance':return tolerance(study,item,job,config,data,progress)
    if kind in ('matrix','repeat'):
        c=dict(config)
        if kind=='repeat':c.update(matrix_blocks=0)
        out=matrix.run(study,item,job,c,data,progress)
        return out
    assert kind=='controls'
    acts,mods,meta=matrix.build(study,item,base,0)
    out={'actions':meta['actions']}
    # Seed coupling of the released planner, with the new starting seed for this scene.
    # Different candidates reuse overlapping draws. Keep distinct from a fully
    # disjoint assignment of future AND value seeds.
    for noise in ('released','independent'):
        for bg in ('raw','canonical','perm'):
            a=[]
            for i,x in enumerate(acts):
                if bg!='raw':x=mods[bg,i]
                fs,vs=seeds(base,4)
                u,v=(base+i,base+i) if noise=='released' else (fs+20*(1+i),vs+20*(1+i))
                raw,score,_,_=matrix.paired(study,x,u,v)
                a.append([*score,raw[0,0,0]])
            out[noise+'_'+bg]=np.array(a)
            progress(stage=noise+' '+bg)
    for k in (4,5):
        fs,vs=seeds(base,k)
        # Score the future latent jointly produced by the action model, without
        # the separate dynamics model. This is a distinct zero-future control.
        joint=[]
        for a in acts:
            v=study.score(a,[a['generated_latent']],vs)
            joint.append([study.aggregate(v),float(v[0].item())])
        out.setdefault('joint',[]).append(joint)
        if config['probes']:
            ratio,s=probe_set(study,acts,fs,vs,config['probes'])
            out['radius']=ratio
            for name,v in s.items():out.setdefault('probe_'+name,[]).append(np.where(v>.05,v,0))
    return out
