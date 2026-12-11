"""Analyze locked jobs, checking alignment across all experiments on each scene."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
import json,hashlib,sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
from command_stats import read,episode_summary,metric,aggregate,dist_matrix,json_save,compare
import command_matrix_report as matrix
import command_logged_report as logged
import command_norm_report as norm
import command_factual_report as factual
from cliffstop_replay import AlohaKinematics

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def tolerance(x,m,c,dist):
    d={}
    for bg in ('raw','canonical'):
        fine,*redraw=x[bg].argmax(-1)
        assert len(redraw)==8
        assert np.array_equal(x[bg+'_fine_hash'],m['noise_hash'][0,1:])
        h=x[bg+'_redraw_hash']
        assert np.unique(h).size==h.size and not np.intersect1d(h,m['noise_hash']).size
        p=m['scores_'+bg][0,:,0].argmax()
        noise=dist[p,redraw].mean()
        finer=dist[p,fine]
        th=max(noise,finer)
        d.update({bg+'/noise_mm':noise,bg+'/fine_mm':finer,bg+'/tol_mm':th,bg+'/zero':float(th==0),
                  bg+'/random_exceed':float((dist[p]>th).mean())})
        choices=dict(three=m['scores_'+bg][0,:,1],four=m['placement_'+bg+'_'+c['locked'][bg]][0],
                     cheap=aggregate(m['values_'+bg][0,:,0,0,:1]),first=np.zeros(8))
        if bg=='raw':
            choices.update(perm=m['scores_perm'][0,:,0],swap=m['matrix_scores'][0,np.arange(8),m['partner'],0],
                           canonical=m['scores_canonical'][0,:,0])
        for mode,s in choices.items():
            r=s.argmax();key=bg+'/'+mode
            d[key+'/exceed']=float(dist[p,r]>th)
            d[key+'/switch']=float(p!=r)
            d[key+'/mm']=float(dist[p,r])
        d[bg+'/four_minus_three']=d[bg+'/four/exceed']-d[bg+'/three/exceed']
    return d

def control(x,m,dist):
    d={}
    methods={'first':np.zeros(8),'joint/ensemble':x['joint'][...,0],'joint/single':aggregate(x['joint'][...,1:])}
    for bg in ('mean','raw','canonical','perm'):
        methods['shared/'+bg+'/cheap']=aggregate(m['values_'+bg][:,:,0,0,:1])
        for k,depth in enumerate(('full','short')):
            methods['shared/'+bg+'/'+depth]=m['scores_'+bg][:,:,k]
    for label in ('released','independent'):
        for bg in ('raw','canonical','perm'):
            z=x[label+'_'+bg]
            k=label+'/'+bg
            methods[k+'/cheap']=aggregate(z[:,2:])
            methods[k+'/full']=z[:,0]
            methods[k+'/short']=z[:,1]
            metric(d,k+'/depth',z[:,1],z[:,0],dist)
            metric(d,k+'/input',z[:,0],x[label+'_raw'][:,0],dist)
        compare(d,label+'/perm_minus_depth',label+'/perm/input',label+'/raw/depth')
    for p,v in x.items():
        if p.startswith('probe_'):methods['probe/'+p[6:]]=v
    for ref in ('donor','raw'):
        target=m['reference_'+ref].mean(0)
        for name,v in methods.items():metric(d,ref+'/'+name,v,target,dist)
        for name in methods:
            if name.startswith('probe/'):
                for bg in ('mean','canonical','raw'):
                    compare(d,ref+'/'+name+'/minus_'+bg,ref+'/'+name,ref+'/shared/'+bg+'/cheap')
    return d

def timing(x,m,ctrl):
    t=x['times']
    sig=hashlib.sha256(m['actions'].tobytes()).hexdigest()
    assert str(x['action_hash'])==sig
    d={}
    for j,mode in enumerate(x['modes']):
        bg,depth=mode.split('/')
        if bg=='probe':ref=ctrl['probe_'+depth][0]
        elif depth in ('full','short'):ref=m['scores_'+bg][0,:,int(depth=='short')]
        elif depth=='cheap':ref=aggregate(m['values_'+bg][0,:,0,0,:1])
        elif depth=='three':ref=aggregate(m['values_'+bg][0,:,1,:,0])
        assert np.allclose(ref,x['scores'][j],rtol=1e-6,atol=1e-7),(mode,ref,x['scores'][j])
        d[mode+'/choice_parity']=float(ref.argmax()==x['scores'][j].argmax())
        d[mode+'/max_roundoff']=float(np.abs(ref-x['scores'][j]).max())
        d[mode+'/nfe']=int(x['calls'][j].sum())
        for i,step in enumerate(('action','construct','future','value')):
            d[mode+'/'+step]=np.median(t[:,j,i])
        d[mode+'/seconds']=np.median(t[:,j].sum(-1))
        d[mode+'/speedup']=d['raw/full/seconds']/d[mode+'/seconds']
    return d

def analyze(root,partial=False):
    c=json.loads((root/'manifest.json').read_text())
    h=digest(root/'manifest.json')
    fk=AlohaKinematics(Path(c['robot_xml']))
    files=defaultdict(dict)
    costs=defaultdict(list)
    receipt=None if partial else json.loads((root/'receipt.json').read_text())
    for i,j in enumerate(c['jobs']):
        p=root/f'rows/{i:04}.npz'
        if not p.exists() and partial:continue
        ep,t,frac,frame,base,fam=j
        assert fam not in files[(ep,t)]
        x=read(p)
        assert x['meta']['manifest']==h and x['meta']['job']==j and x['meta']['idx']==i
        if receipt:assert digest(p)==receipt['hashes'][p.name] and receipt['manifest']==h
        files[(ep,t)][fam]=p
        costs[fam].append(x['meta']['elapsed'])
    groups=defaultdict(list)
    for (ep,t),paths in files.items():
        a={f:read(p) for f,p in paths.items()}
        def add(k,v):groups[k].append((t,ep,v))
        if 'logged' in a:add('logged',logged.scene(a['logged'],fk))
        if 'factual' in a and 'logged' in a:add('factual',factual.scene(a['factual'],a['logged'],fk))
        if 'matrix' not in a:continue
        m=a['matrix']
        one=matrix.scene(m,fk)
        add('matrix',one)
        dist=dist_matrix(fk,m['actions'])
        for f in ('tolerance','controls'):
            if f in a:assert np.array_equal(a[f]['actions'],m['actions'])
        if 'repeat' in a:
            r=a['repeat']
            assert not np.array_equal(m['actions'],r['actions']) and not np.intersect1d(r['noise_hash'],m['noise_hash']).size
            two=matrix.scene(r,fk)
            add('repeat',two)
            add('pool1_matched',{k:one[k] for k in two if k in one})
            add('pool_difference',{k:two[k]-one[k] for k in two if k in one})
        if 'norm' in a:add('norm',norm.scene(a['norm'],m))
        if 'controls' in a:add('controls',control(a['controls'],m,dist))
        if 'time' in a and 'controls' in a:add('time',timing(a['time'],m,a['controls']))
        if 'tolerance' in a:add('tolerance',tolerance(a['tolerance'],m,c,dist))
    counts={f:len(g) for f,g in groups.items()}
    if not partial:
        for f,n in Counter(j[-1] for j in c['jobs']).items():assert counts[f]==n
    return dict(partial=partial,manifest=h,counts=counts,seconds={f:np.mean(a) for f,a in costs.items()},
        tables={k:episode_summary(rows,200 if partial else 3000) for k,rows in groups.items()})

HIGHLIGHTS={
'factual':[f'{lag}/{label}/probe_minus_plain/{key}' for lag in (1,8) for label in ('ee_mm','motion_mae') for key in ('match','error')],
'norm':['background_norm_ratio','matched_norm_ratio','matched_max_relative_error','random_max_relative_error','full/matched_gt_command','full/matched_vs_command','full/background_vs_command','full/matched_vs_random'],
'matrix':['depth/raw/top1','input/swap/full/top1','input/perm/full/top1','input/quarter/full/top1','seed_repeat/top1',
          'change/swap_minus_depth/top1','change/perm_minus_depth/top1','anova/full/command/share','anova/full/background/share',
          'anova/full/interaction/share','assignment/same_schedule_input_agreement','assignment/disjoint_input_agreement',
          'pairing/full/pair_gain','pairing/full/top1_gain','pairing/full/variance_ratio','reference/donor/halves/top1',
          'diff/donor/canonical_minus_raw/cheap/pair','diff/raw/canonical_minus_raw/cheap/pair'],
'logged':['gain/1/ee_mm/common_minus_opposed/nine','gain/8/ee_mm/common_minus_opposed/nine',
          'gain/1/motion_mae/common_minus_opposed/nine','gain/8/motion_mae/common_minus_opposed/nine',
          'error/ee_mm/canonical/nine','endpoint/ee_mm','copy/pixel_mae','error/pixel_mae/canonical/nine',
          'change/ee_mm/canonical/three_minus_nine','change/motion_mae/canonical/three_minus_nine'],
'controls':['released/raw/depth/top1','released/perm/input/top1','released/perm_minus_depth/top1','independent/perm_minus_depth/top1',
            'raw/joint/ensemble/pair','raw/shared/raw/cheap/pair','donor/shared/canonical/cheap/pair'],
'tolerance':[f'{bg}/{k}' for bg in ('raw','canonical') for k in ('three/exceed','four/exceed','four_minus_three','cheap/exceed','zero')],
'repeat':['change/swap_minus_depth/top1','change/perm_minus_depth/top1']}
def brief(root,r,partial):
    text=['# Cosmos offline evaluation'+(' · 진행 중' if partial else ''),'',
          '시연을 기록한 에피소드 단위로 평균과 95% 구간을 계산했다. 지시문별로 에피소드를 재표집했다. top1은 같은 후보를 고른 비율이고 pair는 같은 순서로 놓은 후보 쌍의 비율이다. minus는 앞 조건에서 뒤 조건을 뺀 차이다. 실제 성공률은 측정하지 않았다.','']
    for f,s in r['tables'].items():
        if f in ('pool_difference','pool1_matched'):continue
        keys=list(HIGHLIGHTS.get(f,[]))
        if f=='time':keys=[k for k in s if k.endswith(('/seconds','/speedup','/choice_parity'))]
        if f=='controls':keys.extend(k for k in s if '/probe/' in k and '/minus_' not in k and k.endswith(('/pair','/top1')))
        text.extend(['## '+f,'','| 지표 | 에피소드 | 평균 | 95% 구간 |','|---|---:|---:|---|'])
        for k in keys:
            if k in s:
                z=s[k];lo,hi=z['ci95']
                text.append(f"| {k} | {z['n']} | {z['mean']:.4g} | {lo:.4g} ~ {hi:.4g} |")
        text.append('')
    (root/('partial.md' if partial else 'results.md')).write_text('\n'.join(text))

if __name__=='__main__':
    root=Path(sys.argv[1]);partial='--partial' in sys.argv
    r=analyze(root,partial)
    json_save(root/('partial.json' if partial else 'summary.json'),r)
    brief(root,r,partial)
    if not partial:
        from command_figure import make
        c=json.loads((root/'manifest.json').read_text())
        make(root,r['tables'],[root/f'rows/{i:04}.npz' for i,j in enumerate(c['jobs']) if j[-1]=='matrix'],c['phase'])
    print(r['counts'],r['seconds'])
