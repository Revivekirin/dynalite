"""Snapshot and run a resumable offline study. Work is committed atomically per scene."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time

import numpy as np
from future_slots import DATA_REV, VENDOR_REV, MODEL_REVISIONS, asset_manifest, read_observation

HERE=Path(__file__).resolve().parent
CORE=['command_campaign','command_grid','cliffstop_replay','cliffstop','summarize_slots','slot_mediation',
      'future_slots','exact_action_audit','decision_audit','kinematic_slots']


def put(path,obj):
    tmp=path.with_suffix('.tmp')
    with tmp.open('w') as f:
        json.dump(obj,f,indent=2,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def launch(root,spec):
    c=json.loads(Path(spec).read_text())
    assert c['jobs'] and len(set(tuple(j) for j in c['jobs']))==len(c['jobs'])
    assert c['session'].replace('_','').isalnum()
    vendor=Path(os.environ['V']).resolve()
    historical=Path(os.environ['H']).resolve()
    cache=Path.home()/'.cache/huggingface/hub'
    asset_manifest(vendor,cache)
    c.update(python=sys.executable, vendor=str(vendor),cache=str(cache),time=time.time(),
             vendor_revision=VENDOR_REV,data_revision=DATA_REV,models=MODEL_REVISIONS,
             robot_xml=str(Path(os.environ['X']).resolve()))
    rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name','--format=csv,noheader'],text=True)
    spec={int(i):(u.strip(),n.strip()) for i,u,n in (x.split(',') for x in rows.splitlines())}
    c['gpus']={str(i):spec[i] for i in c.get('devices',[0,1,2,3])}
    root.mkdir(parents=True,exist_ok=False)
    for name in ['code','rows','locks']: (root/name).mkdir()
    sources=[HERE/(n+'.py') for n in sorted(set(CORE+[c['module']]+c.get('extra',[])))]
    sources.extend(historical/f for f in ('ensemble_aloha.py','prepare_aloha.py'))
    c['sources']={}
    for path in sources:
        shutil.copy2(path,root/'code'/path.name)
        c['sources'][path.name]=digest(path)
    put(root/'manifest.json',c)
    resume(root)


def resume(root):
    c=json.loads((root/'manifest.json').read_text())
    cmd=[c['python'],str(root/'code/command_campaign.py'),'supervise',str(root)]
    subprocess.run(['tmux','new-session','-d','-s',c['session'],shlex.join(cmd)+' >>'+shlex.quote(str(root/'supervisor.log'))+' 2>&1'],check=True)


def check(root):
    c=json.loads((root/'manifest.json').read_text())
    for f,h in c['sources'].items():assert digest(root/'code'/f)==h,f
    return c


def worker(root,gpu):
    sys.argv.extend(["--suite","aloha"])
    c=check(root)
    manifest=digest(root/'manifest.json')
    cache=Path(c['cache'])
    data=cache/'datasets--nvidia--ALOHA-Cosmos-Policy'/'snapshots'/DATA_REV
    state=root/f'worker{gpu}.json'
    def status(**kw):put(state,dict(pid=os.getpid(),time=time.time(),**kw))
    status(state='loading')
    from ensemble_aloha import EnsembleStudy
    import cv2
    cv2.setNumThreads(1)
    study=EnsembleStudy(asset_manifest(Path(c['vendor']),cache))
    run=importlib.import_module(c['module']).run
    for idx,job in enumerate(c['jobs']):
        with (root/f'locks/{idx:04}').open('a') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:continue
            dest=root/f'rows/{idx:04}.npz'
            if dest.exists():continue
            started=time.time()
            def progress(**kw):status(state='running',idx=idx,started=started,**kw)
            progress()
            ep,task,frac,frame=job[:4]
            item=read_observation((data/ep,task,frac),data)
            assert item['frame']==frame
            values=run(study,item,job,c,data,progress)
            values={k:np.asarray(v) for k,v in values.items()}
            for k,v in values.items():
                assert v.size and v.dtype.kind in 'ifbUuS' and (v.dtype.kind in 'US' or np.isfinite(v).all()),k
            meta=dict(idx=idx,job=job,manifest=manifest,started=started,elapsed=time.time()-started,gpu=gpu)
            tmp=dest.with_suffix('.partial')
            with tmp.open('wb') as f:
                np.savez_compressed(f,meta=json.dumps(meta),**values)
                f.flush()
                os.fsync(f.fileno())
            tmp.replace(dest)
            print(idx,round(meta['elapsed'],2),flush=True)
    status(state='done')


def supervise(root):
    c=check(root)
    lock=(root/'supervisor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    procs={}; logs={}
    attempts={g:0 for g in c['gpus']}
    total=len(c['jobs'])
    started=time.time()
    done=lambda:len(list((root/'rows').glob('*.npz')))
    result=root/'status.json'
    def status(state,**kw):put(result,dict(state=state,done=done(),total=total,time=time.time(),started=started,attempts=attempts,**kw))
    def spawn(g):
        attempts[g]+=1
        env={**os.environ,'CUDA_DEVICE_ORDER':'PCI_BUS_ID','CUDA_VISIBLE_DEVICES':c['gpus'][g][0],
             'HF_HUB_OFFLINE':'1','LOGURU_LEVEL':'ERROR','OMP_NUM_THREADS':'4','PYTHONDONTWRITEBYTECODE':'1'}
        logs[g]=(root/f'worker{g}.log').open('a')
        lockname=f'/tmp/cosmos-policy-gpu-{g}.lock'
        if 'alongside' in c:
            assert c['phase']=='development'
            host=Path(c['alongside'])
            other=check(host)
            assert c['gpus']==other['gpus'] and other['phase']=='development'
            lockname=str(host/f'companion{g}.lock')
        cmd=['flock','-w','120',lockname,c['python'],str(root/'code/command_campaign.py'),'worker',str(root),g]
        procs[g]=subprocess.Popen(cmd,env=env,stdout=logs[g],stderr=subprocess.STDOUT)
    try:
        if done()<total:
            for g in attempts:spawn(g)
        while procs:
            for g,p in list(procs.items()):
                rc=p.poll()
                if rc is not None:
                    del procs[g];logs[g].close()
                    if rc and attempts[g]<3 and done()<total:spawn(g)
            status('running',active=list(procs))
            if procs:time.sleep(10)
        assert done()==total,(done(),total)
        manifest=digest(root/'manifest.json')
        hashes={}
        for i,j in enumerate(c['jobs']):
            path=root/f'rows/{i:04}.npz'
            with np.load(path,allow_pickle=False) as z:
                m=json.loads(str(z['meta']))
                assert m['manifest']==manifest and m['job']==j and m['idx']==i
            hashes[path.name]=digest(path)
        put(root/'receipt.json',dict(manifest=manifest,hashes=hashes,ended=time.time()))
        if 'analyzer' in c:
            subprocess.run([c['python'],str(root/'code'/(c['analyzer']+'.py')),str(root)],check=True)
        status('complete')
        for file in root.glob('worker*.log'):file.unlink()
    except BaseException as e:
        status('failed',error=str(e))
        raise


if __name__=='__main__':
    action,location,*args=sys.argv[1:]
    root=Path(location).resolve()
    {'launch':launch,'worker':worker,'resume':resume,'supervise':supervise}[action](root,*args)
