"""Expanded-summary Gate 1 queue; smoke audit required before full."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
from campaign_aloha import available_gpus
from prepare_aloha import write
from report_vls_gate1_summary import summarize,smoke_audit


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True)
    ap.add_argument('--configs',type=Path,required=True);ap.add_argument('--python',required=True)
    ap.add_argument('--phase',choices=['smoke','full'],required=True)
    a=ap.parse_args();root=a.root.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/(a.phase+'.lock')).open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    worker=Path(__file__).with_name('vls_gate1_summary_aloha.py').resolve()
    contract=json.loads((root/'CONTRACT.json').read_text())
    repo=worker.parent.parent
    assert json.loads((a.configs/'CONTRACT.json').read_text())==contract
    for name,digest in contract['source_sha256'].items():
        assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest,name
    vendor=Path(contract['vendor'])
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=vendor,text=True).strip()==contract['vendor_commit']
    assert not subprocess.check_output(['git','status','--porcelain'],cwd=vendor,text=True).strip()
    assert hashlib.sha256((vendor/'cosmos_policy/experiments/robot/cosmos_utils.py').read_bytes()).hexdigest()==contract['native_utils_sha256']
    if a.phase=='full':
        gate=json.loads((root/'SMOKE_AUDIT.json').read_text())
        assert gate['passed'] and gate['source_sha256']==hashlib.sha256(worker.read_bytes()).hexdigest()
    configs=sorted(a.configs.glob(a.phase+'_part*.json'));assert len(configs)==4
    for part,cfg in enumerate(configs):
        spec=json.loads(cfg.read_text())
        assert spec['shard']==part and spec['smoke']==(a.phase=='smoke')
        assert spec['indices']==contract['indices'] and spec['smoke_indices']==contract['smoke_indices']
        assert spec['candidates']==contract['candidates'] and spec['future_members']==contract['future_members']
        assert spec['source_run']==contract['source_run']
        assets=json.loads(Path(spec['assets']).read_text())
        assert assets['repositories']==contract['repositories'] and assets['vendor_commit']==contract['vendor_commit']
    assert hashlib.sha256(Path(assets['observation_bank']).read_bytes()).hexdigest()==contract['observation_bank_sha256']
    for directory, pattern, hashes in [
        (Path(contract['source_run']), 'full_part*/seed_values.jsonl', contract['source_raw_sha256']),
        (Path(contract['prior_gate1']), 'full_part*/gate1.jsonl', contract['prior_gate1_raw_sha256']),
    ]:
        found={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.glob(pattern)}
        assert found==hashes
    assert json.loads((Path(contract['prior_gate1'])/'FULL_COMPLETE.json').read_text())['passed']
    assert json.loads((root/'CPU_PREFLIGHT.json').read_text())['passed']
    active={};finished={};start=time.time();last_report=0
    for i in range(4):
        p=root/f'{a.phase}_part{i}'/'START.json'
        if p.exists() and not (p.parent/'EXIT.json').exists():
            pid=json.loads(p.read_text())['pid']
            try:os.kill(pid,0)
            except ProcessLookupError:pass
            else:raise RuntimeError(f'Existing worker {pid}; inspect before resuming')
    while True:
        for part,(p,log,gpu,started) in list(active.items()):
            rc=p.poll()
            if rc is not None:
                log.close();out=root/f'{a.phase}_part{part}'
                passed=rc==0 and (out/'COMPLETE.json').exists()
                write(out/'EXIT.json',dict(passed=passed,returncode=rc,gpu=gpu,pid=p.pid,elapsed_s=time.time()-started))
                finished[part]=passed;del active[part];print('EXIT',part,rc,flush=True)
        free=available_gpus({p.pid for p,_,_,_ in active.values()});used={gpu for _,_,gpu,_ in active.values()}
        for part,cfg in enumerate(configs):
            if part in active or part in finished:continue
            out=root/f'{a.phase}_part{part}'
            if (out/'EXIT.json').exists():
                record=json.loads((out/'EXIT.json').read_text())
                if record['passed'] and (out/'COMPLETE.json').exists():finished[part]=True;continue
                raise RuntimeError('Previous failure requires explicit inspection: '+str(out))
            slots=[gpu for gpu in free if gpu not in used]
            if not slots:break
            gpu=slots[0];used.add(gpu);out.mkdir(parents=True,exist_ok=True)
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',PYTHONUNBUFFERED='1',
                WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',TF_CPP_MIN_LOG_LEVEL='3',LOGURU_LEVEL='WARNING')
            log=(out/'run.log').open('w')
            p=subprocess.Popen([a.python,str(worker),'--config',str(cfg.resolve()),'--output',str(out)],
                               env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            active[part]=(p,log,gpu,time.time());write(out/'START.json',dict(pid=p.pid,gpu=gpu,started=time.time()))
            print('START',part,gpu,p.pid,flush=True)
        state=[]
        for part,(p,_,gpu,started) in active.items():
            path=root/f'{a.phase}_part{part}'/'STATE.json'
            progress=json.loads(path.read_text()) if path.exists() else {}
            state.append(dict(part=part,pid=p.pid,gpu=gpu,elapsed_s=time.time()-started,progress=progress))
        write(root/(a.phase.upper()+'_STATUS.json'),dict(updated=time.time(),phase=a.phase,pid=os.getpid(),elapsed_s=time.time()-start,finished=finished,active=state))
        if a.phase=='full' and time.time()-last_report>120:
            summarize(root);last_report=time.time()
        if len(finished)==4 and not active:
            passed=all(finished.values())
            if passed:
                if a.phase=='smoke':smoke_audit(root)
                else:summarize(root,final=True)
            write(root/(a.phase.upper()+'_COMPLETE.json'),dict(passed=passed,elapsed_s=time.time()-start,finished=time.time()))
            if not passed:raise SystemExit(1)
            if a.phase=='full':
                # Retain raw evidence and completion audits; discard finished logs.
                for path in list(root.glob('full_part*/run.log'))+list(root.glob('full_supervisor.log')):
                    path.unlink(missing_ok=True)
            break
        time.sleep(15)


if __name__=='__main__':main()
