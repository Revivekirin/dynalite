"""One-hour development window, then one audited full campaign on GPUs 0/1."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import numpy as np
from campaign_aloha import available_gpus
from decision_plans import analyze, cheap_scores, evaluate
from value_budget_aloha import native_cpu_aggregate
from prepare_aloha import write


def summary(root,final=False):
    contract=json.loads((root/'FULL_CONTRACT.json').read_text());rows=[]
    for path in root.glob('full_gpu*/results.jsonl'):
        raw=path.read_bytes()
        if raw and not raw.endswith(b'\n'):raw=raw[:raw.rfind(b'\n')+1]
        rows += [json.loads(v) for v in raw.splitlines()]
    keys={(r['index'],r['block']) for r in rows};assert len(keys)==len(rows)
    expected={(i,b) for i in contract['full_indices'] for b in contract['full_blocks']}
    assert keys<=expected
    if final:assert keys==expected
    for r in rows:
        assert r['controls_passed'] and r['physical_gpu'] in [0,1]
        assert r['baseline']['nfe']==336 and r['selected']['nfe']>0
        assert len(r['timings'])==2 and all(v>0 for t in r['timings'] for v in t.values())
    out=dict(complete=final,cases=len(rows),expected_cases=len(expected),episodes=len({r['episode'] for r in rows}),
        allowed_physical_gpus=[0,1],scope='Fixed saved actions/futures; actual same-GPU paired value-stage latency. Not complete planner E2E, robot success or ground-truth accuracy.')
    if rows:
        baseline=[np.median([t['baseline_seconds'] for t in r['timings']]) for r in rows]
        selected=[np.median([t['selected_seconds'] for t in r['timings']]) for r in rows]
        out.update(matched_native=float(np.mean([r['matched_native'] for r in rows])),
            baseline_reference_match=float(np.mean([r['baseline_reference_match'] for r in rows])),
            selected_reference_match=float(np.mean([r['selected_reference_match'] for r in rows])),
            mean_baseline_nfe=336,mean_selected_nfe=float(np.mean([r['selected']['nfe'] for r in rows])),
            baseline_value_median_s=float(np.median(baseline)),selected_value_median_s=float(np.median(selected)),
            median_paired_value_speedup=float(np.median(np.array(baseline)/selected)),
            baseline_value_p95_s=float(np.quantile(baseline,.95)),selected_value_p95_s=float(np.quantile(selected,.95)))
    if final:
        out['raw_sha256']={p.parent.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in root.glob('full_gpu*/results.jsonl')}
    write(root/'FULL_REPORT.json',out);return out


def stage(root,phase,python):
    active={};finished={};last_report=0
    while len(finished)<2 or active:
        for gpu,(proc,log) in list(active.items()):
            rc=proc.poll()
            if rc is None:continue
            log.close();out=root/f'{phase}_gpu{gpu}';passed=rc==0 and (out/'COMPLETE.json').exists()
            write(out/'EXIT.json',dict(passed=passed,returncode=rc,physical_gpu=gpu,pid=proc.pid))
            if not passed:raise RuntimeError(f'{phase} GPU {gpu} failed; inspect its retained log')
            finished[gpu]=True;del active[gpu]
        free=[g for g in available_gpus({p.pid for p,_ in active.values()}) if g in [0,1]]
        for gpu in [0,1]:
            if gpu in active or gpu in finished or gpu not in free:continue
            out=root/f'{phase}_gpu{gpu}';out.mkdir(exist_ok=True)
            if (out/'COMPLETE.json').exists():finished[gpu]=True;continue
            env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',
                PYTHONUNBUFFERED='1',WANDB_MODE='disabled',TOKENIZERS_PARALLELISM='false',TF_CPP_MIN_LOG_LEVEL='3',LOGURU_LEVEL='WARNING')
            log=(out/'run.log').open('w')
            proc=subprocess.Popen([python,str(Path(__file__).with_name('decision_runtime_aloha.py')),
                '--root',str(root),'--gpu',str(gpu),'--phase',phase],env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            active[gpu]=(proc,log);write(out/'START.json',dict(pid=proc.pid,physical_gpu=gpu,started=time.time()))
        status=[]
        for gpu,(p,_) in active.items():
            state=root/f'{phase}_gpu{gpu}'/'STATE.json'
            status.append(dict(physical_gpu=gpu,pid=p.pid,progress=json.loads(state.read_text()) if state.exists() else {}))
        write(root/(phase.upper()+'_STATUS.json'),dict(phase=phase,updated=time.time(),active=status,finished=finished))
        if phase=='full' and time.time()-last_report>120:summary(root);last_report=time.time()
        if len(finished)==2 and not active:break
        time.sleep(10)


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--python',required=True)
    a=p.parse_args();root=a.root.resolve();lock=(root/'orchestrator.lock').open('w')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    scout=json.loads((root/'SCOUT_CONTRACT.json').read_text());starts=json.loads((root/'SCOUT_START.json').read_text())
    last_analysis=0
    while True:
        completed=[]
        for worker in starts['workers']:
            complete=root/f"gpu{worker['physical_gpu']}"/'COMPLETE.json'
            if complete.exists():completed.append(worker['physical_gpu']);continue
            try:os.kill(worker['pid'],0)
            except ProcessLookupError:raise RuntimeError(f"Scout worker {worker['pid']} exited without completion")
            stat=Path(f"/proc/{worker['pid']}/stat")
            if stat.exists() and stat.read_text().split()[2]=='Z':raise RuntimeError('Scout worker died; inspect log')
        probes=len(list((root/'probes').glob('*.json')))
        write(root/'PROGRESS.json',dict(phase='scout',probes=probes,completed_workers=completed,
            elapsed_s=time.time()-scout['started'],selection_in_s=max(0,scout['selection_not_before']-time.time()),updated=time.time(),allowed_physical_gpus=[0,1]))
        if probes>=20 and time.time()-last_analysis>300:
            analyze(root);last_analysis=time.time()
        if time.time()>=scout['selection_not_before'] and len(completed)==2:break
        time.sleep(10)
    analysis=analyze(root);assert analysis['ready'] and analysis['ranked']
    eligible=[r for r in analysis['ranked'] if r['tier']==1 and (r['stress'] is None or r['stress']['match']>=.85)]
    if eligible:chosen=eligible[0];purpose='Confirm a development-qualified decision-preserving value accelerator.'
    else:
        affordable=[r for r in analysis['ranked'] if r['validation']['calls']<=.85*336]
        assert affordable
        chosen=max(affordable,key=lambda r:(r['validation']['match'],r['validation']['reference_match'],-r['validation']['reference_loss'],-r['validation']['calls']))
        purpose='Exploratory held-out test of the best affordable development frontier; accuracy gate not met.'
    selection=dict(selected=chosen,selected_at=time.time(),scout_elapsed_s=time.time()-scout['started'],
        development_accuracy_gate_passed=bool(eligible),purpose=purpose,
        probe_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (root/'probes').glob('*.json')},
        development_only=True,full_episode_count=40)
    previous=root/'SELECTION.json'
    if previous.exists():
        old=json.loads(previous.read_text())
        if old['probe_sha256']==selection['probe_sha256'] and old['selected']['id']==chosen['id']:
            selection['selected_at']=old['selected_at']
            selection['scout_elapsed_s']=old['scout_elapsed_s']
            selection['revalidated_at']=time.time()
    write(root/'SELECTION.json',selection)
    names=['decision_probe_aloha.py','decision_runtime_aloha.py','decision_plans.py','campaign_decision_scout.py',
           'ensemble_aloha.py','prepare_aloha.py','value_budget_aloha.py','campaign_aloha.py']
    repo=Path(__file__).parent.parent
    full=dict(assets=scout['assets'],source_run=scout['source_run'],vendor=scout['vendor'],
        vendor_commit=scout['vendor_commit'],source_raw_sha256=scout['source_raw_sha256'],allowed_physical_gpus=[0,1],
        calibration_indices=scout['calibration_indices'],validation_indices=scout['validation_indices'],
        full_indices=scout['full_indices'],full_blocks=scout['full_blocks'],timing_repeats=2,
        preflight_indices=[scout['validation_indices'][0],scout['validation_indices'][-1]],
        selected_plan=chosen['plan'],selection_id=chosen['id'],created=time.time(),
        source_sha256={'experiments/'+name:hashlib.sha256((repo/'experiments'/name).read_bytes()).hexdigest() for name in names})
    assert not set(full['full_indices']) & set(full['calibration_indices']+full['validation_indices'])
    write(root/'FULL_CONTRACT.json',full)
    stage(root,'preflight',a.python)
    checks=[]
    for gpu in [0,1]:
        rows=[json.loads(line) for line in (root/f'preflight_gpu{gpu}'/'results.jsonl').read_text().splitlines()]
        assert len(rows)==1 and rows[0]['controls_passed'];checks.extend(rows)
    write(root/'PREFLIGHT_AUDIT.json',dict(passed=True,cases=2,source_sha256=full['source_sha256'],
        selected_policy_matches_offline=True,actual_nfe_matches_accounting=True,finished=time.time()))
    # Preserve only probe payloads directly used by the selected preflight.
    keep={f"{i:04d}_{chosen['plan']['cheap']['seed_mode']}_b00.json" for i in full['preflight_indices']}
    for path in (root/'probes').glob('*.json'):
        if path.name not in keep:path.unlink()
    for gpu in [0,1]:(root/f'gpu{gpu}_probe.log').unlink(missing_ok=True)
    write(root/'FULL_STARTED.json',dict(started=time.time(),selection_id=chosen['id'],purpose=purpose,allowed_physical_gpus=[0,1]))
    stage(root,'full',a.python);report=summary(root,final=True)
    write(root/'FULL_COMPLETE.json',dict(passed=True,cases=report['cases'],episodes=report['episodes'],finished=time.time()))
    for phase in ['preflight','full']:
        for gpu in [0,1]:(root/f'{phase}_gpu{gpu}'/'run.log').unlink(missing_ok=True)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        import sys,traceback
        if '--root' in sys.argv:
            r=Path(sys.argv[sys.argv.index('--root')+1]);write(r/'FAILURE.json',dict(error=repr(exc),time=time.time()))
        traceback.print_exc();raise
