"""Durable four-GPU launcher; dummy GPU<number> processes are reclaimable."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

from prepare_aloha import write


def available_gpus(owned):
    mapping={u.strip():int(g) for g,u in (line.split(",") for line in subprocess.check_output(
        ["nvidia-smi","--query-gpu=index,uuid","--format=csv,noheader"],text=True).splitlines())}
    rows=subprocess.check_output(["nvidia-smi","--query-compute-apps=gpu_uuid,pid,process_name","--format=csv,noheader"],text=True)
    blocked=set()
    for line in rows.splitlines():
        uuid,pid,name=(x.strip() for x in line.split(",",2))
        if int(pid) in owned or (name.startswith("GPU") and name[3:].isdigit()):
            continue
        if uuid in mapping:
            blocked.add(mapping[uuid])
    return [g for g in mapping.values() if g not in blocked]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--root",type=Path,required=True)
    ap.add_argument("--configs",type=Path,required=True)
    ap.add_argument("--python",required=True)
    ap.add_argument("--phase",choices=["smoke","full"],required=True)
    args=ap.parse_args()
    root=args.root.resolve();root.mkdir(parents=True,exist_ok=True)
    lock=(root/f"{args.phase}.lock").open("w")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if args.phase=="full":
        gate=json.loads((root/"SMOKE_AUDIT.json").read_text())
        assert gate["passed"], "Smoke gate not passed"
        source=Path(__file__).with_name("aloha_study.py")
        import hashlib
        assert gate["source_sha256"]==hashlib.sha256(source.read_bytes()).hexdigest(), "Worker changed after smoke"
    configs=sorted(args.configs.glob(f"{args.phase}_part*.json"))
    assert len(configs)==4
    active={};finished={};start=time.time();last_report=0
    script=Path(__file__).with_name("aloha_study.py").resolve()
    while True:
        for part,(proc,log,gpu,started) in list(active.items()):
            rc=proc.poll()
            if rc is not None:
                log.close()
                out=root/f"{args.phase}_part{part}"
                ok=rc==0 and (out/"COMPLETE.json").exists()
                write(out/"EXIT.json",dict(returncode=rc,passed=ok,gpu=gpu,pid=proc.pid,elapsed_s=time.time()-started))
                finished[part]=ok
                del active[part]
                print("FINISHED",part,rc,flush=True)
        free=available_gpus({p.pid for p,_,_,_ in active.values()})
        used={g for _,_,g,_ in active.values()}
        for part,config in enumerate(configs):
            if part in active or part in finished:
                continue
            out=root/f"{args.phase}_part{part}"
            if (out/"EXIT.json").exists():
                old=json.loads((out/"EXIT.json").read_text())
                if old.get("passed") and (out/"COMPLETE.json").exists():
                    finished[part]=True
                    continue
                raise RuntimeError(f"Inspect previous failure and remove its EXIT.json before explicit resume: {out}")
            slots=[g for g in free if g not in used]
            if not slots:
                break
            gpu=slots[0];used.add(gpu)
            out.mkdir(parents=True,exist_ok=True)
            env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS="4",PYTHONUNBUFFERED="1",WANDB_MODE="disabled",
                       TOKENIZERS_PARALLELISM="false",TF_CPP_MIN_LOG_LEVEL="3",LOGURU_LEVEL="WARNING")
            log=(out/"run.log").open("w")
            proc=subprocess.Popen([args.python,str(script),"--config",str(config.resolve()),"--output",str(out)],
                                  env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            active[part]=(proc,log,gpu,time.time())
            write(out/"START.json",dict(pid=proc.pid,gpu=gpu,started=time.time()))
            print("START",part,gpu,proc.pid,flush=True)
        state=[]
        for part,(proc,_,gpu,started) in active.items():
            path=root/f"{args.phase}_part{part}"/"STATE.json"
            progress=json.loads(path.read_text()) if path.exists() else {}
            state.append(dict(part=part,pid=proc.pid,gpu=gpu,elapsed_s=time.time()-started,progress=progress))
        write(root/f"{args.phase.upper()}_STATUS.json",dict(phase=args.phase,pid=os.getpid(),updated=time.time(),
              elapsed_s=time.time()-start,finished=finished,active=state))
        if args.phase=="full" and time.time()-last_report>120:
            from report_aloha import summarize
            summarize(root)
            last_report=time.time()
        if len(finished)==4 and not active:
            passed=all(finished.values())
            if passed and args.phase=="full":
                from report_aloha import summarize
                summarize(root,final=True)
            write(root/f"{args.phase.upper()}_COMPLETE.json",dict(passed=passed,elapsed_s=time.time()-start,finished=time.time()))
            if not passed:
                raise SystemExit(1)
            break
        time.sleep(15)


if __name__=="__main__":
    main()
