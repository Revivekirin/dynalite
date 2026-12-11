"""Replay the original case on one GPU, checking all winners before publishing."""
from pathlib import Path
import argparse, json, os, traceback
from types import SimpleNamespace
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rc_protocol import PLANS
from rc_worker import RobotWorker
from robocasa_schedule_search import Study

ROOT=Path(__file__).resolve().parent
CHECKPOINT=Path(os.environ["RC_PINNED_EVAL_CHECKPOINT"])
T5=Path(os.environ["CASE_T5"])
FIELDS=dict(config="cosmos_predict2_2b_480p_robocasa_50_demos_per_task__inference",
    config_file="cosmos_policy/config/config.py",ckpt_path=str(CHECKPOINT),
    dataset_stats_path=str(CHECKPOINT.parent/"robocasa_dataset_statistics.json"),
    t5_text_embeddings_path=str(CHECKPOINT.parent/"robocasa_t5_embeddings.pkl"),
    use_variance_scale=False,use_jpeg_compression=True,flip_images=True,randomize_seed=False,
    deterministic=True,seed=195,use_wandb=False,chunk_size=32,num_open_loop_steps=16)
MODES=("naive","value","future","joint")
NAMES={"naive":"Naive","value":"Value-only","future":"Future-only","joint":"Joint"}

def read(path):
    return json.loads(path.read_text())

def put(path, obj):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(obj,allow_nan=False,indent=2)+'\n')
    temp.replace(path)

def sheet(folder, case, scores):
    font=ImageFont.truetype(str(ROOT/'DejaVuSans.ttf'),17)
    small=ImageFont.truetype(str(ROOT/'DejaVuSans.ttf'),14)
    canvas=Image.new('RGB',(760,592),'white');draw=ImageDraw.Draw(canvas)
    candidate=case["winners"]["naive"]
    draw.text((12,8),f'{case["task"]}   /   fixed action A{candidate+1}',fill='#223c4c',font=font)
    for col,s in enumerate(['Recorded input','Future 1','Future 2','Future 3']):
        draw.text((12+col*188,42),s,fill='#405562',font=small)
    for row,mode in enumerate(['naive','joint']):
        y=72+row*165
        for col in range(4):
            if col==0 and row==1:continue
            p=folder/('observation.png' if col==0 else f'{mode}-f{col}-secondary.png')
            with Image.open(p) as im:canvas.paste(im.resize((142,142)),(12+188*col,y))
        if row==1:
            draw.text((12,y+20),'Joint futures',font=font,fill='#14665f')
            draw.text((12,y+56),'Same candidate',font=small,fill='#405562')
            draw.text((12,y+79),'and noise draws',font=small,fill='#405562')
    draw.text((12,407),'Top row: futures shared by Naive and Value-only. Rows use the same camera.',font=small,fill='#405562')
    ids=case['finalists']
    for col,c in enumerate(ids):draw.text((181+col*123,439),f'A{c+1}',font=small,fill='#405562')
    draw.text((680,439),'Winner',font=small,fill='#405562')
    for idx,mode in enumerate(MODES):
        y=461+idx*29;w=case['winners'][mode]
        draw.text((12,y),NAMES[mode],font=small,fill='#223c4c')
        for j,k in enumerate(ids):draw.text((165+j*123,y),f'{scores[str(k)][mode]["aggregate"]:.5f}',font=small,fill='#14665f' if k==w else '#405562')
        draw.text((685,y),f'A{w+1}',font=small,fill='#14665f')
    canvas.save(folder/'case.png')

def decode(worker,candidate,branch,draw):
    action=worker.actions[candidate];latent=worker.future(candidate,branch,draw)
    idx=action['latent_indices']
    return worker.cosmos.get_future_images_from_generated_samples(
        worker.model,latent.clone(),worker.cfg,action['orig_clean_latent_frames'],[0,1,5,6],
        idx['future_wrist_image_latent_idx'],-1,idx['future_image_latent_idx'],idx['future_image2_latent_idx'])

def extract(worker,study,folder):
    meta=read(folder/'archive.json')
    plans={key:PLANS[name] for key,name in meta['methods'].items()}
    assert plans['value'].future==plans['naive'].future
    scores={};screen={};c0=meta['winners']['naive']
    with np.load(folder/'capture.npz',allow_pickle=False) as capture:
        obs={k:capture[k] for k in ('primary_image','secondary_image','wrist_image','proprio')}
        archived=capture['actions'];stored=json.loads(capture['meta'].item())
        assert stored['decision_seed']==meta['ref_seed'] and stored['finalists']==meta['finalists']
        Image.fromarray(obs['secondary_image']).save(folder/'observation.png')
        embedding=study.embed(meta['instruction'])
        for rank in range(4):
            worker.ids=(rank,rank+4)
            estimates,actions,_=worker.start(obs,meta['ref_seed'],embedding)
            screen.update({c:float(v) for c,v in estimates.items()})
            for c, a in actions.items():np.testing.assert_array_equal(a,archived[c])
            c,=[i for i in meta['finalists'] if i%4==rank]
            scores[str(c)]={}
            for mode,plan in plans.items():
                draws=[worker.part(c,j,f,v) for j,(f,v) in enumerate(zip(plan.future,plan.value))]
                all_values=[x for atom in draws for x in atom]
                agg=worker.study.aggregate(all_values)
                scores[str(c)][mode]={'draws':[[float(s.item()) for s in atom] for atom in draws],'aggregate':float(agg)}
            if c==c0:
                for mode in ['naive','joint']:
                    for j,draw in enumerate(plans[mode].future):
                        images=decode(worker,c,j,draw)
                        for camera,key in [('primary','future_image'),('secondary','future_image2'),('wrist','future_wrist_image')]:
                            a=np.asarray(images[key])[0]
                            assert a.ndim==3 and a.shape[-1]==3 and a.dtype==np.uint8
                            Image.fromarray(a).save(folder/f'{mode}-f{j+1}-{camera}.png')
    order=sorted(screen,key=lambda i:(-screen[i],i));seen=set();finalists=[]
    for i in order:
        if i%4 not in seen:finalists.append(i);seen.add(i%4)
    assert finalists==meta['finalists'],(finalists,meta['finalists'])
    for mode in MODES:
        winner=max(finalists,key=lambda i:scores[str(i)][mode]['aggregate'])
        if winner!=meta['winners'][mode]:raise RuntimeError(f'{mode}: {winner=} differs from archived winner')
    appearance={}
    for cam in ('primary','secondary','wrist'):
        def pixels(mode,j):
            with Image.open(folder/f'{mode}-f{j}-{cam}.png') as im:
                return np.asarray(im,dtype=np.float32)
        for j,(original,compressed) in enumerate(zip(plans['naive'].future,plans['joint'].future),1):
            if original==compressed:
                np.testing.assert_array_equal(pixels('naive',j),pixels('joint',j))
        appearance[cam]={'native_pair_'+str(a)+str(b):float(np.abs(pixels('naive',a)-pixels('naive',b)).mean()/255)
                         for a,b in [(1,2),(1,3),(2,3)]}
        appearance[cam]['native_vs_joint_future3']=float(np.abs(pixels('naive',3)-pixels('joint',3)).mean()/255)
    sheet(folder,meta,scores)
    put(folder/'verified.json',dict(archive=meta,display_candidate=c0,scores=scores,verified_action_chunks=8,
                                   verified_winners=list(MODES),camera='secondary',value_only_reuses_native_futures=True,
                                   mean_absolute_rgb_difference_0_to_1=appearance))

def main():
    args=argparse.ArgumentParser();args.add_argument('--preflight',action='store_true');mode=args.parse_args()
    folders=sorted((ROOT/'cases').iterdir(),key=lambda f:('TurnSinkSpout' not in f.name,f.name))
    for folder in folders:
        m=read(folder/'archive.json')
        with np.load(folder/'capture.npz',allow_pickle=False) as shot:
            assert json.loads(shot["meta"].item())['winner']==m['winners']['naive']
            assert shot['actions'].shape==(8,32,7)
        assert all(k in PLANS for k in m['methods'].values())
    for k in ('ckpt_path','dataset_stats_path','t5_text_embeddings_path','config_file'):assert Path(FIELDS[k]).is_file(),k
    assert (T5/'config.json').is_file()
    ImageFont.truetype(str(ROOT/'DejaVuSans.ttf'),14)
    if mode.preflight:return print('Preflight passed for',len(folders),'archives',flush=True)
    import torch
    with torch.inference_mode():
        study=Study(SimpleNamespace(),FIELDS,None,T5)
        worker=RobotWorker(0,FIELDS)
        errors={}
        for folder in folders:
            if (folder/'verified.json').is_file():continue
            try:extract(worker,study,folder)
            except Exception:
                errors[folder.name]=traceback.format_exc()
                print(errors[folder.name],flush=True)
        if errors:
            put(ROOT/'errors.json',errors)
            raise RuntimeError(f'{len(errors)} replay(s) failed; inspect errors.json')
    put(ROOT/'done.json',{'cases':[f.name for f in folders],'verified':len(folders)})
if __name__=='__main__':main()
