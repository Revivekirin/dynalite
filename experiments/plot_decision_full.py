"""Audit and plot completed held-out decision screening, without GPU inference."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True)
    p.add_argument('--font',type=Path,required=True);a=p.parse_args();root=a.root
    contract=json.loads((root/'FULL_CONTRACT.json').read_text())
    report=json.loads((root/'FULL_REPORT.json').read_text())
    assert report['complete'] and json.loads((root/'FULL_COMPLETE.json').read_text())['passed']
    repo=Path(__file__).resolve().parent.parent
    for name,digest in contract['source_sha256'].items():
        assert hashlib.sha256((repo/name).read_bytes()).hexdigest()==digest
    rows=[]
    for part,digest in sorted(report['raw_sha256'].items()):
        path=root/part/'results.jsonl';raw=path.read_bytes()
        assert raw.endswith(b'\n') and hashlib.sha256(raw).hexdigest()==digest
        assert json.loads((root/part/'EXIT.json').read_text())['passed']
        assert json.loads((root/part/'COMPLETE.json').read_text())['passed']
        rows.extend(json.loads(line) for line in raw.splitlines())
    rows.sort(key=lambda r:(contract['full_indices'].index(r['index']),r['block']))
    expected={(i,b) for i in contract['full_indices'] for b in contract['full_blocks']}
    assert len(rows)==160 and {(r['index'],r['block']) for r in rows}==expected
    assert len({r['episode'] for r in rows})==40
    assert not set(contract['full_indices'])&set(contract['calibration_indices']+contract['validation_indices'])
    misses=[];native_losses=[]
    for row in rows:
        b,s=row['baseline'],row['selected'];assert row['controls_passed'] and row['physical_gpu'] in [0,1]
        assert b['nfe']==336 and s['nfe']==180 and b['selected']==int(np.argmax(b['scores']))
        keep=s['refined_candidates'];assert len(keep)==4 and s['selected'] in keep
        assert all(s['refined_scores'][i]==b['scores'][i] for i in keep)
        assert row['matched_native']==(b['selected']==s['selected'])
        loss=b['scores'][b['selected']]-b['scores'][s['selected']];native_losses.append(loss)
        if not row['matched_native']:
            assert b['selected'] not in keep
            order=np.argsort(-np.array(s['cheap_scores']),kind='stable').tolist()
            misses.append(dict(index=row['index'],episode=row['episode'],task=row['task'],block=row['block'],
                cheap_rank=order.index(b['selected'])+1,native_score_loss=loss))
    baseline=np.array([np.median([t['baseline_seconds'] for t in r['timings']]) for r in rows])
    selected=np.array([np.median([t['selected_seconds'] for t in r['timings']]) for r in rows])
    match=np.array([r['matched_native'] for r in rows],dtype=float)
    assert np.mean(match)==report['matched_native']
    assert np.median(baseline)==report['baseline_value_median_s']
    assert np.median(selected)==report['selected_value_median_s']
    speed=baseline/selected;assert np.median(speed)==report['median_paired_value_speedup']
    # Four fixed seed blocks per episode. Resample episodes, not 160 independent cases.
    rng=np.random.default_rng(20261104);draw=rng.integers(0,40,(10000,40))
    accuracy_samples=match.reshape(40,4).mean(1)[draw].mean(1)
    speed_samples=np.median(speed.reshape(40,4)[draw].reshape(10000,160),axis=1)
    refdiff=np.array([float(r['selected_reference_match'])-float(r['baseline_reference_match']) for r in rows])
    ref_samples=refdiff.reshape(40,4).mean(1)[draw].mean(1)
    source={}
    for path in Path(contract['source_run']).glob('full_part*/seed_values.jsonl'):
        raw=path.read_bytes();assert hashlib.sha256(raw).hexdigest()==contract['source_raw_sha256'][path.parent.name]
        for line in raw.splitlines():
            r=json.loads(line);source[r['index']]=r
    development_episodes={source[i]['episode'] for i in contract['calibration_indices']+contract['validation_indices']}
    assert not development_episodes&{r['episode'] for r in rows}
    for row in rows:
        reference=np.array([[c['seed_blocks'][str(k)]['score'] for c in source[row['index']]['candidates']] for k in range(2,8)]).mean(0)
        assert row['reference_choice']==int(reference.argmax())
        assert row['baseline_reference_match']==(row['baseline']['selected']==int(reference.argmax()))
        assert row['selected_reference_match']==(row['selected']['selected']==int(reference.argmax()))
    task_order=list(dict.fromkeys(r['task'] for r in rows));task_metrics={}
    for task in task_order:
        rr=[r for r in rows if r['task']==task]
        task_metrics[task]=dict(cases=len(rr),matched=sum(r['matched_native'] for r in rr),
            different=sum(not r['matched_native'] for r in rr))
    data=dict(cases=160,episodes=40,matched=int(sum(match)),different=len(misses),
        episodes_with_any_difference=len({m['episode'] for m in misses}),
        matched_native=float(np.mean(match)),episode_bootstrap_accuracy_95ci=np.quantile(accuracy_samples,[.025,.975]).tolist(),
        median_paired_value_speedup=float(np.median(speed)),episode_bootstrap_speedup_95ci=np.quantile(speed_samples,[.025,.975]).tolist(),
        baseline_median_s=float(np.median(baseline)),selected_median_s=float(np.median(selected)),
        median_time_reduction_fraction=float(1-np.median(selected)/np.median(baseline)),
        native_nfe=336,selected_nfe=180,nfe_reduction_fraction=1-180/336,
        native_loss_mean=float(np.mean(native_losses)),native_loss_max=float(max(native_losses)),
        reference_agreement_difference=float(np.mean(refdiff)),reference_difference_episode_bootstrap_95ci=np.quantile(ref_samples,[.025,.975]).tolist(),
        miss_ranks=dict(Counter(m['cheap_rank'] for m in misses)),misses=misses,tasks=task_metrics,
        raw_sha256=report['raw_sha256'],refined_native_scores_bit_exact=True,full_episodes_disjoint_from_development=True,
        scope='Fixed actions/futures, actual paired same-GPU value-stage timing, two repeats/case; 40-episode bootstrap conditional on four fixed noise blocks. No full-planner E2E or robot success claim.')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    font_manager.fontManager.addfont(str(a.font));bold=a.font.with_name('NotoSansKR-Bold.ttf')
    if bold.exists():font_manager.fontManager.addfont(str(bold))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=a.font).get_name(),'font.size':11,
        'axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'figure.facecolor':'white',
        'savefig.facecolor':'white','svg.fonttype':'path'})
    out=root/'figures';out.mkdir(exist_ok=True)
    def save(fig,stem):
        for ext in ['png','svg']:fig.savefig(out/f'{stem}.{ext}',dpi=190,bbox_inches='tight',pad_inches=.2)
        plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10.5,4.5),gridspec_kw={'width_ratios':[1.55,1]})
    fig.subplots_adjust(left=.13,right=.97,bottom=.24,top=.72,wspace=.50)
    for ax,values,xlabel in [(axes[0],[np.median(baseline),np.median(selected)],'Value 평가 시간 (초)'),
                             (axes[1],[336,180],'실제 모델 호출 수')]:
        ax.barh([1,0],values,height=.48,color=['#87939d','#287f73'])
        for y,value in zip([1,0],values):
            label=f'{value:.2f}초' if ax==axes[0] else str(int(value))
            ax.text(value+max(values)*.025,y,label,va='center',fontsize=13,fontweight='bold')
        ax.set_yticks([1,0],['원래 방식','상위 4개 평가']);ax.set_xlabel(xlabel)
        ax.set_xlim(0,max(values)*1.28);ax.set_ylim(-.6,1.65);ax.grid(axis='x',color='#e4e8eb');ax.set_axisbelow(True)
    fig.suptitle('Value 평가 시간 약 46% 단축',x=.025,y=.99,ha='left',fontsize=19,fontweight='bold')
    fig.text(.025,.83,f'실측 {np.median(baseline):.2f}초 → {np.median(selected):.2f}초 · 같은 조건끼리 비교한 속도 중앙값 {np.median(speed):.2f}배',fontsize=12,color='#287f73')
    fig.text(.025,.10,'40개 episode × 새 잡음 4개 = 160조건 · 같은 GPU에서 원본/제안을 번갈아 2회 측정',fontsize=10,color='#52606d')
    fig.text(.025,.035,'행동·미래를 고정한 Value 평가만 측정. 전체 planner가 1.85배 빨라졌다는 의미는 아님.',fontsize=10,color='#52606d')
    save(fig,'decision_full_value_latency')
    grid=match.reshape(40,4).T
    fig,ax=plt.subplots(figsize=(11,4.6));fig.subplots_adjust(left=.09,right=.98,bottom=.30,top=.70)
    ax.imshow(grid,aspect='auto',interpolation='nearest',cmap=ListedColormap(['#c76666','#4d9589']),vmin=0,vmax=1)
    ax.set_xticks(np.arange(-.5,40,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
    ax.grid(which='minor',color='white',linewidth=1.4);ax.tick_params(which='both',length=0)
    ax.set_yticks(range(4),['새 잡음 1','새 잡음 2','새 잡음 3','새 잡음 4'])
    task_labels={'fold shirt':'셔츠 접기','put brown chicken wing on plate':'닭날개를 접시에','put candies in bowl':'사탕을 그릇에',
        'put candy in bag':'사탕을 봉지에','put purple eggplant on plate':'가지를 접시에'}
    centers=[];labels=[]
    for task in task_order:
        cols=[i for i,index in enumerate(contract['full_indices']) if source[index]['task']==task]
        centers.append(float(np.mean(cols)));labels.append(task_labels[task])
        if min(cols)>0:ax.axvline(min(cols)-.5,color='white',linewidth=4)
    ax.set_xticks(centers,labels);ax.set_xlabel('각 열은 서로 다른 episode 하나',labelpad=15)
    fig.suptitle('원래 행동 선택 94.4% 유지',x=.025,y=.99,ha='left',fontsize=19,fontweight='bold')
    fig.text(.025,.83,'같은 선택 151 / 160조건 · 다른 선택 9조건, 8개 episode에서 발생',fontsize=12,color='#52606d')
    fig.legend(handles=[Patch(color='#4d9589',label='원래와 같은 선택'),Patch(color='#c76666',label='다른 선택')],
        loc='upper right',bbox_to_anchor=(.98,.79),ncol=2,frameon=False,fontsize=10)
    fig.text(.025,.025,'행동 선택 차이의 표시이며 로봇 실패의 표시가 아님. 같은 episode의 잡음 반복은 독립 표본이 아님.',fontsize=10,color='#52606d')
    save(fig,'decision_full_choice_agreement')
    data['figures']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')}
    (out/'FIGURE_DATA.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps({k:data[k] for k in ['matched','different','episodes_with_any_difference','episode_bootstrap_accuracy_95ci',
        'median_paired_value_speedup','episode_bootstrap_speedup_95ci','miss_ranks','reference_difference_episode_bootstrap_95ci']}))


if __name__=='__main__':main()
