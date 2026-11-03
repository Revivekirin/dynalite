"""CPU-only final Gate 1 figures and explicitly limited post-hoc aggregation."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from value_budget_aloha import native_cpu_aggregate

MODES=['value_permutation','auxiliary_swap','joint']
LABELS=['Value 좌표만 재배열','보조 noisy 입력만 교체','두 개입 함께']
COLORS=['#287f73','#407fa8','#8463a4']


def partial_aggregation(rows,contract):
    source={}
    for path in Path(contract['source_run']).glob('full_part*/seed_values.jsonl'):
        for line in path.read_text().splitlines():
            r=json.loads(line);source[r['index']]=r
    cases={(r['index'],r['candidate'],r['future_member']):r for r in rows}
    aggregate=native_cpu_aggregate(contract['vendor'])
    def score(raw):return float(aggregate([torch.tensor([v],dtype=torch.float32) for v in raw],'majority_mean')[0])
    out={}
    for mode in MODES:
        obs=defaultdict(list)
        for index in contract['indices']:
            for block in [0,1]:
                raw=[c['seed_blocks'][str(block)]['raw_values'] for c in source[index]['candidates']]
                before=np.array([score(v) for v in raw])
                stored=[c['seed_blocks'][str(block)]['score'] for c in source[index]['candidates']]
                assert before.argmax()==int(np.argmax(stored))
                for donor in range(2,8):
                    after=before.copy()
                    for candidate in [0,4]:
                        changed=list(raw[candidate])
                        for member in range(3):
                            group=next(g for g in cases[(index,candidate,member)]['terminal'] if g['anchor_block']==block)
                            changed[member*5+4]=next(v['value'] for v in group['modes'][mode] if v['donor_block']==donor)
                        after[candidate]=score(changed)
                    obs[index].append(bool(before.argmax()!=after.argmax()))
        all_cases=[v for values in obs.values() for v in values]
        out[mode]=dict(observations=len(obs),scenarios=len(all_cases),changed_scenarios=sum(all_cases),
                       fraction_changed=float(np.mean(all_cases)),observations_any_change=sum(any(v) for v in obs.values()))
    return dict(posthoc=True,baseline_argmax_matches_stored=True,results=out,
        scope='Only candidate 0 and 4, their fifth value draw for each of 3 futures (3/15). Other values unchanged. Constructed partial replacement, not a fitted-law test, full-planner replay, or success rate.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--font',type=Path,required=True)
    a=p.parse_args();root=a.run;torch.set_num_threads(2)
    report=json.loads((root/'REPORT.json').read_text());contract=json.loads((root/'CONTRACT.json').read_text())
    assert report['complete'] and json.loads((root/'FULL_COMPLETE.json').read_text())['passed']
    rows=[]
    for name,sha in sorted(report['raw_sha256'].items()):
        raw=(root/name/'gate1.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
        rows.extend(json.loads(line) for line in raw.splitlines())
    assert len(rows)==360 and len({r['index'] for r in rows})==60
    summary=dict(source_raw_sha256=report['raw_sha256'],observations=60,cases=360,
                 max_input_mean_drift64=max(r['max_mean_drift64'] for r in rows),modes={})
    for mode in MODES:
        byobs=defaultdict(list);bycontext=[];all_groups=[]
        for row in rows:
            current=[]
            for group in row['terminal']:
                values=[group['baseline']['value']]+[v['value'] for v in group['modes'][mode]]
                preclip=[group['baseline']['preclip']]+[v['preclip'] for v in group['modes'][mode]]
                assert values==preclip  # No observed counterexample is created/hidden by clipping.
                lower=(max(values)-min(values))/2
                current.append(lower);all_groups.append(lower);byobs[row['index']].append(lower)
            bycontext.append(max(current))
        maxima=[max(v) for _,v in sorted(byobs.items())]
        target=report['primary'][mode]['value']
        assert np.median(maxima)==target['median_observation_max'] and np.quantile(maxima,.95)==target['p95_observation_max']
        summary['modes'][mode]=dict(observation_maxima=maxima,context_maxima=bycontext,anchor_bounds=all_groups,
            contexts_exceed_epsilon=sum(v>contract['epsilon'] for v in bycontext),
            anchor_groups_exceed_epsilon=sum(v>contract['epsilon'] for v in all_groups),
            median_observation_max=float(np.median(maxima)),p95_observation_max=float(np.quantile(maxima,.95)))
    diagnostic=partial_aggregation(rows,contract)
    (root/'PARTIAL_AGGREGATION_DIAGNOSTIC.json').write_text(json.dumps(diagnostic,indent=2)+'\n')

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(a.font));family=font_manager.FontProperties(fname=a.font).get_name()
    bold=a.font.with_name('NotoSansKR-Bold.ttf')
    if bold.exists():font_manager.fontManager.addfont(str(bold))
    plt.rcParams.update({'font.family':family,'font.size':12,'axes.unicode_minus':False,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titlesize':18,'axes.titleweight':'bold','figure.facecolor':'white',
        'savefig.facecolor':'white','svg.fonttype':'path','pdf.fonttype':42})
    out=root/'figures';out.mkdir(exist_ok=True)
    def save(fig,stem):
        for suffix in ['png','svg']:fig.savefig(out/f'{stem}.{suffix}',dpi=190,bbox_inches='tight',pad_inches=.18)
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,5.4));fig.subplots_adjust(left=.24,right=.97,bottom=.27,top=.80)
    arrays=[np.array(summary['modes'][m]['observation_maxima'])*10000 for m in MODES]
    boxes=ax.boxplot(arrays,vert=False,positions=[3,2,1],widths=.38,patch_artist=True,showfliers=False,
        medianprops={'color':'#172c3c','linewidth':2})
    rng=np.random.default_rng(51103)
    for y,values,color,box in zip([3,2,1],arrays,COLORS,boxes['boxes']):
        box.set_facecolor(color);box.set_alpha(.18)
        ax.scatter(values,y+rng.uniform(-.12,.12,len(values)),color=color,s=17,alpha=.65,zorder=3)
        ax.text(float(np.median(values)),y+.25,f'중앙값 {np.median(values):.2f}',fontsize=11,color=color,ha='center')
    ax.axvline(1,color='#bc4242',linestyle='--',linewidth=1.7,label='사전 기준 ε = 0.0001')
    ax.set_yticks([3,2,1],LABELS);ax.set(xlim=(0,18.5),ylim=(.55,3.65),xlabel=r'동일 평균에서 피할 수 없는 오차 하한 R/2 ($\times 10^{-4}$)')
    ax.grid(axis='x',color='#e3e7eb');ax.set_axisbelow(True);ax.legend(loc='upper right',fontsize=10,frameon=False)
    fig.suptitle('같은 Value 평균이어도 최종 결과가 달라짐',x=.04,ha='left',y=.98,fontsize=19,fontweight='bold')
    fig.text(.04,.12,'각 점: 관측 하나의 최대값 · 후보 2개 × 미래 3개 × 기준 잡음 2개에서 최대',fontsize=10,color='#52606d')
    fig.text(.04,.065,'같은 미래·초기 평균·σ=80을 유지한 개입 후, 원래 5-step을 끝까지 재실행',fontsize=10,color='#52606d')
    fig.text(.04,.015,'관측 60개 · R은 같은 평균의 출력 범위 · 실제 행동 오류율이나 성공률이 아님',fontsize=10,color='#52606d')
    save(fig,'gate1_terminal_mean_counterexamples')

    eps=contract['epsilon_sweep'];fig,ax=plt.subplots(figsize=(9,5.3));fig.subplots_adjust(left=.10,right=.97,bottom=.25,top=.78)
    x=np.arange(3);width=.24
    for j,(mode,label,color) in enumerate(zip(MODES,LABELS,COLORS)):
        v=np.array(summary['modes'][mode]['observation_maxima'])
        rates=np.array([np.mean(v>e)*100 for e in eps])
        bars=ax.bar(x+(j-1)*width,rates,width,color=color,label=label)
        for bar,rate in zip(bars,rates):
            ax.text(bar.get_x()+bar.get_width()/2,rate+2,f'{rate:.1f}%',ha='center',fontsize=11)
    ax.set_xticks(x,['0.0001\n사전 기준','0.0005','0.001'])
    ax.set(ylim=(0,115),yticks=[0,25,50,75,100],xlabel='허용 오차 ε',ylabel='반례가 하나 이상 있는 관측 (%)')
    ax.grid(axis='y',color='#e3e7eb');ax.set_axisbelow(True);ax.legend(loc='upper center',bbox_to_anchor=(.5,1.17),ncol=3,frameon=False,fontsize=10)
    fig.suptitle('허용 오차를 바꾸면 반례 비율도 달라짐',x=.04,ha='left',y=.98,fontsize=19,fontweight='bold')
    fig.text(.04,.09,'관측별 최대 R/2가 ε를 초과한 비율 · 같은 관측 60개 · 원래 5-step 완료 후',fontsize=10,color='#52606d')
    fig.text(.04,.03,'ε에서 반례가 없다는 것만으로, 모든 입력의 정확도나 행동 선택 유지를 보장하지 않음',fontsize=10,color='#52606d')
    save(fig,'gate1_tolerance_sensitivity')
    summary['partial_aggregation']=diagnostic
    summary['figures']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')}
    (out/'FIGURE_DATA.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({'figures':list(summary['figures']),'input_mean_drift64':summary['max_input_mean_drift64'],
        'context_counterexamples':{m:summary['modes'][m]['contexts_exceed_epsilon'] for m in MODES},'posthoc':diagnostic['results']}))


if __name__=='__main__':main()
