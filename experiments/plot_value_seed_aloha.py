"""Reproduce Korean research-note figures from audited, completed CPU artifacts."""
import argparse
import hashlib
from itertools import combinations
import json
from pathlib import Path
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--font',type=Path,required=True)
    a=p.parse_args();root=a.run;report=json.loads((root/'REPORT.json').read_text())
    assert report['complete'] and json.loads((root/'FULL_COMPLETE.json').read_text())['passed']
    rows=[]
    for name,sha in sorted(report['raw_sha256'].items()):
        raw=(root/name/'seed_values.jsonl').read_bytes();assert hashlib.sha256(raw).hexdigest()==sha
        rows.extend(json.loads(x) for x in raw.splitlines())
    rows.sort(key=lambda r:r['index']);assert len(rows)==60 and len({r['episode'] for r in rows})==60
    all_distances=[];changed_distances=[];changed_counts=[];zero_blocks=0
    groups=list(combinations(range(8),4));pairs=[(x,y) for x in groups for y in groups if x<y and set(x).isdisjoint(y)]
    assert len(pairs)==35
    per_row_stability=[]
    for row in rows:
        scores=np.array([[c['seed_blocks'][str(k)]['score'] for c in row['candidates']] for k in range(8)])
        zero_blocks+=int(np.all(scores==0,axis=1).sum())
        dist=np.array(row['action_pairwise_normalized_rms']);all_distances.append(float(np.median(dist[np.triu_indices(8,1)])))
        changed=[];equal=[]
        for x,y in pairs:
            i=int(scores[list(x)].mean(0).argmax());j=int(scores[list(y)].mean(0).argmax());equal.append(i==j)
            if i!=j:changed.append(float(dist[i,j]))
        per_row_stability.append(float(np.mean(equal)));changed_counts.append(len(changed))
        if changed:changed_distances.append(float(np.median(changed)))
    assert np.mean(per_row_stability)==report['stability']['4']['mean_agreement']
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    font_manager.fontManager.addfont(str(a.font));name=font_manager.FontProperties(fname=a.font).get_name()
    bold=a.font.with_name('NotoSansKR-Bold.ttf')
    if bold.exists():font_manager.fontManager.addfont(str(bold))
    plt.rcParams.update({'font.family':name,'font.size':12,'axes.unicode_minus':False,'axes.spines.top':False,
        'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':18,'axes.labelsize':12,
        'figure.facecolor':'white','savefig.facecolor':'white','svg.fonttype':'path','pdf.fonttype':42})
    out=root/'figures';out.mkdir(exist_ok=True)
    def save(fig,stem):
        for ext in ['png','svg']:fig.savefig(out/f'{stem}.{ext}',dpi=190,bbox_inches='tight',pad_inches=.18)
        plt.close(fig)

    x=np.array([1,2,4]);mean=np.array([report['stability'][str(i)]['mean_agreement'] for i in x])*100
    ci=np.array([report['stability'][str(i)]['observation_bootstrap_95ci'] for i in x])*100
    fig,ax=plt.subplots(figsize=(8.3,4.8));fig.subplots_adjust(bottom=.25,top=.83,left=.11,right=.96)
    ax.fill_between(x,ci[:,0],ci[:,1],color='#d9ebe8',alpha=.85)
    ax.errorbar(x,mean,yerr=np.stack([mean-ci[:,0],ci[:,1]-mean]),fmt='o-',color='#176f65',linewidth=2.6,markersize=8,capsize=5)
    for i,y in zip(x,mean):ax.annotate(f'{y:.1f}%',(i,y),xytext=(0,14),textcoords='offset points',ha='center',fontweight='bold',fontsize=15)
    ax.set(ylim=(0,100),xlim=(.75,4.25),xticks=x,yticks=[0,25,50,75,100],xlabel='각 그룹에서 평균낼 value 잡음 묶음 수',ylabel='두 그룹의 선택 일치율 (%)')
    ax.grid(axis='y',color='#e3e7eb');ax.set_axisbelow(True)
    fig.suptitle('반복 평가를 평균내면 선택이 더 안정되는 경향',x=.10,ha='left',y=.98,fontweight='bold',fontsize=19)
    fig.text(.11,.075,'한 묶음 = 공식 value 예측 15개 · 관측 60개 · 서로 겹치지 않는 모든 그룹 쌍 비교',fontsize=10,color='#52606d')
    fig.text(.11,.025,'음영: 관측 단위 bootstrap 95% 구간 · 같은 행동과 미래를 고정한 비교',fontsize=10,color='#52606d')
    save(fig,'value_seed_stability')

    futures=['full','cap3','cap1'];budgets=[3,6,15]
    grid=np.array([[next(v['agreement'] for v in report['budget_vs_new_seeds'] if v['future']==f and v['value_predictions']==b)*100 for b in budgets] for f in futures])
    calls=np.array([[10+{'full':9,'cap3':7,'cap1':3}[f]+{3:9,6:12,15:45}[b] for b in budgets] for f in futures])
    fig,ax=plt.subplots(figsize=(8.8,5.8));fig.subplots_adjust(bottom=.27,top=.82,left=.22,right=.89)
    im=ax.imshow(grid,cmap='Blues',vmin=0,vmax=100,aspect='auto')
    ax.spines[['left','bottom']].set_visible(False)
    ax.set_xticks(range(3),['value 3개','value 6개','value 15개']);ax.set_yticks(range(3),['공식 미래\n1·3·5회','최대 3회 종료\n1·3·3회','최대 1회 종료\n1·1·1회'])
    ax.tick_params(length=0,pad=10)
    for i in range(3):
        for j in range(3):
            color='white' if grid[i,j]>=55 else '#17324d'
            ax.text(j,i-.10,f'{grid[i,j]:.1f}%',ha='center',va='center',fontsize=19,fontweight='bold',color=color)
            ax.text(j,i+.22,f'총 {calls[i,j]}회',ha='center',va='center',fontsize=10,color=color)
    cb=fig.colorbar(im,ax=ax,fraction=.046,pad=.05);cb.set_ticks([0,25,50,75,100]);cb.set_label('선택 일치율 (%)')
    fig.suptitle('계산 축소와 독립 잡음 기준의 선택 일치',x=.05,ha='left',y=.98,fontweight='bold',fontsize=19)
    fig.text(.06,.12,'기준: 별도 value 잡음 6묶음의 점수 평균 · 같은 관측 60개 · 실제 성공률 아님',fontsize=10,color='#52606d')
    fig.text(.06,.065,'각 칸 아래: 행동 생성·미래·value의 후보당 총 denoiser 호출 수',fontsize=10,color='#52606d')
    fig.text(.06,.02,'개별 예측의 원래 seed·step 유지 · 호출 수 감소를 속도 실측으로 해석하지 않음',fontsize=10,color='#52606d')
    save(fig,'value_budget_independent_reference')

    arrays=[100*np.array(all_distances),100*np.array(changed_distances)]
    right=max(1.6,float(np.max(np.concatenate(arrays))))+.18
    fig,ax=plt.subplots(figsize=(8.8,4.6));fig.subplots_adjust(bottom=.28,top=.81,left=.25,right=.96)
    ax.boxplot(arrays,vert=False,positions=[2,1],widths=.4,showfliers=False,patch_artist=True,
        boxprops={'facecolor':'#dbe9f2','edgecolor':'#35566c'},medianprops={'color':'#17324d','linewidth':2})
    rng=np.random.default_rng(3103)
    for y,vals,color in zip([2,1],arrays,['#487d99','#176f65']):
        ax.scatter(vals,y+rng.uniform(-.13,.13,len(vals)),s=17,color=color,alpha=.6,zorder=3)
        ax.text(right-.02,y,f'n={len(vals)}',ha='right',va='center',color='#52606d',fontsize=10)
    ax.set_yticks([2,1],['모든 후보 쌍\n관측별 중앙값','선택이 바뀐 후보 쌍\n관측별 중앙값'])
    ax.set(xlim=(0,right),xlabel='행동 차이 (학습 관절별 표준편차로 정규화한 RMS × 100)')
    ax.grid(axis='x',color='#e3e7eb');ax.set_axisbelow(True)
    fig.suptitle('후보 행동의 차이도 함께 확인',x=.05,ha='left',y=.98,fontweight='bold',fontsize=19)
    fig.text(.06,.11,'각 점: 서로 다른 episode의 관측 하나 · 선택 변화는 4묶음 그룹의 모든 35분할 기준',fontsize=10,color='#52606d')
    fig.text(.06,.045,'이 척도가 작아도 실제 로봇에서 같은 동작·같은 성공률이라는 뜻은 아님',fontsize=10,color='#52606d')
    save(fig,'candidate_action_distances')

    data=dict(source_raw_sha256=report['raw_sha256'],observations=60,stability=report['stability'],
              budget_grid_percent=grid.tolist(),budget_grid_calls=calls.tolist(),future_order=futures,budget_order=budgets,
              action_per_observation_all=all_distances,action_per_observation_changed=changed_distances,
              changed_pair_counts_per_observation=changed_counts,all_zero_value_blocks=zero_blocks,
              figures={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.png')})
    (out/'FIGURE_DATA.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(dict(figures=list(data['figures']),all_action_median=float(np.median(arrays[0])),
                         changed_action_median=float(np.median(arrays[1])),changed_observations=len(arrays[1]),zero_blocks=zero_blocks)))


if __name__=='__main__':main()
