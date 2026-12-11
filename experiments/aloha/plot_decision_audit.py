"""Plot the encoding and depth comparisons from a completed decision-audit summary."""
import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('summary',type=Path)
    p.add_argument('figure',type=Path)
    args=p.parse_args()
    summary=json.loads(args.summary.read_text())
    assert not summary['partial'] and len(summary['rows'])==10
    s=summary['summary']
    def val(k):
        assert s[k]['n']==10
        return s[k]['mean']
    ink='#263848'
    blue='#346895'
    orange='#b75628'
    plt.rcParams.update({'font.family':'DejaVu Sans','text.color':ink,'axes.labelcolor':ink,
                         'axes.titlecolor':ink,'xtick.color':ink,'ytick.color':ink,'font.size':10,
                         'figure.facecolor':'white','axes.facecolor':'white'})
    fig=plt.figure(figsize=(12.5,4.7))
    ax=fig.add_axes([.19,.28,.235,.47])
    bx=fig.add_axes([.69,.28,.27,.47])
    fig.text(.028,.91,'A    Which changes switch the winner?',size=15,weight='bold')
    fig.text(.028,.843,'One matched draw per scene, eight commands held fixed',size=10)
    fig.text(.495,.91,'B    Which reference ranking is preserved?',size=15,weight='bold')
    fig.text(.495,.843,'Two test draws per scene, disjoint from both references',size=10)
    y=np.arange(4)
    labels=['Shorten future, 9 → 3','Swap residual','Swap 25% of residual','Swap residual in tail']
    vals=[round(10*(1-val('exact/'+k+'/top1'))) for k in ('shortening_original','exact','quarter','tail_only')]
    ax.barh(y,vals,color=[blue,orange,orange,orange],height=.43)
    for i,n in enumerate(vals):ax.text(n+.24,i,str(n),va='center',weight='bold')
    ax.set_yticks(y,labels)
    ax.set_xlim(0,10.7)
    ax.set_xticks([0,2,4,6,8,10])
    ax.set_xlabel('Scenes with a changed winner (of 10)')
    labels=['Original latent, 9 calls','Original latent, 3 calls','Re-encoded command, 9 calls','Re-encoded command, 3 calls']
    a=[];b=[]
    for name,mode in [('raw','full'),('raw','short'),('canonical','full'),('canonical','short')]:
        a.append(100*val(f'alias/{mode}/{name}_vs_reference/pair'))
        b.append(100*val(f'donor/{name}_{mode}/pair'))
    for j in y:bx.plot([a[j],b[j]],[j,j],color='#bac3c9',lw=1.6)
    bx.scatter(a,y,s=58,color=blue,zorder=3,label='Original latent')
    bx.scatter(b,y,marker='D',s=44,color=orange,zorder=3,label='Common donor')
    bx.set_xlim(0,102)
    bx.set_yticks(y,labels)
    bx.set_xlabel('Pairwise agreement (%)')
    bx.legend(ncol=2,bbox_to_anchor=(.5,-.29),loc='upper center',frameon=False,columnspacing=1)
    for x in (ax,bx):
        x.set_ylim(3.55,-.55)
        for spine in x.spines.values():spine.set_visible(False)
        x.tick_params(length=0,pad=6)
        x.grid(axis='x',color='#e7ebed')
        x.set_axisbelow(True)
    fig.text(.028,.055,'Cosmos Policy / ALOHA pilot     5 instructions × 2 episodes. Calls count future denoising per candidate. Reference rankings come from model scores.',size=9)
    fig.savefig(args.figure,dpi=160)
    plt.close(fig)

if __name__=='__main__':main()
