"""Diagnostic figures for the command study, shared by development and locked evaluation."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from command_stats import read
import sys

teal='#007369'
purple='#754895'
ink='#263247'
gold='#b36617'

def make(root,tables,rows,phase):
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','text.color':ink,
        'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
        'axes.edgecolor':'#CED6DA','axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,'ytick.major.size':0})
    f,axes=plt.subplots(2,2,figsize=(11.7,7.6))
    f.subplots_adjust(left=.20,wspace=.98,hspace=.67,top=.81,bottom=.16,right=.96)
    f.text(.04,.94,'What changes the selected command?',fontsize=18,weight='bold')
    n=tables['matrix']['depth/raw/top1']['n']
    f.text(.04,.893,f'Cosmos Policy on recorded ALOHA observations  /  {phase}  /  {n} episodes',color='#607071')
    def panel(ax,section,title,axis,series,transform,xlim):
        for i,(label,key,color) in enumerate(series):
            if key not in tables[section]:continue
            s=tables[section][key]
            x=transform(s['mean']);lo,hi=sorted(map(transform,s['ci95']))
            ax.plot([lo,hi],[i,i],lw=2,color=color)
            ax.plot(x,i,'o',color=color)
        ax.set_yticks(range(len(series)),[v[0] for v in series])
        ax.set_ylim(len(series)-.35,-.6)
        ax.set_xlim(*xlim)
        ax.xaxis.grid(True,color='#eaefef')
        ax.set_axisbelow(True)
        ax.set_title(title,fontweight='bold',fontsize=11,loc='left',pad=12)
        ax.set_xlabel(axis)
        if xlim[0]<0:ax.axvline(0,color='#a4acad',lw=.9)
    pct=lambda x:100*x
    panel(axes[0,0],'matrix','A   Same eight commands','Change in winner (%)',
          [('9 → 3 future calls','depth/raw/top1',teal),('New sampling noise','seed_repeat/top1',ink),
           ('Reorder latent copies','input/perm/full/top1',purple),('Swap residuals','input/swap/full/top1',purple)],lambda x:100*(1-x),(0,100))
    panel(axes[0,1],'norm','B   Size of the perturbation','Episodes with a larger score change (%)',
          [('Residual swap','full/background_gt_command',purple),('Swap, matched size','full/matched_gt_command',teal),
           ('Random, matched size','full/random_gt_command',ink)],pct,(0,100))
    panel(axes[1,0],'matrix','C   Independent model references','Pairwise agreement (%)',
          [('Raw → raw ref.','ref/raw/raw/cheap/pair',ink),('Retiled → raw ref.','ref/raw/canonical/cheap/pair',teal),
           ('Raw → donor ref.','ref/donor/raw/cheap/pair',ink),('Retiled → donor ref.','ref/donor/canonical/cheap/pair',teal)],pct,(0,100))
    keys=[(label+' / '+str(lag),f'gain/{lag}/{name}/common_minus_opposed/nine',c)
           for label,name,c in [('Arm tips','ee_mm',teal),('Video motion','motion_mae',purple)] for lag in (1,8)]
    lim=max(10,5*np.ceil(max(abs(z)*100 for _,k,_ in keys for z in tables['logged'][k]['ci95'])/5))
    panel(axes[1,1],'logged','D   Recorded transitions','Change in factual match rate (pp)',keys,pct,(-lim,lim))
    f.text(.04,.071,'A compares to the natural full planner. B compares to a physical command swap. C uses one forecast and one value call.',fontsize=9)
    f.text(.04,.039,'D compares shared and opposed residuals at offsets of 1 or 8 frames. Intervals resample episodes within instructions (95%).',fontsize=9)
    f.savefig(root/'decisions.png',dpi=145,facecolor='white')
    plt.close(f)
    targets=[]
    for p in sorted(rows):
        x=read(p)
        if 'matrix_scores' not in x:continue
        m=x['matrix_scores'].astype(float)
        z=m[...,0]-m[...,0].mean((-1,-2),keepdims=True)
        v=(z*z).mean()
        if v:targets.append(((z.mean(-2)**2).mean()/v,str(p)))
    if not targets:return
    share,p=sorted(targets)[(len(targets)-1)//2]
    item=read(Path(p));m=item['matrix_scores'].astype(float).mean(0)
    ep,task,_,frame,*_=item['meta']['job']
    centered=(m-m.mean((0,1),keepdims=True))*1000
    lim=float(np.max(np.abs(centered))) or 1
    f,axes=plt.subplots(1,2,figsize=(8.3,4.8))
    f.subplots_adjust(wspace=.27,left=.10,right=.84,top=.76,bottom=.22)
    f.text(.04,.922,'The same eight commands in eight representations',fontsize=15,weight='bold')
    f.text(.04,.86,f'{task.replace("_"," ")}  /  {Path(ep).stem}  /  frame {frame}  /  {phase}',fontsize=10)
    for k,ax in enumerate(axes):
        im=ax.imshow(centered[:,:,k],vmin=-lim,vmax=lim,cmap='RdBu_r')
        ax.set_title(('Nine future calls','Three future calls')[k],fontsize=11,fontweight='bold')
        for j in range(8):ax.add_patch(Rectangle((j-.455,j-.455),.91,.91,ec='#171717',fill=False,lw=1))
        ax.set_xticks(np.arange(8),list('ABCDEFGH'))
        ax.set_yticks(np.arange(8),list('ABCDEFGH'))
        ax.set_xlabel('Residual donor')
    axes[0].set_ylabel('Physical command')
    cax=f.add_axes([.86,.25,.015,.47])
    f.colorbar(im,cax=cax).set_label('Centered score × 1,000')
    f.text(.04,.075,'Outlined cells use each candidate’s original residual. Each row emits the same command in all eight cells.',fontsize=9)
    f.text(.04,.032,'Scene at the median residual share of score variance. Two seeds averaged, each panel centered separately.',fontsize=9)
    f.savefig(root/'matrix.png',dpi=145,facecolor='white')
    plt.close(f)

if __name__=='__main__':
    r=Path(sys.argv[1])
    tables={f:json.loads((r/f/'summary.json').read_text())['summary'] for f in ('matrix','norm','logged')}
    make(r,tables,(r/'matrix/rows').glob('*.npz'),'development')
