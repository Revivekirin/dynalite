"""Match the L2 size of a null-direction edit to a natural command edit.

Each comparison starts at the natural diagonal. Donor direction follows the
paired candidate. Random direction is Gaussian projected off the readout.
Report the achieved norm after all finite-precision command checks. Native
scores for the two natural edits come from the crossed matrix.
"""
import numpy as np
from command_grid import inputs,seeds,partner
from command_encoding import replace
from command_matrix import paired

def run(study,item,job,config,data,progress):
    base=job[4]
    acts,zs,decode,_,_,res=inputs(study,item,base)
    pair=partner(base,0)
    t=study.torch
    sig=t.Generator(device=zs[0].device).manual_seed(base+93000)
    out={'actions':np.asarray([a['actions'] for a in acts]),'partner':pair}
    norm=lambda a,b:float((a['generated_latent'][:,:,5].double()-b['generated_latent'][:,:,5].double()).norm())
    for i,a in enumerate(acts):
        j=pair[i]
        cmd,_=replace(study,acts[j],decode(zs[j]),res[i],decode)
        bg,_=replace(study,a,decode(zs[i]),res[j],decode)
        h=norm(a,cmd)
        out.setdefault('cmd_norm',[]).append(h)
        out.setdefault('bg_norm',[]).append(norm(a,bg))
        u=t.randn(res[i].shape,generator=sig,device=zs[i].device,dtype=t.float64)
        means=u.flatten()[:11900].view(17,700)
        means-=means.mean(0)
        for name,d in [('matched',res[j]-res[i]),('random',u)]:
            d=d/d.norm().clamp_min(1e-30)
            lam=h
            best=None
            for k in range(5):
                b,q=replace(study,a,decode(zs[i]),res[i]+lam*d,decode)
                z=norm(a,b)
                error=abs(z-h)
                if best is None or error<best[0]:best=error,b,q,z
                if error<.001*h:break
                lam*=h/max(z,1e-25)
            _,b,q,z=best
            out.setdefault(name+'_norm',[]).append(z)
            out.setdefault(name+'_quality',[]).append(q)
            actual=b['generated_latent'][:,:,5].double()-zs[i][:,:,5].double()
            out.setdefault(name+'_alignment',[]).append(float((actual*d).sum())/max(z,1e-25))
            results=[paired(study,b,*seeds(base,k)) for k in (4,5)]
            out.setdefault(name+'_scores',[]).append([s[1] for s in results])
            out.setdefault(name+'_values',[]).append([s[0] for s in results])
        progress(stage='norm',candidate=i+1)
    return out
