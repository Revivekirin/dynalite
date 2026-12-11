"""Exact interventions on the released ALOHA action slot, on the pinned CUDA stack."""
import numpy as np
import torch


def bits(x):return x.contiguous().view(torch.int32)


def decode_flat(x):
    return x.flatten()[:11900].reshape(1,17,50,14).mean(1).flatten()


def encode_exact(target, background):
    """Only the target command and supplied background enter this construction.

    The CUDA mean for the pinned 17 x 700 tensor adds four partial sums.
    Invert the final addition, changing one copy at rounding scale. If
    cancellation makes this impossible, attenuate the supplied background in
    that coordinate, ultimately using the target alone. Never reuse the old
    candidate's background. The public decoder is checked separately.
    """
    assert target.shape==(1,50,14) and target.dtype==torch.float32 and target.is_cuda
    assert background.numel()==12544
    y=target.flatten()
    tile=y.repeat(18)[:12544]
    bg=background.flatten().double()
    aim=(tile.double()+bg).float()
    flat=aim.clone()
    b=flat[:11900].view(17,700)
    factor=float(np.float32(1/17))
    total=(y.double()/factor).float()
    assert torch.equal(bits(total*factor),bits(y))
    bad=lambda:bits(decode_flat(flat))!=bits(y)
    unmatched=bad()
    n_round=int(unmatched.sum())
    n_shrink=n_zero=0
    if n_round:
        for lam in (1.,.875,.75,.625,.5,.375,.25,.125,.0625,0.):
            if lam==.875:n_shrink=int(unmatched.sum())
            if lam==0.:n_zero=int(unmatched.sum())
            if lam<1:
                adj=(y[None].double()+lam*bg[:11900].reshape(17,700)).float()
                b.copy_(torch.where(unmatched[None],adj,b))
            parts=(b[:4]+b[4:8])+b[8:12]
            u=parts+b[12:16]
            acc=((u[0]+b[16])+u[1])+u[2]
            b[15]=torch.where(unmatched,(total-acc)-parts[3],b[15])
            unmatched=bad()
            if not bool(unmatched.any()):break
        assert not bool(unmatched.any()),int(unmatched.sum())
    err=(flat-aim).double()
    metrics=np.array([n_round,n_shrink,n_zero,float(err.square().mean().sqrt()),float(err.abs().max())])
    return flat.view(background.shape),metrics


def install(study,a,decoded,w,decode):
    z=a['generated_latent'].clone()
    z[:,:,5]=w
    restored=decode(z)
    assert torch.equal(bits(restored),bits(decoded))
    emitted=study.native.unnormalize_actions(restored.cpu().numpy(),study.stats)[0]
    assert emitted.tobytes()==np.asarray(a['actions']).tobytes()
    return {**a,'generated_latent':z}


def replace(study,a,decoded,background,decode):
    w,q=encode_exact(decoded,background)
    return install(study,a,decoded,w,decode),q


def permute_slot(slot,mask=15):
    """Exchange pairs of complete copies without changing a number or the tail."""
    assert 0<=mask<=15
    flat=slot.flatten().clone()
    x=flat[:11900].view(17,700)
    for i in range(4):
        if mask&(1<<i):
            tmp=x[i].clone()
            x[i]=x[i+4]
            x[i+4]=tmp
    return flat.view(slot.shape)


def permute(study,a,decode,mask=15):
    z=a['generated_latent']
    w=permute_slot(z[:,:,5],mask)
    assert torch.equal(permute_slot(w,mask),z[:,:,5])
    return install(study,a,decode(z),w,decode)


def self_test():
    torch.manual_seed(39)
    quality=[]
    for k in range(256):
        loc=torch.randn(1,1,50,14,device='cuda')*([.5,.01,.00001,0.][k%4])
        z=loc+torch.randn(1,17,50,14,device='cuda')*.01
        y=z.mean(1)
        r=torch.randn(12544,device='cuda')*[.01,.1,0.][k%3]
        b=r[:11900].view(17,700)
        b-=b.mean(0)
        w,q=encode_exact(y,r)
        quality.append(q)
        assert torch.equal(bits(decode_flat(w)),bits(y.flatten()))
        assert torch.equal(bits(decode_flat(permute_slot(w,k%16))),bits(y.flatten()))
        if not r.any():assert q[1]==0 and q[3]<1e-6
    return np.array(quality)


if __name__=='__main__':
    q=self_test()
    print('PASS',len(q),'mean',q.mean(0),'max',q.max(0))
