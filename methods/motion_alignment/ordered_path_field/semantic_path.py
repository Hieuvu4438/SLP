"""Represent a text decision by a functional on latent paths.

The pullback through the temporal filters makes the distribution of the
decision margin computable from the generative parameters before sampling.
"""
import torch
from torch import Tensor
import torch.nn.functional as F

from ..a4_phase_planner.planner import phase
from .ordered_path import drive


def analysis(mask:Tensor,bins:int)->Tensor:
    """A [batch,bins,length] partition in relative time, normalized inside each bin."""
    u=phase(mask)
    c=(torch.arange(bins,device=mask.device)+.5)/bins
    weights=(((u[:,None,:]-c[None,:,None])*bins).abs().neg()+1).clamp_min(0)*mask[:,None]
    return weights/weights.sum(-1,keepdim=True).clamp_min(1e-7)


def pullback(load:Tensor,fields:Tensor,bank:Tensor)->Tensor:
    """Compute H^T A^T fields for each functional, where H is the driver filter.

    fields: [B,K,S,D] -> coefficients [B,K,drivers,S+2*radius].
    """
    h=torch.einsum('bsde,bksd->bkes',load,fields)
    b,k,e,s=h.shape
    return F.conv_transpose1d(h.reshape(b*k,e,s),bank.flatten(0,1).unsqueeze(1),
                              groups=len(bank)).unflatten(0,(b,k))


def score_law(mu,load,fields,bank,temperature):
    # A collection of signed, text-conditioned projections. The diagonal
    # of the margin covariance includes all off-diagonal time correlations.
    means=torch.einsum('bsd,bksd->bk',mu,fields)
    coeff=pullback(load,fields,bank)
    var=temperature**2*coeff.square().sum((-1,-2))
    return means,var


def expected_shortfall(mean,var,margin):
    """Expectation of relu(margin-X) for X ~ N(mean,var)."""
    gap=margin-mean
    std=var.clamp_min(1e-12).sqrt()
    z=gap/std
    return gap*torch.special.ndtr(z)+std*torch.exp(-.5*z.square())*.3989422804014327


def lexical_loss(mu,load,m,queries,positive,bank,temp,mode):
    """Protect against challenging train captions without using test competitors."""
    bins=queries.shape[1]
    agg=analysis(m,bins)
    pooled=agg@mu
    logits=pooled.flatten(1)@queries.flatten(1).T
    good=logits.diagonal()
    bad,negative=logits.detach().masked_fill(positive,-torch.inf).topk(min(len(logits),4),dim=1)
    valid=bad.isfinite()
    delta=queries[:,None]-queries[negative]
    fields=torch.einsum('bfs,bkfd->bksd',agg,delta)
    if mode=="mean":
        err=F.relu(1-good[:,None]+logits.gather(1,negative))
    else:
        if mode=="sample":
            noise=torch.randn(len(mu),len(bank),m.shape[1]+bank.shape[-1]-1,device=mu.device)
            z=mu+temp*(load@drive(noise,bank).unsqueeze(-1)).squeeze(-1)
            err=F.relu(1-torch.einsum('bsd,bksd->bk',z,fields))
        elif mode=="exact":
            mean,var=score_law(mu,load,fields,bank,temp)
            err=expected_shortfall(mean,var,1)
        else:
            raise ValueError(f"Unknown scoring mode {mode}")
    return (err*valid).sum()/valid.sum().clamp_min(1)


def condition_noise(load,mask,bank,noise,readout,bins=3,slack=.2):
    """Condition zero-mean fluctuations of wrist/tip integrals on staying near zero.

    For unit-row projections P from white driver to an observed path statistic,
    use the square root of (I + P.T P / slack^2)^-1 without a dense path matrix.
    """
    if slack<=0 or bins<1:
        raise ValueError("Positive slack and bin count required")
    weights=analysis(mask,bins)
    w=readout[0]
    # compress W before constructing the adjoint to avoid [B,K,S,D] storage
    obs=w.T@load
    coeff=(weights[:,:,None,None,:]*obs.permute(0,2,3,1)[:,None])
    b,f,d,k,s=coeff.shape
    p=F.conv_transpose1d(coeff.flatten(0,2),bank.flatten(0,1).unsqueeze(1),
                         groups=len(bank)).view(b,f*d,-1)
    p=F.normalize(p,dim=-1,eps=1.e-6)
    values,u=torch.linalg.eigh((p@p.transpose(-1,-2)).double())
    r=(1+values.clamp_min(0)/slack**2).sqrt()
    coeff=(1/(slack**2*r*(r+1))).float()
    v=p.transpose(-1,-2)@u.float()
    flat=noise.flatten(1).unsqueeze(-1)
    adj=flat-v@(coeff[:,:,None]*(v.transpose(-1,-2)@flat))
    return drive(adj.view_as(noise),bank)
