"""Conditional random paths in a frozen motion codec, without sampling a second trajectory.

A latent token has conditional mean m_i and a text-dependent loading A_i on
paired even/odd filters driven by independent white noise. Their lag covariance
is exact, including the sign of cross-articulator delay.
"""
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from ..a4_phase_planner.planner import phase


def filters(drivers: int, radius: int) -> Tensor:
    # [driver, parity, tap]. Both basis functions have unit variance and are
    # orthogonal at zero lag. PyTorch correlation convention, not flipped.
    t=torch.arange(-radius,radius+1,dtype=torch.float32)
    scales=torch.logspace(math.log10(0.60),math.log10(5.),drivers)[:,None]
    g=torch.exp(-0.5*(t/scales)**2)
    return F.normalize(torch.stack((g,t*g),1),dim=-1)


def filter_covariance(bank:Tensor,lag:int)->Tensor:
    """E[h_i h_{i+lag}^T] for h = grouped valid conv1d(white, bank)."""
    if lag<0:
        return filter_covariance(bank,-lag).T
    if lag>=bank.shape[-1]:
        return bank.new_zeros(2*len(bank),2*len(bank))
    blocks=bank[:,:,lag:] @ bank[:,:,:bank.shape[-1]-lag].transpose(-1,-2)
    return torch.block_diag(*blocks.unbind())


def drive(noise:Tensor,bank:Tensor)->Tensor:
    """B x drivers x (S+2r) -> B x S x (2 drivers)."""
    return F.conv1d(noise,bank.flatten(0,1).unsqueeze(1),groups=len(bank)).transpose(1,2)


def lag_moment(load:Tensor,lag:int,cov:Tensor)->Tensor:
    """Conditional covariance matrix of observations at two token positions."""
    n=load.shape[1]-lag
    return (load[:,:n] @ cov) @ load[:,lag:].transpose(-1,-2)


def directed(matrix: Tensor) -> Tensor:
    return 0.5*(matrix-matrix.transpose(-1,-2))


class PathField(nn.Module):
    """Generate one motion from text, duration and a single white driving signal."""
    def __init__(self,text_dim=1024,dim=96,width=192,heads=6,drivers=12,radius=12,dropout=.10):
        super().__init__()
        self.heads=heads
        self.dim=dim
        self.drivers=drivers
        self.radius=radius
        self.register_buffer('bank',filters(drivers,radius))
        self.proj=nn.Sequential(nn.LayerNorm(text_dim),nn.Linear(text_dim,width))
        self.language=nn.Embedding(3,width)
        self.queries=nn.Sequential(nn.Linear(18,width),nn.SiLU(),nn.Linear(width,width))
        self.cross=nn.MultiheadAttention(width,heads,batch_first=True,dropout=dropout)
        self.blocks=nn.ModuleList([nn.TransformerEncoderLayer(width,heads,3*width,dropout,
                activation='gelu',batch_first=True,norm_first=True) for _ in range(2)])
        self.norm=nn.LayerNorm(width)
        self.mean=nn.Linear(width,dim)
        self.response=nn.Sequential(nn.Linear(width,64),nn.SiLU(),nn.Linear(64,dim*drivers*2))
        self.base=nn.Parameter(torch.randn(dim,drivers*2)*0.65)

    def forward(self,tokens,tm,lang,mask):
        u=phase(mask)
        a=u[...,None]*torch.arange(1,9,device=u.device)*torch.pi
        n=mask.sum(1,keepdim=True).float().clamp_min(1).log().expand_as(u)
        q=self.queries(torch.cat([u[...,None],n[...,None],a.sin(),a.cos()],-1))+self.language(lang)[:,None]
        mem=self.proj(tokens)
        bias=(u[:,:,None]-phase(tm)[:,None,:]).square()
        widths=torch.arange(self.heads,device=u.device)<self.heads//2
        bias=(bias[:,None]*widths[None,:,None,None]*(-.5/.14**2)).masked_fill(~tm[:,None,None,:],-torch.inf)
        h=q+self.cross(q,mem,mem,attn_mask=bias.flatten(0,1).to(q.dtype),need_weights=False)[0]
        for block in self.blocks:
            h=block(h,src_key_padding_mask=~mask)
        h=self.norm(h)
        mu=self.mean(h).float()*mask[...,None]
        load=self.response(h).float().unflatten(-1,(self.dim,2*self.drivers))
        load=(load+self.base)/math.sqrt(self.drivers*2)
        return mu,load*mask[...,None,None]

    def realize(self,mu,load,noise,temperature=1.):
        h=drive(noise,self.bank)
        return mu+temperature*(load@h.unsqueeze(-1)).squeeze(-1)


def fit_readout(y,points):
    """Train-only affine ridge from standardized latents to 18 physical channels.

    Two wrists relative to neck and two index/thumb tip pairs relative to wrists.
    Return row-vector map, bias, and per-axis physical scale.
    """
    x=y.to(torch.float64)
    p=points.to(torch.float64)
    scale=p.std(0).clamp_min(.005)
    p=p/scale
    xc=x-x.mean(0)
    w=torch.linalg.solve(xc.T@xc+len(x)*.001*torch.eye(x.shape[1],device=x.device,dtype=x.dtype),
                         xc.T@(p-p.mean(0)))
    return w.float(),(p.mean(0)-x.mean(0)@w).float(),scale.float()


def sensor_subset(p):
    return torch.cat([p[...,:12],p[...,30:36]],-1)


def clip_average(values,mask):
    return ((values*mask).sum(1)/mask.sum(1).clamp_min(1)).mean()


def path_objective(mu,load,y,points,mask,readout,covs,area_weight):
    """Sample-free conditional moment regression on the physical observation graph."""
    w,b,scale=readout
    truth=points/scale
    pred=mu@w+b
    # The mean is estimated separately from conditional residual covariance.
    residual=truth-pred.detach()
    pos=clip_average((mu-y).square().mean(-1),mask)
    geo=clip_average(((truth-pred).square().mean(-1)+1e-5).sqrt(),mask)
    obs=w.T@load
    power=clip_average((load.square().sum(-1)-(y-mu.detach()).square()).square().mean(-1),mask)
    # ||LL^T - rr^T||_F^2, evaluated via the much smaller column Gram.
    r=y-mu.detach()
    gram=load.transpose(-1,-2)@load
    proj=r.unsqueeze(-2)@load
    corr=(gram.square().sum((-1,-2))-2*proj.square().sum((-1,-2))+r.square().sum(-1).square())/r.shape[-1]**2
    shape=clip_average(corr,mask)
    sym=mu.new_zeros(())
    area=mu.new_zeros(())
    for lag,cov in covs.items():
        end=mu.shape[1]-lag
        if end < 1:
            continue
        target=residual[:,:end,:,None]*residual[:,lag:,None,:]
        err=lag_moment(obs,lag,cov)-target
        skew=directed(err)
        sym=sym+clip_average((err-skew).square().mean((-1,-2)),mask[:,lag:])
        if lag:
            # Only cross-group entries: wrist/hand and opposite hand/hand.
            cross=torch.cat([skew[...,:6,6:].flatten(-2),skew[...,6:12,12:].flatten(-2)],-1)
            area=area+clip_average(cross.square().mean(-1),mask[:,lag:])
    sym=sym/len(covs)
    area=area/max(1,len(covs)-1)
    loss=pos+.60*geo+.025*power+.45*shape+.15*sym+area_weight*area
    return loss,torch.stack([pos,geo,power,sym,area]).detach()
