"""Fine-tune one realized trajectory under local 3D matching and motion constraints."""
import argparse
from pathlib import Path
import time
import json

import numpy as np
import torch
from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.models.ordered_path import PathField,filter_covariance,path_objective
from methods.motion_alignment.training.optim import atomic_torch_save,cosine_warmup_lr_factor
from configs.experiments.motion_alignment.ordered_data import physical_features
from configs.experiments.motion_alignment.ordered_eval import decoder
from configs.experiments.motion_alignment.ordered_train import minibatch
from slp.utils.seed import set_seed
from methods.motion_alignment.models.semantic_path import lexical_loss
from torch.nn.utils.rnn import pad_sequence


def local_cost(pred,truth,mask):
    # Wrist positions in metres and fingertip positions in each wrist's frame.
    # A shared correspondence prevents aligning the two articulators independently.
    scale=pred.new_tensor([.12]*6+[.05]*48)
    x=pred/scale
    y=truth/scale
    s=x.shape[1]
    def distance(a,b):
        return torch.cdist(a,b,p=2,compute_mode='donot_use_mm_for_euclid_dist')/a.shape[-1]**.5
    c=.35*distance(x[...,:6],y[...,:6])+.65*distance(x[...,6:],y[...,6:])
    ticks=torch.arange(s,device=x.device)
    dif=(ticks[:,None]-ticks[None]).abs()
    c=c+.003*dif.square()
    c=c.masked_fill(~(mask[:,None,:]&mask[:,:,None])|(dif>7),1e4)
    matched=(c.amin(1)+c.amin(2))*.5
    pos=((matched*mask).sum(1)/mask.sum(1)).mean()
    def dynamics(p):
        out=[]
        for d in [1,2,4]:
            pair=mask[:,d:]&mask[:,:-d]
            diff=(p[:,d:]-p[:,:-d]).reshape(len(p),s-d,18,3)
            v=diff.norm(dim=-1)
            for part in [v[...,:2],v[...,2:]]:
                avg=(part.mean(-1)*pair).sum(1)/pair.sum(1).clamp_min(1)
                out.append((avg+.01).log())
        return torch.stack(out,dim=-1)
    dyn=(dynamics(x)-dynamics(y)).abs().mean()
    return pos,dyn


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('a4',type=Path)
    parser.add_argument('arm')
    parser.add_argument('--steps',type=int,default=1200)
    parser.add_argument('--batch',type=int,default=12)
    parser.add_argument('--temperature',type=float,default=.6)
    parser.add_argument('--dynamics',type=float,default=.45)
    parser.add_argument('--suffix',default='_risk')
    parser.add_argument('--ranking',choices=['none','mean','exact','sample'],default='none')
    parser.add_argument('--ranking-weight',type=float,default=.10)
    args=parser.parse_args()
    torch.set_num_threads(3)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cuda':torch.cuda.set_per_process_memory_fraction(.19)
    ck=torch.load(args.folder/f'{args.arm}.pt',weights_only=True,map_location='cpu')
    train=torch.load(args.folder/'train.pt',weights_only=True,map_location='cpu')
    assert train['split']=='train'
    if args.ranking!='none':
        reader=torch.load(args.folder/'reader.pt',map_location='cpu',weights_only=True)
        assert reader['keys']==train['name'] and reader['stats']==train['stats']
        queries=reader['queries'].to(dev)
        from slp.data.sign_smplx import load_sign_smplx_split
        import yaml
        dataset=load_sign_smplx_split(yaml.safe_load(open('configs/data/'+train['corpus']+'.yaml')),'train')
        assert [x['name'] for x in dataset.inputs]==train['name']
        _,classes=np.unique([i['text'].strip() for i in dataset.inputs],return_inverse=True)
        labels=torch.tensor(classes,device=dev)
    net=PathField()
    net.load_state_dict(ck['net'])
    net.to(dev).train()
    codec,scale,stats=decoder(args.a4,dev)
    assert train['stats']==stats==ck['stats']
    codec.requires_grad_(False)
    fk=DifferentiableSMPLXFK().to(dev).eval()
    set_seed(ck['seed']+73,True)
    readout=tuple(x.to(dev) for x in ck['readout'])
    covs={k:filter_covariance(net.bank,k) for k in [0,1,3,6]}
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-4,betas=(.9,.95),weight_decay=.03)
    rng=np.random.default_rng(ck['seed']+73)
    lengths=np.asarray([len(y) for y in train['y']])
    t0=time.monotonic()
    for i in range(args.steps):
        if i%12==0:
            ids=rng.integers(len(lengths),size=args.batch*12)
            groups=ids[lengths[ids].argsort()].reshape(12,-1)
            rng.shuffle(groups)
        idx=groups[i%12]
        y,m,text,tm,lang,points=minibatch(train,idx,dev)
        gt=pad_sequence([train['physical'][j] for j in idx],batch_first=True).to(dev)
        opt.param_groups[0]['lr']=1.e-4*cosine_warmup_lr_factor(i,75,args.steps,.10)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
            mu,load=net(text,tm,lang,m)
            noise=torch.randn(len(y),net.drivers,y.shape[1]+2*net.radius,device=dev)
            sample=net.realize(mu,load,noise,args.temperature)
            pose=codec.decode(scale.inverse(sample,m),m).float()
        # Sample at every other frame of the decoded sequence to limit FK cost.
        p=physical_features(fk,pose[:,i%2::2].reshape(-1,133)).view(len(y),-1,54)
        match,dyn=local_cost(p,gt,m)
        law,_=path_objective(mu,load,y,points,m,readout,covs,ck['area_weight'])
        loss=match+args.dynamics*dyn+.20*law
        rank=loss.new_zeros(())
        if args.ranking!='none':
            row=labels[idx]
            positive=row[:,None]==row[None,:]
            rank=lexical_loss(mu,load,m,queries[idx],positive,net.bank,args.temperature,args.ranking)
            loss=loss+args.ranking_weight*rank
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if i==0 or (i+1)%100==0:
            print(json.dumps(dict(step=i+1,ranking=float(rank.detach()),match=float(match.detach()),dyn=float(dyn.detach()),law=float(law.detach()),elapsed=time.monotonic()-t0)),flush=True)
    ck.update(net=net.state_dict(),ranking=args.ranking,ranking_weight=args.ranking_weight,risk_steps=args.steps,temperature=args.temperature,dynamics=args.dynamics)
    atomic_torch_save(ck,args.folder/f'{args.arm}{args.suffix}.pt')


if __name__=='__main__':main()
