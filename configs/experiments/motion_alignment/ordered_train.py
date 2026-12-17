"""Single-pass path law. Train against SOKE poses, not teacher samples or planner estimates."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from methods.motion_alignment.models.ordered_path import PathField,filter_covariance,fit_readout,sensor_subset,path_objective
from methods.motion_alignment.training.optim import atomic_torch_save,cosine_warmup_lr_factor
from slp.utils.seed import set_seed

def minibatch(c,indices,dev):
    def stack(key):
        rows=[c[key][i] for i in indices]
        m=torch.arange(max(map(len,rows)))[None]<torch.tensor(list(map(len,rows)))[:,None]
        return pad_sequence(rows,batch_first=True).to(dev).float(),m.to(dev)
    y,mask=stack('y')
    text,tm=stack('text')
    return y,mask,text,tm,torch.tensor([c['lang'][i] for i in indices],device=dev),sensor_subset(stack('physical')[0])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--name',required=True)
    p.add_argument('--seed',type=int,default=0)
    p.add_argument('--weight',type=float,default=.6)
    p.add_argument('--steps',type=int,default=3500)
    p.add_argument('--batch',type=int,default=32)
    p.add_argument('--interval',type=int,default=350)
    args=p.parse_args()
    torch.set_num_threads(3)
    set_seed(args.seed,True)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if dev.type=='cuda':
        torch.cuda.set_per_process_memory_fraction(.17)
        torch.set_float32_matmul_precision('high')
    train,val=[torch.load(args.folder/(k+'.pt'),map_location='cpu',weights_only=True) for k in ('train','val')]
    assert train['split']=='train' and val['split']=='val' and train['stats']==val['stats']
    net=PathField().to(dev)
    readout=tuple(t.to(dev) for t in fit_readout(torch.cat(train['y']),sensor_subset(torch.cat(train['physical']))))
    covs={d:filter_covariance(net.bank,d) for d in [0,1,3,6]}
    opt=torch.optim.AdamW(net.parameters(),lr=3e-4,betas=(.9,.95),weight_decay=.05)
    rng=np.random.default_rng(args.seed)
    n=len(val['name'])
    best=float('inf')
    # Sort minibatches by length within a shuffled pool. Same draws across arms.
    lengths=np.asarray([len(y) for y in train['y']])
    def get(idx,cache):
        y,m,text,tm,lang,points=minibatch(cache,idx,dev)
        with torch.autocast(device_type=dev.type,dtype=torch.bfloat16,enabled=dev.type=='cuda'):
            mu,load=net(text,tm,lang,m)
        return path_objective(mu,load,y,points,m,readout,covs,args.weight)
    t0=time.monotonic()
    print('params',sum(p.numel() for p in net.parameters()),'train',len(lengths),'val',n,flush=True)
    for step in range(args.steps):
        if step%8==0:
            ids=rng.integers(len(lengths),size=args.batch*8)
            groups=ids[lengths[ids].argsort()].reshape(8,-1)
            rng.shuffle(groups)
        net.train()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr']=3e-4*cosine_warmup_lr_factor(step,min(200,args.steps//10),args.steps,.05)
        loss,parts=get(groups[step%8],train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
        opt.step()
        if (step+1)%args.interval==0 or step+1==args.steps:
            net.eval()
            with torch.no_grad():
                total=0
                for lo in range(0,n,args.batch):
                    idx=range(lo,min(n,lo+args.batch))
                    total=total+len(idx)*get(idx,val)[1]
                a=(total/n).tolist()
            # Both arms selected by the same prespecified mean motion criterion.
            score=a[0]+.60*a[1]
            print(json.dumps(dict(step=step+1,elapsed=time.monotonic()-t0,train=parts.tolist(),val=a,score=score)),flush=True)
            if score<best:
                best=score
                atomic_torch_save(dict(net=net.state_dict(),readout=readout,stats=train['stats'],step=step+1,
                         score=score,seed=args.seed,area_weight=args.weight,train_steps=args.steps,train_batch=args.batch),
                         args.folder/(args.name+'.pt'))

if __name__=='__main__':main()
