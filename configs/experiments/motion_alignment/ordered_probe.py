"""Val-only paired score of the sign of lag dependence at fixed observed duration."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

from methods.motion_alignment.models.ordered_path import PathField,directed,lag_moment,filter_covariance
from configs.experiments.motion_alignment.ordered_train import minibatch
from slp.evaluation.metrics import cluster_bootstrap_ci


def edges(matrix):
    return torch.cat((matrix[...,:6,6:].flatten(-2), matrix[...,6:12,12:].flatten(-2)),dim=-1)


@torch.no_grad()
def evaluate(cache,ck,center):
    net=PathField().eval()
    net.load_state_dict(ck['net'])
    w,b,scale=ck['readout']
    values=[]
    for start in range(0,len(cache['name']),16):
        ids=range(start,min(start+16,len(cache['name'])))
        y,mask,txt,tm,lang,p=minibatch(cache,ids,'cpu')
        mu,load=net(txt,tm,lang,mask)
        baseline=mu if center is None else center[start:start+len(ids),:y.shape[1]]
        residual=p/scale-(baseline@w+b)
        obs=w.T@load
        group=[]
        for lag in [1,3,6]:
            target=edges(directed(residual[:,:-lag,:,None]*residual[:,lag:,None,:]))
            cov=filter_covariance(net.bank,lag)
            pred=edges(directed(lag_moment(obs,lag,cov)))
            rev=edges(directed(lag_moment(obs,lag,cov.T)))
            m=mask[:,lag:]
            def mse(diff):
                return (diff.square().mean(-1)*m).sum(1)/m.sum(1)
            group.append(torch.stack([mse(pred-target),mse(rev-target),mse(target),
                                      mse(.5*(pred+rev)-target)],1))
        values.append(torch.stack(group,1).numpy())
    return np.concatenate(values)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('--arms',nargs='+',required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(4)
    cache=torch.load(args.folder/'val.pt',weights_only=True)
    assert cache['split']=='val'
    clusters=[name.rsplit('-',1)[0] for name in cache['name']]
    results={}
    def ci(x):
        return cluster_bootstrap_ci(x,clusters,n_boot=10000,seed=17)[:3]
    # Fix the reference residual for all models to the first arm's conditional mean.
    # Its own-mean metric is reported separately.
    def get(arm):
        return torch.load(args.folder/f'{arm}.pt',map_location='cpu',weights_only=True)
    net=PathField().eval()
    net.load_state_dict(get(args.arms[0])['net'])
    centre=[]
    for start in range(0,len(clusters),16):
        ids=range(start,min(start+16,len(clusters)))
        _,mask,txt,tm,lang,_=minibatch(cache,ids,'cpu')
        with torch.no_grad(): mu,_=net(txt,tm,lang,mask)
        centre.extend(mu[n,:m] for n,m in enumerate(mask.sum(1).tolist()))
    centre=torch.nn.utils.rnn.pad_sequence(centre,batch_first=True)
    reference=None
    for arm in args.arms:
        ck=get(arm)
        a=evaluate(cache,ck,centre)
        score=a.mean(1)
        if reference is None: reference=score[:,0]
        results[arm]=dict(mean=score.mean(0).tolist(),per_lag=a.mean(0).tolist(),
                         delta_first=ci(score[:,0]-reference),delta_reverse=ci(score[:,0]-score[:,1]),
                         delta_null=ci(score[:,0]-score[:,2]),delta_equal_mixture=ci(score[:,0]-score[:,3]),
                         own_center=evaluate(cache,ck,None).mean((0,1)).tolist())
        print(arm,results[arm],flush=True)
    args.out.write_text(json.dumps(results,indent=2))

if __name__=='__main__':main()
