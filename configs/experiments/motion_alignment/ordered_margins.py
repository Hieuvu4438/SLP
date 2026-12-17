"""Analytic diagnostics of independent-noise risk. No caption negatives at synthesis."""
from pathlib import Path
import argparse
import json
import torch
import torch.nn.functional as F
from configs.experiments.motion_alignment.ordered_reader import pooled
from configs.experiments.motion_alignment.ordered_train import minibatch
from methods.motion_alignment.models.ordered_path import PathField
from methods.motion_alignment.models.semantic_path import analysis,score_law, expected_shortfall
from slp.data.sign_smplx import load_sign_smplx_split
import yaml


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('--arms',nargs='+',required=True)
    p.add_argument('--temperature',type=float,default=.55)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    torch.set_num_threads(3)
    c=torch.load(args.folder/'val.pt',weights_only=True,map_location='cpu')
    assert c['split']=='val'
    reader=torch.load(args.folder/'reader.pt',weights_only=True,map_location='cpu')
    assert c['stats']==reader['stats']
    ds=load_sign_smplx_split(yaml.safe_load(open('configs/data/'+c['corpus']+'.yaml')),'val')
    labels=[x['text'].strip() for x in ds.inputs]
    assert c['name']==[x['name'] for x in ds.inputs]
    z=F.normalize(pooled(c,'text',3)-reader['center'])
    sims=z@z.T
    sims.masked_fill_(torch.tensor([[a==b for b in labels] for a in labels]),-torch.inf)
    neg=sims.topk(4,dim=1).indices
    q=(z@reader['w'].T*reader['gain']).view(-1,6,96)
    diff=q[:,None]-q[neg]
    stats={}
    for arm in args.arms:
        ck=torch.load(args.folder/f'{arm}.pt',map_location='cpu',weights_only=True)
        assert c['stats']==ck['stats']
        net=PathField().eval()
        net.load_state_dict(ck['net'])
        rows=[]
        for start in range(0,len(z),24):
            ids=range(start,min(start+24,len(z)))
            _,_,text,tm,lang,_=minibatch(c,ids,'cpu')
            lens=torch.tensor(c['length'][start:start+len(ids)])
            m=torch.arange(lens.max())[None]<lens[:,None]
            mu,load=net(text,tm,lang,m)
            fields=torch.einsum('bfs,bkfd->bksd',analysis(m,6),diff[start:start+len(ids)])
            score,var=score_law(mu,load,fields,net.bank,args.temperature)
            _,rv=score_law(mu,load,fields,net.bank.flip(-1),args.temperature)
            prob=torch.special.ndtr(-score/var.sqrt().clamp_min(1e-5))
            rms=((args.temperature*load).square().sum((-1,-2,-3))/(96*lens)).sqrt()
            er=expected_shortfall(score,var,1)
            rows.append(torch.stack((score.mean(1),var.sqrt().mean(1),prob.mean(1),er.mean(1),
                                     expected_shortfall(score,rv,1).mean(1),rms),1))
        a=torch.cat(rows)
        stats[arm]=dict(zip(['mean','std','misrank','expected_hinge','reverse_hinge','latent_rms'],a.mean(0).tolist(),strict=True))
        print(arm,stats[arm],flush=True)
    args.out.write_text(json.dumps(stats,indent=2))

if __name__=='__main__':main()
