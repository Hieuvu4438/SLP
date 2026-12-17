"""Export only PHOENIX development predictions. Optional quick geometry on a fixed ID subset."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn.utils.rnn import pad_sequence
from methods.motion_alignment.models import build_codec,LatentStandardizer
from methods.motion_alignment.models.flow import stable_sample_seed
from methods.motion_alignment.models.ordered_path import PathField
from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from configs.experiments.motion_alignment.diagnose import measure,scores
from slp.data.sign_smplx import load_sign_smplx_split


def decoder(path,device):
    state=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
    cfg=state['hparams']
    codec=build_codec(cfg['codec'])
    codec.load_state_dict(state['codec'])
    scale=LatentStandardizer(dim=codec.latent_dim)
    scale.load_state_dict(state['standardizer'])
    assert not state['standardizer_meta']['use_group_whitening'] and state['mask_bn'] is None
    return codec.eval().to(device),scale.to(device),state['standardizer_meta']


def draw(noise_net,ids,lengths,seed,draw_id,dev):
    noises=[]
    for name,length in zip(ids,lengths,strict=True):
        gen=torch.Generator().manual_seed(stable_sample_seed("phoenix:"+name,seed,draw_id))
        noises.append(torch.randn(length+2*noise_net.radius,noise_net.drivers,generator=gen))
    return pad_sequence(noises,batch_first=True).transpose(1,2).to(dev)


@torch.no_grad()
def sample(cache,ids,net,scale,codec,seed,temperatures,dev,draw_id=0,condition=None):
    outputs={t:[] for t in temperatures}
    for start in range(0,len(ids),24):
        ix=ids[start:start+24]
        lengths=[cache['length'][i] for i in ix]
        mask=torch.arange(max(lengths),device=dev)[None]<torch.tensor(lengths,device=dev)[:,None]
        tokens=[cache['text'][i] for i in ix]
        tm=torch.arange(max(map(len,tokens)),device=dev)[None]<torch.tensor(list(map(len,tokens)),device=dev)[:,None]
        text=pad_sequence(tokens,batch_first=True).to(dev).float()
        lang=torch.tensor([cache['lang'][i] for i in ix],device=dev)
        mu,load=net(text,tm,lang,mask)
        noise=draw(net,[cache['name'][i] for i in ix],lengths,seed,draw_id,dev)
        if condition is not None:
            from methods.motion_alignment.models.semantic_path import condition_noise
            h=condition_noise(load,mask,net.bank,noise,condition)
        for t in temperatures:
            if condition is None:
                y=net.realize(mu,load,noise,t)
            else:
                y=mu+t*(load@h.unsqueeze(-1)).squeeze(-1)
            x=codec.decode(scale.inverse(y,mask),mask).cpu().numpy()
            for row,n in zip(x,lengths,strict=True):
                outputs[t].append(row[:n*codec.stride].copy())
    return outputs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('a4',type=Path)
    ap.add_argument('--arms',nargs='+',required=True)
    ap.add_argument('--temperatures',nargs='+',type=float,default=[.4,.6,.8,1.])
    ap.add_argument('--quick',type=int,default=0)
    ap.add_argument('--draw',type=int,default=0)
    ap.add_argument('--condition',action='store_true')
    args=ap.parse_args()
    torch.set_num_threads(3)
    dev=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    codec,scale,meta=decoder(args.a4,dev)
    cache=torch.load(args.folder/'val.pt',weights_only=True,map_location='cpu')
    assert cache['split']=='val' and cache['corpus']=='phoenix_smplx' and meta==cache['stats']
    ids=np.arange(len(cache['name']))
    if args.quick:
        ids=np.sort(np.random.default_rng(17).permutation(ids)[:args.quick])
        fk=DifferentiableSMPLXFK().eval()
        gt=load_sign_smplx_split(yaml.safe_load(open('configs/data/phoenix_smplx.yaml')),'val')
        refs=[measure(fk,gt.targets[i]) for i in ids]
        speed=np.mean([kin for _,kin in refs],axis=0)
    for arm in args.arms:
        state=torch.load(args.folder/f"{arm}.pt",map_location='cpu',weights_only=True)
        assert state['stats']==meta
        net=PathField().eval().to(dev)
        net.load_state_dict(state['net'])
        samples=sample(cache,ids,net,scale,codec,state['seed'],args.temperatures,dev,args.draw,
                        tuple(a.to(dev) for a in state["readout"]) if args.condition else None)
        for t,seqs in samples.items():
            tag=f'{arm}_t{t:g}_d{args.draw}'+('_cond' if args.condition else '')
            if args.quick:
                rows=np.array([scores(fk,x,ref[0]) for x,ref in zip(seqs,refs,strict=True)])
                print(tag,json.dumps(np.r_[rows[:,:2].mean(0),rows[:,2:6].mean(0)/speed].round(5).tolist()),flush=True)
            else:
                assert len(seqs)==519 and all(np.isfinite(x).all() for x in seqs)
                np.savez(args.folder/(tag+'.npz'),**dict(zip(cache['name'],seqs,strict=True)))
                print('saved',tag,flush=True)


if __name__=='__main__': main()
