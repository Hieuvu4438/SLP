"""Train and development inputs for the single-pass path generator. No test access."""
from pathlib import Path
import argparse
from types import SimpleNamespace

import numpy as np
import torch
import yaml
from methods.motion_alignment.method import Method
from methods.motion_alignment.data import MotionClipDataset,collate_motion_clips,masked_text_mean
from methods.motion_alignment.geometry import DifferentiableSMPLXFK
from methods.motion_alignment.training.optim import atomic_torch_save
from slp.data.sign_smplx import load_sign_smplx_split


def physical_features(fk,x):
    j,lhand,rhand=fk.forward_sparse(x,chunk=384)
    # Two wrist positions in torso coordinates followed by wrist-relative
    # fingertips and three palm points per hand, in metres.
    w=(j[:,[20,21]]-j[:,12:13]).flatten(1)
    hands=[(a[:,[4,8,12,16,20,5,9,17]]-a[:,:1]).flatten(1) for a in (lhand,rhand)]
    return torch.cat([w,*hands],1)


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    torch.set_num_threads(3)
    cfg=yaml.safe_load((args.run/'config.yaml').read_text())
    method=Method(cfg,SimpleNamespace(seed=cfg['seed']))
    method.load(args.run/'checkpoints')
    assert method.codec.stride==2 and method.codec.latent_dim==96
    dev=method.device
    # These weights must not be used even for generating training examples.
    method.ema_flow=None
    method.planner=None
    fk=DifferentiableSMPLXFK().to(dev).eval()
    for split in ['train','val']:
        ds=MotionClipDataset([load_sign_smplx_split(cfg,split)],preload_poses=True)
        cache={'y':[], 'text':[], 'name':[], 'length':[], 'lang':[], 'physical':[],
               'stats':method.standardizer.metadata,'corpus':cfg['data']['name'],'split':split}
        for i in range(0,len(ds),24):
            batch=collate_motion_clips([ds[k] for k in range(i,min(i+24,len(ds)))]).to(dev)
            enc=method.codec.encode(batch.poses,batch.mask,sample_posterior=False)
            y=method.standardizer.transform(enc.mu,enc.token_mask)
            txt=method.text_encoder(batch.texts,batch.lang_ids,device=dev)
            length=method.duration_head.predict_frames(masked_text_mean(txt['tokens'],txt['mask']),batch.lang_ids,txt['lengths'])
            features=physical_features(fk,batch.poses[batch.mask]).reshape(-1,2,54).mean(1).cpu()
            for n,(k,l,lang,p) in enumerate(zip(batch.lengths.tolist(),txt['lengths'].tolist(),batch.lang_ids.tolist(),length.tolist(),strict=True)):
                cache['y'].append(y[n,:k//2].cpu().half())
                cache['physical'].append(features[:k//2].clone())
                features=features[k//2:]
                cache['text'].append(txt['tokens'][n,:l].cpu().half())
                cache['length'].append(p//2)
                cache['lang'].append(lang)
                cache['name'].append(ds.records[i+n].name)
            assert len(features)==0
            if i%1200==0:print(split,i,len(ds),flush=True)
        assert all(torch.isfinite(torch.cat(cache[k])).all() for k in ['y','physical','text'])
        print('save',split,len(ds),np.mean(cache['length']),flush=True)
        atomic_torch_save(cache,args.out/f'{split}.pt')


if __name__=='__main__':main()
