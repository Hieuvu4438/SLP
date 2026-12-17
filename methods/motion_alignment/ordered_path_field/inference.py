"""Bundle or run the experimental one-pass generator without the original flow or planner."""
from pathlib import Path
import argparse

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from ..a4_latent_flow.flow import LatentStandardizer, stable_sample_seed
from ..core.codec import DurationPredictor, build_codec
from ..core.data import FrozenTextEncoder, lang_to_id, masked_text_mean
from ..core.optim import atomic_torch_save
from .ordered_path import PathField
from .semantic_path import condition_noise


def pack(a4,checkpoint,out,temperature,condition):
    if out.exists():
        raise FileExistsError(out)
    a=torch.load(a4,map_location='cpu',weights_only=True,mmap=True)
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)
    if a['standardizer_meta']!=state['stats'] or a['mask_bn'] is not None or state['stats']['use_group_whitening']:
        raise ValueError("This checkpoint needs the original A4 channel normalization")
    hp=a['hparams']
    if hp['text']['backend']!='mbart' or hp['codec']['stride']!=2:
        raise ValueError("Expected mBART and the stride-2 A4 codec")
    # Serialize just the downstream decoder weights.
    weights={k:v for k,v in a['codec'].items() if k.startswith(('dec_','readout'))}
    atomic_torch_save(dict(version=1,decoder=weights,scale=a['standardizer'],duration=a['duration'],
                     text=hp['text'],duration_cfg=hp['duration'],codec_cfg=hp['codec'],
                     temperature=temperature,condition=condition,path=state),out)


class OrderedSigner:
    """Only the text, language, sample ID and draw index enter generation."""
    def __init__(self,path,device='cpu'):
        self.device=torch.device(device)
        state=torch.load(path,weights_only=True,map_location='cpu')
        if state['version']!=1:
            raise ValueError("Incompatible model")
        tc=state['text']
        self.text=FrozenTextEncoder(**{k:tc[k] for k in ('backend','pretrained','revision','max_tokens','languages')}).to(device).eval()
        self.duration=DurationPredictor(self.text.output_dim,**{k:v for k,v in state['duration_cfg'].items() if k!='train'})
        self.duration.load_state_dict(state['duration'])
        self.duration.to(device).eval()
        self.codec=build_codec(state['codec_cfg'])
        missing,unexpected=self.codec.load_state_dict(state['decoder'],strict=False)
        if unexpected or any(k.startswith(('dec_','readout')) for k in missing):
            raise ValueError('Incomplete decoder')
        self.codec.to(device).eval()
        self.scale=LatentStandardizer(dim=self.codec.latent_dim)
        self.scale.load_state_dict(state['scale'])
        self.scale.to(device)
        self.net=PathField().eval()
        self.net.load_state_dict(state['path']['net'])
        self.net.to(device)
        self.seed=state['path']['seed']
        self.temp=state['temperature']
        self.condition=state['condition']
        self.readout=tuple(v.to(device) for v in state['path']['readout'])

    @torch.no_grad()
    def generate(self,inputs,draw=0):
        if not inputs:
            return []
        lang=torch.tensor([lang_to_id(item.get('lang'),item.get('src')) for item in inputs],device=self.device)
        txt=self.text([item['text'] for item in inputs],lang,device=self.device)
        frames=self.duration.predict_frames(masked_text_mean(txt['tokens'],txt['mask']),lang,txt['lengths'])
        lengths=frames//2
        mask=torch.arange(int(lengths.max()),device=self.device)[None,:]<lengths[:,None]
        # Training cache stores text features in FP16.
        mu,load=self.net(txt['tokens'].half().float(),txt['mask'],lang,mask)
        rows=[]
        for item,n in zip(inputs,lengths.tolist(),strict=True):
            seed=stable_sample_seed(item['src']+':'+item['name'],self.seed,draw)
            rows.append(torch.randn(n+2*self.net.radius,self.net.drivers,generator=torch.Generator().manual_seed(seed)))
        noise=pad_sequence(rows,batch_first=True).transpose(1,2).to(self.device)
        if self.condition:
            h=condition_noise(load,mask,self.net.bank,noise,self.readout)
            y=mu+self.temp*(load@h.unsqueeze(-1)).squeeze(-1)
        else:
            y=self.net.realize(mu,load,noise,self.temp)
        motion=self.codec.decode(self.scale.inverse(y,mask),mask).cpu().numpy()
        return [x[:n].copy() for x,n in zip(motion,frames.tolist(),strict=True)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('bundle',type=Path)
    p.add_argument('--a4',type=Path)
    p.add_argument('--checkpoint',type=Path)
    p.add_argument('--temperature',type=float,default=.55)
    p.add_argument('--condition',action='store_true')
    p.add_argument('--text')
    p.add_argument('--name',default='example')
    p.add_argument('--draw',type=int,default=0)
    p.add_argument('--out',type=Path)
    args=p.parse_args()
    if args.checkpoint:
        if not args.a4 or args.temperature<0:
            p.error("Need --a4 and nonnegative temperature")
        pack(args.a4,args.checkpoint,args.bundle,args.temperature,args.condition)
    if args.text:
        if not args.out:
            p.error("Need --out for motion output")
        gen=OrderedSigner(args.bundle,'cuda' if torch.cuda.is_available() else 'cpu')
        x=gen.generate([{'name':args.name,'src':'phoenix','text':args.text}],args.draw)[0]
        np.save(args.out,x)
        print(x.shape)

if __name__=='__main__':
    main()
