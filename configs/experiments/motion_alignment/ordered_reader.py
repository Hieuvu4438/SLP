"""Ridge inverse readout from train paths to pooled mBART. Val is diagnostic only."""
import argparse
from pathlib import Path
import torch
import torch.nn.functional as F
from methods.motion_alignment.models.semantic_path import analysis
from methods.motion_alignment.training.optim import atomic_torch_save


def pooled(cache,key,bins):
    seqs=cache[key]
    result=[]
    for start in range(0,len(seqs),128):
        rows=seqs[start:start+128]
        x=torch.nn.utils.rnn.pad_sequence(rows,batch_first=True).float()
        mask=torch.arange(x.shape[1])[None]<torch.tensor(list(map(len,rows)))[:,None]
        result.append((analysis(mask,bins)@x).flatten(1))
    return torch.cat(result)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    args=p.parse_args()
    torch.set_num_threads(4)
    train,val=[torch.load(args.folder/f'{k}.pt',weights_only=True) for k in ['train','val']]
    assert train['split']=='train' and val['split']=='val' and train['stats']==val['stats']
    x=pooled(train,'y',6)
    z=pooled(train,'text',3)
    center=z.mean(0)
    t=F.normalize(z-center)
    # Uncentered x: no unknown motion-specific intercept in the margin.
    w=torch.linalg.solve(x.T@x+.07*len(x)*torch.eye(x.shape[1]),x.T@t)
    query=t@w.T
    neg=(x*query.roll(1,0)).sum(1)
    gain=1/neg.std()
    queries=(query*gain).view(-1,6,96)
    atomic_torch_save(dict(queries=queries,keys=train['name'],stats=train['stats'],w=w,center=center,gain=gain),args.folder/'reader.pt')
    dev=pooled(val,'y',6)
    q=F.normalize(pooled(val,'text',3)-center)@w.T*gain
    print('gain',float(gain),'train margin',float((x*query).sum(1).mean()*gain))
    scores=dev@q.T
    print('dev',scores.diag().mean().item(),scores.std().item(),(scores.argmax(1)==torch.arange(len(dev))).float().mean().item())


if __name__=='__main__':main()
