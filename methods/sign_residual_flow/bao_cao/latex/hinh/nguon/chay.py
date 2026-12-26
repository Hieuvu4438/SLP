"""Chay mo hinh that tren CPU cho 1 cau val CSL, luu mau, uoc luong tung buoc, thoi luong; va vai lan xuat hien that cua 1 ky hieu."""
import json, os, sys, numpy as np, torch, yaml
torch.set_num_threads(6)
from slp.data.sign_smplx import load_sign_smplx_split
from methods.sign_residual_flow.infer import Generator
from methods.sign_residual_flow.model import layout, owners
from methods.sign_residual_flow.language import sample_smooth_gp_noise, stable_seed
from methods.sign_residual_flow.prototypes import read_phases, lay_out
OUT=os.path.dirname(os.path.abspath(__file__))+"/"
I=int(sys.argv[1])
sp=load_sign_smplx_split(yaml.safe_load(open("configs/data/csl_smplx.yaml")),"val")
plans=json.load(open("outputs/sign_residual_flow/plans/csl.json"))
x=sp.inputs[I]; plan=plans["val"][I]; print(x["name"],x["text"],plan,len(sp.targets[I]))
G=Generator("outputs/sign_residual_flow/ckpt/csl.pt","cpu")
D={"gt":np.asarray(sp.targets[I],np.float32)}
dec=lambda y,tm:G.codec.decode(G.scale.inverse(y,tm),tm,G.fk).pose_133.float().numpy()[0]
with torch.no_grad():
    text,mask=G.tok.encode_batch([x["text"]],device=G.dev); lg=torch.tensor([1])
    P=G.book.batch([plan],None,G.dev)
    R=G.net.read(text,mask,lg,P["sign"],P["pieces"],P["item"])
    n=(1.092*R["units"].float()).round().long().clamp(10,100); M=int(n); tm=torch.ones(1,M,dtype=torch.bool)
    a,e=layout(R["log_len"],P["item"],tm); print("M",M,"d",(e-a).numpy().round(2))
    anc=G.net.anchors(R["state"],a,e,P["item"],tm)
    src=G.net.source(G.net.proto[P["sign"]],a,e,P["item"],tm)
    g=torch.Generator().manual_seed(stable_seed(f"csl:{x['name']}"))
    y0=src+.3*sample_smooth_gp_noise((1,M,128),device=G.dev,ell=G.net.gp_ell,generator=g)
    est=[]
    flow=G.net.flow
    def rec(*k,**w):
        o=flow(*k,**w); est.append(o.clone()); return o
    G.net.flow=rec
    y=G.net.rollout(text,mask,lg,tm,y0,anc,G.feel,None,base=src); G.net.flow=flow
    D|=dict(start=a.numpy()[0],end=e.numpy()[0],M=M,s=src.numpy()[0],est=torch.stack(est).numpy()[:,0],y0=y0.numpy()[0],mau=dec(src,tm),xp=dec(y0,tm))
    for k,z in enumerate(est): D[f"b{k+1}"]=dec(z,tm)
    # nhung lan xuat hien that trong tap huan luyen
    tr=torch.load("outputs/chereme_anchor_flow/v20/cache_caget/csl/train.pt",map_location="cpu",weights_only=True)
    g0=sys.argv[2]; c=0; L=[]
    for i,nm in enumerate(tr["names"]):
        for (q,u,v) in plans["train"][nm]:
            if q==g0: L.append((i,u,v,(v-u)*len(tr["y"][i])))
    print(g0,len(L)); L.sort(key=lambda z:z[3]); pick=[L[int(len(L)*f)] for f in (.25,.5,.8)]
    for k,(i,u,v,d) in enumerate(pick):
        t=tr["y"][i].float()[None]; w=torch.ones(1,t.shape[1],dtype=torch.bool); D[f"occ{k}"]=dec(t,w); D[f"occ{k}_w"]=np.array([u,v,t.shape[1]]); print(tr["names"][i],u,v,d)
    j=G.book.index[g0]; pr=G.net.proto[j][None]; w=torch.ones(1,6,dtype=torch.bool); D["proto"]=dec(pr,w); D["n"]=len(L)
print("err mau",np.abs(D["s"]-D["est"][-1]).mean())
np.savez(OUT+f"du_lieu_{I}.npz",**D)
