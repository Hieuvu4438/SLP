import sys, numpy as np
sys.path.insert(0,"/tmp/claude-1007/s/271475441478/scratchpad/fig")
from render import *
O="/tmp/claude-1007/s/271475441478/scratchpad/fig/"; which=sys.argv[1]
D=np.load(O+"du_lieu_78.npz"); r=R(); xam=(138,176,192); c=r.mau(don=xam); b=r.mau("bon")
st,en=D["start"],D["end"]; mid=[int(4*(a+e)/2) for a,e in zip(st,en)]
K=dict(w=400,h=400,cy=.40,cx=-.0,sc=560,ss=2)
def luu(im,n): im.save(O+f"img/{n}.png")
if which=="a":
    for k in("mau","b6"):
        V=r.verts(D[k][mid]); 
        for i in range(7): luu(r.ve(V[i],c,**K),f"{k}_{i}")
if which=="b":
    for k in range(1,7):
        V=r.verts(D[f"b{k}"][[mid[5],mid[6]-2]])
        for i in range(2): luu(r.ve(V[i],c,**K),f"buoc{k}_{i}")
    V=r.verts(D["xp"][mid])
    for i in (5,): luu(r.ve(V[i],c,**K),f"xp_{i}")
if which=="c":
    V=r.verts(D["gt"][np.linspace(6,len(D["gt"])-14,5).astype(int)])
    K2=dict(K,sc=500,cy=.42)
    for i in range(5): luu(r.ve(V[i],c,**K2),f"that_{i}"); luu(r.ve(V[i],b,**K2),f"that4_{i}")
    P=dict(than=["head","neck","spine","spine1","spine2","leftShoulder","rightShoulder","hips","leftEye","rightEye","eyeballs"],tay=["leftArm","leftForeArm","rightArm","rightForeArm"],trai=["leftHand","leftHandIndex1"],phai=["rightHand","rightHandIndex1"])
    v=V[4]
    for n,ks in P.items():
        idx=sorted({q for k in ks if k in SEG for q in SEG[k]}); p=v[idx]; lo,hi=p.min(0),p.max(0)
        kw=dict(K); 
        if n=="tay": kw|=dict(cx=(lo[0]+hi[0])/2,cy=(lo[1]+hi[1])/2,sc=370/(hi[0]-lo[0]))
        if n in("trai","phai"): kw|=dict(cx=(lo[0]+hi[0])/2,cy=(lo[1]+hi[1])/2,sc=330/max(hi[0]-lo[0],hi[1]-lo[1]))
        luu(r.ve(v,b,**kw,verts=idx),f"phan_{n}")
if which=="d":
    for k in range(3):
        u,v_,T=D[f"occ{k}_w"]; q=D[f"occ{k}"]; f=np.linspace(u*len(q),v_*len(q),7); f=((f[:-1]+f[1:])/2).astype(int).clip(0,len(q)-1)
        V=r.verts(q[f])
        for i in range(6): luu(r.ve(V[i],c,**K),f"lan{k}_{i}")
    V=r.verts(D["proto"][[2,6,10,14,18,22]])
    for i in range(6): luu(r.ve(V[i],c,**K),f"pha_{i}")
