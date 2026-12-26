import json, sys, numpy as np, torch
from numba import njit
from PIL import Image
sys.path.insert(0,"/home/haipd/SLP")
from slp.evaluation.smplx_fk import SMPLXJoints
SEG=json.load(open("/home/haipd/SLP/third_party/SOKE/deps/smpl_models/smplx_vert_segmentation.json"))
# as in methods/chereme_anchor_flow/render_vis.py
def _smplx_vertices(fk: SMPLXJoints, seq_norm: np.ndarray) -> np.ndarray:
    chunks = []
    for part in np.array_split(seq_norm, 1 + len(seq_norm) // 64):
        f = torch.as_tensor(part, dtype=torch.float32, device=fk.device) * fk.std + fk.mean
        z = torch.zeros(len(f), 3, device=fk.device)
        o = fk.layer(
            betas=fk.shape.expand(len(f), -1),
            global_orient=z,
            body_pose=torch.cat([z.repeat(1, 11), f[:, :30]], dim=1),
            left_hand_pose=f[:, 30:75],
            right_hand_pose=f[:, 75:120],
            jaw_pose=f[:, 120:123],
            leye_pose=z,
            reye_pose=z,
            expression=f[:, 123:],
        )
        chunks.append((o.vertices - o.joints[:, :1]).cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)
@njit
def rast(v,nrm,faces,w,h,cx,cy,sc):
    N=np.zeros((h,w,3),np.float32); Z=np.full((h,w),-1e9,np.float32); F=np.full((h,w),-1,np.int32)
    for n in range(len(faces)):
        i,j,k=faces[n]
        x=(v[i,0]-cx)*sc+w/2; y=(cy-v[i,1])*sc+h/2
        a=(v[j,0]-v[i,0])*sc; b=(v[i,1]-v[j,1])*sc; c=(v[k,0]-v[i,0])*sc; d=(v[i,1]-v[k,1])*sc
        det=a*d-b*c
        if abs(det)<1e-9: continue
        for py in range(max(0,int(y+min(0.,b,d))),min(h,1+int(y+max(0.,b,d)))):
            for px in range(max(0,int(x+min(0.,a,c))),min(w,1+int(x+max(0.,a,c)))):
                u=((px-x)*d-(py-y)*c)/det; t=((py-y)*a-(px-x)*b)/det; s=1-u-t
                if min(s,t,u)<-1e-4: continue
                z=v[i,2]*s+v[j,2]*u+v[k,2]*t
                if z<=Z[py,px]: continue
                Z[py,px]=z; F[py,px]=n
                for m in range(3): N[py,px,m]=nrm[i,m]*s+nrm[j,m]*u+nrm[k,m]*t
    return N,Z,F
class R:
    def __init__(s):
        s.fk=SMPLXJoints(device="cpu") if "device" in SMPLXJoints.__init__.__code__.co_varnames else SMPLXJoints()
        s.f=np.asarray(s.fk.layer.faces,np.int64)
        s.n=len(s.fk.layer.v_template)
    def verts(s,seq): return _smplx_vertices(s.fk,np.asarray(seq,np.float32))
    def mau(s,che="don",don=(122,160,178)):
        c=np.full((s.n,3),don,np.float32)
        if che=="bon":
            T=(126,140,214); A=(78,176,164); L=(240,168,66); H=(228,108,102)
            c[:]=T
            for k in("leftArm","rightArm","leftForeArm","rightForeArm"): c[SEG[k]]=A
            for k in("leftHand","leftHandIndex1"): c[SEG[k]]=L
            for k in("rightHand","rightHandIndex1"): c[SEG[k]]=H
        for k in("eyeballs",): c[SEG[k]]=np.array([235,240,244]) if che=="don" else c[SEG[k]]
        return c
    def ve(s,v,col,w=420,h=440,cx=0.,cy=.33,sc=560,ss=3,verts=None):
        W,H=w*ss,h*ss; fa=s.f
        if verts is not None:
            m=np.zeros(s.n,bool); m[verts]=True; fa=fa[m[fa].all(1)]
        fn=np.cross(v[s.f[:,1]]-v[s.f[:,0]],v[s.f[:,2]]-v[s.f[:,0]]); nr=np.zeros_like(v)
        for q in range(3): np.add.at(nr,s.f[:,q],fn)
        nr/=np.linalg.norm(nr,axis=1,keepdims=True)+1e-12
        N,Z,F=rast(v,nr.astype(np.float32),fa,W,H,cx,cy,sc*ss)
        hit=F>=0; N/=np.linalg.norm(N,axis=2,keepdims=True)+1e-9
        def d(l): l=np.array(l,np.float32); l/=np.linalg.norm(l); return np.clip(N@l,0,1)
        key=d((-.45,.6,.75)); fill=d((.8,.1,.5)); hemi=.5+.5*N[...,1]
        hv=np.array((-.45,.6,1.75)); hv/=np.linalg.norm(hv); spec=np.clip(N@hv.astype(np.float32),0,1)**28
        rim=(1-np.clip(N[...,2],0,1))**3
        I=.36+.50*key+.14*fill+.16*hemi
        fc=col[fa].mean(1); base=np.zeros((H,W,3),np.float32); base[hit]=fc[F[hit]]
        rgb=base*I[...,None]+255*.13*spec[...,None]-base*.22*rim[...,None]
        # bong gan: do sau lech
        from scipy.ndimage import gaussian_filter
        zz=np.where(hit,Z,Z[hit].min() if hit.any() else 0); b=gaussian_filter(zz,9*ss/3); ao=np.clip((b-zz)*7,0,.35); rgb*=(1-ao)[...,None]
        im=np.dstack([np.clip(rgb,0,255),hit*255.]).astype(np.float32)
        im[...,:3]*=im[...,3:]/255
        im=im.reshape(h,ss,w,ss,4).mean((1,3)); a=im[...,3:]; im[...,:3]=np.where(a>0,im[...,:3]*255/np.maximum(a,1e-6),0)
        return Image.fromarray(np.clip(im,0,255).astype(np.uint8),"RGBA")
