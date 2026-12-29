from ve import *
import numpy as np
CAT=(0,0,1,.80)
H=Hinh(1040,610)
# (a) mot luot qua mang
H.khung(4,4,1032,326,"#FCF0E6","(a) One Refinement Step",CAM)
# token vao
X=20
I=[("{{y}}~t~","128",THAN),("[[t]]","64","#D8B4E2"),("position","16","#BFD8C2"),("level","32","#F6D08A")]
for i,(t,d,c) in enumerate(I):
    y=52+i*40; H.o(X,y,82,30,c,"#4B5563",6,1.1,mo=.75); H.chu(X+33,y+15.5,t,15); H.chu(X+76,y+16,d,12,"#374151","end")
    H.ten([(X+82,y+15),(X+96,y+15),(X+96,127),(X+110,127)],d=1.6,dau=i==2)
H.cong(X+121,127,"C",11); H.ten([(X+132,127),(X+148,127)])
H.khoi(X+150,104,58,46,"MLP","#fff",CAM,15); H.lua(X+208,105,18)
H.chu(X+179,163,"240→1024",12,XAM)
sx=X+240; H.ten([(X+208,127),(sx-11,127)]); H.cong(sx,127)
H.khoi(sx-54,50,108,32,"anchor {{a}}","#fff",LUC,14.5); H.lua(sx+54,51,18); H.ten([(sx,82),(sx,115)],LUC)
H.khoi(sx-70,186,140,32,"feedback {{r}} · MLP","#fff",LAM,13.5); H.lua(sx+70,187,18); H.ten([(sx,186),(sx,139)],LAM)
# chuoi vao
qx=356; 
cy=292
H.o(X,240,274,76,"#fff","#D1D5DB",8,1); H.raw("");H.chu(X+12,256,"input sequence",12.5,XAM,"start")
for i in range(5): H.tok(X+12+i*16,cy-13,"#C9CDD3",13,vien="#6B7280")
H.tok(X+100,cy-13,"#fff",13,vien="#B91C1C",mo=1)
for i in range(8): H.o(X+124+i*17,cy-14,14,15,"#F8D9BF",CAM,3,1)
H.chu(X+50,cy+12,"text",12.5,XAM); H.chu(X+103,cy+12,"language",12,"#B91C1C"); H.chu(X+203,cy+12,"[[M]] motion tokens",12.5,CAM)
H.ten([(sx+11,127),(344,127),(344,229),(X+184,229),(X+184,cy-16)],CAM,2)
# LLM
H.o(qx+30,42,352,250,"#FFF9E8","#C99A1B",12,1.8,bong=True); H.lua(qx+382,44,24); H.chu(qx+206,60,"Bidirectional Qwen3",16.5,dam=True); H.chu(qx+206,310,"hidden 1024 · 16 heads · FFN 3072",12.5,XAM)
H.o(qx+58,80,296,186,"#fff","#C99A1B",9,1.2,"5 4"); H.chu(qx+332,250,"×28",15.5,dam=True)
yy=172; xs=[qx+72,qx+116,qx+190,qx+216,qx+260,qx+328]
def cot(x,w,t,nen,vien,cao=112): H.khoi(x,yy-cao/2,w,cao,[],nen,vien,r=6,bong=False); H.chu(x+w/2,yy,t,14,dam=True,xoay=-90)
cot(qx+82,28,"RMSNorm","#E5E7EB","#6B7280"); cot(qx+124,44,"","#D9EDF4","#2F7C96"); H.chu(qx+138,yy,"Self-Attention",13.5,dam=True,xoay=-90); H.chu(qx+155,yy,"bidirectional",12,xoay=-90)
H.cong(qx+190,yy,r=9); cot(qx+212,28,"RMSNorm","#E5E7EB","#6B7280"); cot(qx+254,44,"","#FBE3CF",CAM); H.chu(qx+276,yy,"SwiGLU",14.5,dam=True,xoay=-90); H.cong(qx+320,yy,r=9)
H.ten([(qx-24+0,yy),(qx-24,yy)],dau=False) if False else None
H.ten([(X+274,cy-2),(qx+12,cy-2),(qx+12,yy),(qx+80,yy)])
for a,b in((110,123),(168,180),(199,211),(240,253),(298,310)): H.ten([(qx+a,yy),(qx+b,yy)],d=1.7)
H.ten([(qx+68,yy),(qx+68,96),(qx+190,96),(qx+190,yy-10)],d=1.5); H.ten([(qx+205,yy),(qx+205,96),(qx+320,96),(qx+320,yy-10)],d=1.5)
# dau ra
ox=qx+410; H.ten([(qx+329,yy),(ox-7,yy)])
H.khoi(ox-6,yy-34,80,68,["LN","×(1+[[γ]]) + [[β]]"],"#fff",CAM,12.5); H.lua(ox+74,yy-33,18)
H.khoi(ox-14,76,100,32,"[[t]], level → MLP","#fff","#8A4FA8",12.2); H.ten([(ox+36,108),(ox+36,yy-35)],"#8A4FA8")
H.ten([(ox+74,yy),(ox+90,yy)]); H.khoi(ox+91,yy-23,52,46,"MLP","#fff",CAM,15); H.lua(ox+143,yy-22,18); H.chu(ox+117,yy+37,"zero-init",12.5,XAM)
H.ten([(ox+143,yy),(ox+180,yy)]); H.chu(ox+160,yy-14,"[[Δ]]~θ~",15.5)
px=ox+192; H.cong(px,yy,mau=CAM,nen="#FFE3CC",r=12)
for j,c in enumerate(BON):
    for i in range(4): H.tok(px-28+i*14.5,50+j*14.5,c,12,net=True,mo=.35)
H.chu(px-42,78,"{{s}}",18); H.ten([(px,110),(px,yy-13)],CAM,2.4)
H.ten([(px,yy+12),(px,yy+42)],CAM,2.4)
for j,c in enumerate(BON):
    for i in range(4): H.tok(px-28+i*14.5,yy+46+j*14.5,c,12)
H.mu(px-44,yy+76,"x",19)
# (b)
H.khung(4,340,1032,266,"#EEF1FA","(b) Six Steps, Coarse to Fine",DAM[THAN])
S=[(0,0,0),(.35,.22,.16),(.65,.48,.36),(.85,.74,.64),(.95,.90,.85),(.98,.97,.95),(1,1,1)]
gx,gy,gw,gh=62,382,250,178
H.o(gx,gy,gw,gh,"#fff","#9CA3AF",2,1)
for v in(0,.5,1):
    y=gy+gh-8-(gh-16)*v; H.raw(f'<path d="M{gx} {y}H{gx+gw}" stroke="#E5E7EB" stroke-width="1"/>'); H.chu(gx-8,y,{0:"0",.5:"0.5",1:"1"}[v],12.5,XAM,"end")
MG=["#B45309","#2F7C96","#6B7280"]
for g in(2,1,0):
    p=[(gx+14+(gw-28)*k/6,gy+gh-8-(gh-16)*S[k][g]) for k in range(7)]
    H.raw(f'<polyline points="{" ".join(f"{a:.1f},{b:.1f}" for a,b in p)}" fill="none" stroke="{MG[g]}" stroke-width="2.2"/>')
    for a,b in p: H.raw(f'<circle cx="{a:.1f}" cy="{b:.1f}" r="3.4" fill="{MG[g]}"/>')
for k in range(6): H.chu(gx+14+(gw-28)*(k+.5)/6,gy+gh+13,str(k+1),12.5,XAM)
H.chu(gx+gw/2,gy+gh+32,"step",13.5); H.chu(24,gy+gh/2,"progress [[t]]",14,xoay=-90)
for g,t in enumerate(["coarse","middle","fine"]):
    y=gy+gh-62+g*19; H.raw(f'<path d="M{gx+gw-94} {y}h20" stroke="{MG[g]}" stroke-width="2.4"/>'); H.chu(gx+gw-68,y,t,13,neo="start")
# hang token
tx=336
for i in range(12):
    g=0 if i%4==0 else 1 if i%4==2 else 2; H.tok(tx+4+i*16,384+0,MG[g],13,mo=.8,vien="#374151")
H.chu(tx+212,391,"token level by position",13.5,XAM,"start")
for k in range(1,7):
    x=tx-6+(k-1)*115; H.anh(f"buoc{k}_0",x,424,116,cat=CAT); 
    H.chu(x+58,536,f"step {k}",14.5,dam=k==6,mau=CAM if k==6 else MUC)
    if k<6: H.ten([(x+107,546+18),(x+123,546+18)],LAM,1.8) if False else None
H.ten([(tx+20,556),(tx+672,556)],LAM,2); H.mu(tx+300,578,"x",17,LAM); H.chu(tx+312,579,"after each step, sign “treat”",13.5,LAM,"start")
H.luu("h4")
