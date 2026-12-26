from ve import *
CAT=(0,0,1,.80)
H=Hinh(1040,500)
W=[318,318,376]; XX=[4,332,660]
nen=["#EEF1FA","#F3F4F6","#FCF0E6"]; tua=["Stage 1: Motion Tokenizer","Stage 2: Base Model","Stage 3: Prototype Refinement"]; mau=[DAM[THAN],"#374151",CAM]
for i in range(3): H.khung(XX[i],4,W[i],452,nen[i],tua[i],mau[i])
for i in(0,1): H.raw(f'<polygon points="{XX[i+1]-11},218 {XX[i+1]+7},232 {XX[i+1]-11},246" fill="#374151"/>')
# --- chang 1
x=XX[0]
def ma(y,e,d,anh1="that4_4",anh2="that_4"):
    H.anh(anh1,x+2,y-28,74,cat=CAT); H.ten([(x+75,y),(x+89,y)],d=1.6)
    H.thang(x+91,y-30,42,60,1,.6,chu="ℰ",cs=21); (H.lua if e else H.bang)(x+133,y-30,20)
    H.ten([(x+133,y),(x+145,y)],d=1.6); H.luoi(x+148,y-20,2,8.6,1.8); H.ten([(x+169,y),(x+181,y)],d=1.6)
    H.thang(x+183,y-30,42,60,.6,1,chu="𝒟",cs=21); (H.lua if d else H.bang)(x+225,y-30,20)
    H.ten([(x+225,y),(x+239,y)],d=1.6); H.anh(anh2,x+238,y-28,74,cat=CAT)
H.chu(x+14,54,"Reconstruction",15,neo="start",dam=True); H.chu(x+304,54,"20k steps",13.5,XAM,"end"); ma(108,1,1)
H.ten([(x+275,140),(x+275,164),(x+206,164)],TIM); H.ten([(x+39,140),(x+39,164),(x+108,164)],TIM); H.ton_that(x+157,164,"rec",w=64)
H.raw(f'<path d="M{x+14} 206H{x+304}" stroke="#C7CCDA" stroke-width="1.2" stroke-dasharray="4 4"/>')
H.chu(x+14,232,"Encoder Refinement",15,neo="start",dam=True); H.chu(x+304,232,"2k steps",13.5,XAM,"end"); ma(290,1,0)
H.khoi(x+93,346,132,34,"generator","#FFF3CF","#C99A1B",14.5); H.bang(x+225,347,20)
H.ten([(x+158,313),(x+158,344)],hai=True,d=1.7)
H.ton_that(x+62,412,"rec",w=64); H.cong(x+110,412,r=8); H.ton_that(x+158,412,"3D",w=64); H.cong(x+206,412,r=8); H.ton_that(x+254,412,"drift",w=64)
# --- chang 2
x=XX[1]
B=[("All datasets, LoRA","10k steps",["DGS","CSL","ASL"],"LoRA","flow"),("All datasets, full","6k steps",["DGS","CSL","ASL"],"","flow"),("Per dataset","2k–3.5k steps",["CSL"],"","flow"),("Per dataset, 6-step rollout","",["CSL"],"","DTW")]
for i,(t,b,ds,lo,l) in enumerate(B):
    y=54+i*101; H.chu(x+14,y,t,14.5,neo="start",dam=True); H.chu(x+304,y+0,b,12.8,XAM,"end") if i<3 else H.chu(x+304,y+0,"≤ 2.4k steps",12.8,XAM,"end")
    cy=y+45
    for k,d in enumerate(ds[::-1]):
        X,Yy=x+18+(len(ds)-1-k)*13,cy-20+(k)*4-(len(ds)-1)*2
        H.raw(f'<path d="M{X} {Yy+6}V{Yy+34}A23 6 0 0 0 {X+46} {Yy+34}V{Yy+6}" fill="#DCE9F5" stroke="{LAM}" stroke-width="1.3"/><ellipse cx="{X+23}" cy="{Yy+6}" rx="23" ry="6" fill="#F1F7FC" stroke="{LAM}" stroke-width="1.3"/>'); 
    H.chu(x+18+23,cy+3+(len(ds)-1)*2,"×3" if len(ds)==3 else "×1",14.5,LAM,dam=True)
    H.ten([(x+(92 if len(ds)==3 else 66),cy),(x+110,cy)])
    H.khoi(x+112,cy-24,92,48,"Qwen3","#FFF3CF","#C99A1B",15.5)
    if lo: H.bang(x+204,cy-23,20); H.khoi(x+134,cy+16,50,20,"LoRA","#fff",CAM,11.5,bong=False,r=5); H.lua(x+186,cy+20,17)
    else: H.lua(x+204,cy-23,21)
    H.ten([(x+206,cy),(x+236,cy)]); H.ton_that(x+270,cy,l,w=64)
    if i==3: H.ten([(x+178,cy+25),(x+178,cy+38),(x+138,cy+38),(x+138,cy+26)],LAM,1.7); H.chu(x+190,cy+36,"6 steps",12.5,LAM,"start")
# --- chang 3
x=XX[2]
H.chu(x+14,54,"Phase 1: Aligned Flow Matching",15,neo="start",dam=True); H.chu(x+362,54,"3k steps",13.5,XAM,"end")
def ts(x0,y,wd,w,**k):
    p=x0
    for i,d in enumerate(wd): H.o(p,y,w*d-1.5,15,KH[i],"#4B5563",3,.9,**k); p+=w*d
def mang(cy):
    H.khoi(x+118,cy-27,88,54,"Qwen3","#FFF3CF","#C99A1B",15.5); H.lua(x+206,cy-26,21)
ts(x+16,84,[.08,.2,.2,.14,.14,.16,.08],128); H.chu(x+80,113,"true boundaries",13,XAM)
cy=152
for j,c in enumerate(BON):
    for i in range(4): H.tok(x+16+i*13,cy-25+j*13,c,11,net=True,mo=.35)
H.chu(x+42,cy+39,"prototype {{s}}",13.5); H.ten([(x+70,cy),(x+116,cy)]); H.ten([(x+148,92),(x+162,92),(x+162,cy-28)])
mang(cy); H.ten([(x+208,cy),(x+232,cy)]); H.luoi(x+235,cy-25,4,11,2); H.mu(x+260,cy+38,"x",16)
H.ten([(x+288,cy),(x+306,cy)]); H.ton_that(x+338,cy,"flow",w=62)
for j,c in enumerate(BON):
    for i in range(3): H.tok(x+319+i*13,84+j*0,THAN if j==0 else c,11) if j==0 else None
H.chu(x+338,108,"target {{x}}",13.5); H.ten([(x+338,117),(x+338,cy-15)],TIM); H.dong(x+334,cy+37,["+ length,","duration"],13,mau=TIM)
H.raw(f'<path d="M{x+14} 214H{x+362}" stroke="#E3C4AC" stroke-width="1.2" stroke-dasharray="4 4"/>')
H.chu(x+14,236,"Phase 2: Six-Step Rollout",15,neo="start",dam=True); H.chu(x+362,236,"1.2k steps",13.5,XAM,"end")
ts(x+16,262,[.08,.16,.24,.12,.16,.16,.08],128); H.chu(x+80,291,"predicted boundaries",13,XAM)
cy=334
for j,c in enumerate(BON):
    for i in range(4): H.tok(x+16+i*13,cy-25+j*13,c,11,net=True,mo=.35)
H.ten([(x+70,cy),(x+116,cy)]); H.ten([(x+148,270),(x+162,270),(x+162,cy-28)]); mang(cy)
H.ten([(x+208,cy),(x+230,cy)]); H.thang(x+232,cy-28,38,56,.6,1,chu="𝒟",cs=20); H.bang(x+270,cy-28,19)
H.ten([(x+270,cy),(x+284,cy)]); H.anh("b6_5",x+278,cy-38,92,cat=CAT)
H.ten([(x+251,cy+30),(x+251,cy+45),(x+162,cy+45),(x+162,cy+29)],LAM,2); H.chu(x+206,cy+57,"feedback {{r}}, 6 steps",13,LAM)
H.ton_that(x+52,424,"DTW",w=64); H.cong(x+106,424,r=8); H.ton_that(x+160,424,"dyn",w=64,cs=16); H.cong(x+214,424,r=8); H.ton_that(x+268,424,"amp",w=64,cs=16)
H.ten([(x+338,cy+38),(x+338,424),(x+309,424)],TIM)
H.o(4,464,1032,32,"#F3F4F6","none",10,0)
X=24; H.lua(X,480,20); H.chu(X+15,480,"trainable",14,neo="start"); X+=104; H.bang(X,480,19); H.chu(X+15,480,"frozen",14,neo="start"); X+=112
H.tok(X,473,THAN,14,net=True,mo=.35); H.chu(X+20,480,"prototype",14,neo="start"); X+=122; H.ton_that(X+16,480,"",w=32,h=22,cs=15); H.chu(X+40,480,"loss",14,neo="start"); X+=98
H.raw(f'<polygon points="{X},472 {X+13},480 {X},488" fill="#374151"/>'); H.chu(X+20,480,"initialized from previous stage",14,neo="start")
H.luu("h5")
