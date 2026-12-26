from ve import *
import numpy as np
D=np.load(P/"du_lieu_78.npz"); M=int(D["M"]); st,en=D["start"],D["end"]
C="#F3A56B"; CD="#B05A17"; CAT=(0,0,1,.80)
H=Hinh(1040,640)
# (a)
H.khung(4,4,1032,262,"#FCF0E6","(a) Building a Sign Prototype: 吃 · eat",CAM)
Y=[42,112,182]; L=[(3.0,"3.0"),(3.75,"3.7"),(5.25,"5.2")]
for r in range(3):
    n=[3,4,6][r]; w=52; X=22; W=44+(n-1)*36+30
    H.o(X,Y[r],n*37+34,62,"#fff" if r<2 else "#F3F4F6",CD if r<2 else "#9CA3AF",8,1.4,"" if r<2 else "5 4")
    ids={3:[0,2,5],4:[0,2,3,5],6:range(6)}[n]
    for k,i in enumerate(ids): H.anh(f"lan{r}_{i}",X+4+k*37,Y[r]+4,64,cat=CAT,mo=1 if r<2 else .38)
    H.chu(X+n*37+44,Y[r]+20,f"{L[r][1]} tokens",13.5,XAM,"start") if r<2 else None
    # 6 pha
    if r<2:
        H.ten([(X+n*37+40,Y[r]+36),(318,Y[r]+36)]); 
        for k in range(6): H.tok(324+k*20,Y[r]+27,C,17)
        H.ten([(446,Y[r]+36),(478,Y[r]+36),(478,Y[1]+36),(508,Y[1]+36)],dau=r==1)
H.chu(383,51,"6 phases",15,dam=True)
H.chu(292,Y[2]+20,"5.2 tokens",13.5,XAM,"start")
H.ten([(284,Y[2]+36),(424,Y[2]+36)],"#9CA3AF",1.8,"5 4"); H.cong(440,Y[2]+36,"x",13,"#B91C1C","#FEE2E2")
H.dong(464,Y[2]+36,["current clip","held out"],14,mau="#B91C1C",neo="start",dam=True)
H.khoi(510,Y[1]+10,100,52,["Shrinkage","Mean"],"#fff",CD,14.5)
H.chu(560,Y[1]-6,"[[n]] = 766 uses",14,XAM); H.chu(383,Y[1]+58,"⋮",18,XAM)
H.ten([(610,Y[1]+36),(640,Y[1]+36)])
H.o(644,66,378,158,"#fff",CD,10,1.6,bong=True)
for i in range(6): H.anh(f"pha_{i}",648+i*60,74,72,cat=CAT)
for i in range(6):
    for j,c in enumerate(BON): H.tok(674+i*60,139+j*15.5,c,13)
    H.chu(680+i*60,211,str(i+1),12.5,XAM)
H.chu(836,48,"prototype {{P}}~g~ ∈ ℝ^(6×128)",16)
H.bang(1022,68,22)
# (b)
H.khung(4,276,1032,360,"#EAF4EE","(b) Laying Out Prototypes and Anchors in Time",LUC)
TX,TW=150,870; u=TW/M
T=["start","你们 · you","吃 · eat","什么 · what","我 · I","请 · treat","end"]
ty=310
for i in range(7):
    a,b=st[i],en[i]; H.o(TX+a*u,ty,(b-a)*u-1.5,26,KH[i],"#4B5563",4,1,mo=.75); H.chu(TX+(a+b)/2*u,ty+13.5,T[i],13.5 if i else 11)
H.chu(140,ty+13,"signs, [[d]]~k~",14,neo="end")
own=[int(((m+.5)>=en).sum()) for m in range(M)]
for m in range(M): H.o(TX+m*u+3,ty+36,u-7,14,KH[own[m]],"#4B5563",3,.9)
H.chu(140,ty+43,"[[M]] = 24 tokens",14,neo="end")
# neo: vi tri trong ky hieu
ny=ty+62; nh=44
H.o(TX,ny,TW-1.5,nh,"#fff","#D1D5DB",4,1)
for i in range(7):
    ms=[m for m in range(M) if own[m]==i]; p=[(TX+(m+.5)*u,ny+nh-4-(nh-8)*min(1,max(0,(m+.5-st[i])/(en[i]-st[i])))) for m in ms]
    dm=["#6B7280","#2F6FA8","#C2661B","#3F8B3C","#8A4FA8","#A9820F","#6B7280"][i]
    H.raw(f'<path d="M{TX+st[i]*u:.1f} {ny+nh-4}L{TX+en[i]*u-2:.1f} {ny+4}" stroke="{dm}" stroke-width="1.6"/>')
    for x,y in p: H.raw(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.4" fill="{dm}"/>')
H.chu(140,ny+nh/2,"anchor phase [[u]]~m~",14,neo="end")
# mau va ket qua
my=ny+nh+12
for i in range(1,6):
    x=TX+(st[i]+en[i])/2*u
    H.anh(f"mau_{i}",x-49,my,98,cat=CAT); H.anh(f"b6_{i}",x-49,my+100,98,cat=CAT)
    H.ten([(x+58,my+44),(x+58,my+130)],CAM,2)
H.chu(140,my+42,"prototype {{s}}",16,neo="end",dam=False)
H.mu(76,my+140,"x",18); H.chu(140,my+142,"=  {{s}} + [[Δ]]~θ~",16,neo="end")
H.chu(TX+(st[1]+en[1])/2*u+66,my+87,"[[Δ]]~θ~",15,CAM,"start")
H.luu("h3")
