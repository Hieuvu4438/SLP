from ve import *
import numpy as np
D=np.load(P/"du_lieu_78.npz"); M=int(D["M"]); st,en=D["start"],D["end"]
TEN=[("",""),("你们","you"),("吃","eat"),("什么","what"),("我","I"),("请","treat"),("","")]
CAT=(0,.0,1,.80)
H=Hinh(1040,632)
# ---------------- (a)
H.khung(4,4,196,580,"#EEF1FA","(a) Motion Tokenizer",cs=16)
def nguoi(y,pre,ids,w=88,buoc=40,x0=13):
    for k,i in enumerate(ids): H.anh(f"{pre}_{i}",x0+k*buoc,y,w,cat=CAT)
nguoi(40,"that4",[0,2,3])
H.chu(102,124,"{{X}} ∈ ℝ^(4M×133)",15)
H.ten([(102,136),(102,152)])
H.thang(52,154,100,52,1,.62,huong="doc",chu="ℰ",cs=25); H.bang(163,166,20)
H.ten([(102,208),(102,224)])
gw,gh=H.luoi(102-53,228,7,13)
H.chu(102,302,"{{x}} ∈ ℝ^(M×128)",15)
H.ten([(102,314),(102,330)])
H.thang(52,332,100,52,.62,1,huong="doc",chu="𝒟",cs=25); H.bang(163,344,20)
H.ten([(102,386),(102,402)])
nguoi(404,"that",[0,2,3])
# chu giai luong
for i,(c,t) in enumerate(zip(BON,["body, face","arms","left hand","right hand"])):
    x,y=18+88*(i%2),520+24*(i//2); H.tok(x,y,c,14); H.chu(x+20,y+7.5,t,13,neo="start")
# ---------------- (b)
X0=210; CY=230
H.khung(X0,CY,826,354,"#FCF0E6","(c) Prototype Refinement in Six Steps",CAM,cs=16)
X0=210; CY=230; H.khung(X0,4,826,216,"#EAF4EE","(b) Text Reading and Duration Prediction",LUC,cs=16)
H.o(X0+14,42,142,62,"#fff","#9AA3AF",8,1.2,bong=True)
H.chu(X0+85,62,"“你们吃点什么，我请客。”",11.8); H.chu(X0+85,84,"“What will you eat? My treat.”",10.2,XAM,ng=True)
H.ten([(X0+85,106),(X0+85,128)])
H.khoi(X0+24,130,122,42,["Sign","Planner"],"#E5E7EB","#6B7280",14); H.bang(X0+146,131,20)
# day vao LLM
LX=X0+330
H.ten([(X0+158,72),(X0+184,72)])
for i in range(7): H.tok(X0+188+i*16,65,"#C9CDD3",13,vien="#6B7280")
H.chu(X0+243,52,"text tokens",13.5,XAM)
H.ten([(X0+148,151),(X0+184,151)])
for i in range(7): H.tok(X0+188+i*16,144,KH[i],13,vien="#4B5563")
H.chu(X0+243,171,"sign plan",13.5,XAM)
H.ten([(X0+301,72),(LX,72)]); H.ten([(X0+301,151),(LX,151)])
H.khoi(LX,46,104,130,["Bidirectional","Qwen3"],"#FFF3CF","#C99A1B",15.5); H.lua(LX+104,47,23)
H.ten([(LX+104,72),(LX+128,72)]); H.khoi(LX+130,54,92,36,["Length","Predictor"],"#fff",LUC,13); H.lua(LX+222,54,18)
H.ten([(LX+222,72),(LX+246,72)]); H.chu(LX+275,72,"[[M]] = 24",15.5)
H.ten([(LX+104,151),(LX+128,151)])
for i in range(7): H.tok(LX+131+i*12.5,145,KH[i],11,vien="#4B5563")
H.chu(LX+173,130,"{{h}}~k~",16)
H.ten([(LX+220,151),(LX+246,151)]); H.khoi(LX+248,131,88,40,["Duration","Predictor"],"#fff",LUC,13); H.lua(LX+336,131,18)
H.ten([(LX+336,151),(LX+362,151)]); H.chu(LX+378,151,"[[d]]~k~",17)
H.ten([(LX+38,176),(LX+38,CY+134)],"#C99A1B",1.8,"4 3.5",dau=False)
# truc thoi gian that
TX,TW=X0+16,794; TY=184
u=TW/M
for i in range(7):
    a,b=st[i],en[i]; H.o(TX+a*u,TY,(b-a)*u-1.5,26,"#fff","none",4,0); H.o(TX+a*u,TY,(b-a)*u-1.5,26,KH[i],"#4B5563",4,1,mo=.75)
    if TEN[i][1]: H.chu(TX+(a+b)/2*u,TY+13.5,f"{TEN[i][0]} · {TEN[i][1]}",13)
H.chu(TX+(st[0]+en[0])/2*u,TY+13.5,"start",10.5); H.chu(TX+(st[6]+en[6])/2*u,TY+13.5,"end",13)
H.ten([(LX+378,163),(LX+378,TY-2)])
# ---------------- (c)
# kho mau
KX=X0+14; 
for k in (2,1,0): H.o(KX+6*k,CY+48+6*(2-k)-6,104,86,"#fff",CAM,7,1.3)
H.anh("pha_2",KX+20,CY+55,64,cat=CAT); 
for i in range(6): H.tok(KX+11+i*14,CY+119,KH[2],10.5,vien="#4B5563")
H.chu(KX+58,CY+153,"Prototype Bank",14.5,CAM,dam=True); H.bang(KX+113,CY+44,20)
H.ten([(KX+118,CY+94),(KX+168,CY+94)]); H.dong(KX+142,CY+80,["lay out"],12,mau=XAM); H.dong(KX+142,CY+107,["[[d]]~k~"],13.5)
# mau trai thoi gian s
SX=KX+172; m=9; cot=[0,1,2,2,3,4,4,5,6]
for i in range(m):
    for j,c in enumerate(BON): H.tok(SX+i*15.5,CY+64+j*15.5,c,13,net=True,mo=.35)
H.chu(SX+69,CY+49,"prototype {{s}}",15)
H.ten([(SX+69,CY+128),(SX+69,CY+160)]); H.cong(SX+69,CY+171)
H.nhieu(KX+72,CY+197,5,11,2.2); H.chu(KX+42,CY+224,"0.3 {{ε}}",15.5)
H.ten([(KX+140,CY+224),(KX+155,CY+224),(KX+155,CY+171),(SX+58,CY+171)])
H.ten([(SX+69,CY+182),(SX+69,CY+200)]); H.luoi(SX,CY+203,m,13,mo=.6); H.chu(SX+69,CY+277,"{{y}}~t~",17)
# neo
AX=SX+176; H.raw(f'<rect x="{AX-6}" y="{CY+40}" width="118" height="18" fill="#FCF0E6"/>'); H.chu(AX+52,CY+49,"sign anchor {{a}}",14.5)
for i in range(m): H.tok(AX-18+i*15.5,CY+62,"#fff",13,mo=1); H.tok(AX-18+i*15.5,CY+62,KH[cot[i]],13,vien="#4B5563")
H.ten([(AX+52,211),(AX+52,CY+37)])
H.lua(AX+134,CY+56,18)
# LLM
QX,QY,QW,QH=AX-4,CY+134,112,134
H.khoi(QX,QY,QW,QH,["Bidirectional","Qwen3"],"#FFF3CF","#C99A1B",15.5); H.lua(QX+QW,QY,23)
H.ten([(AX+52,CY+79),(AX+52,QY-1)])
H.ten([(SX+139,CY+233),(QX-1,CY+233)])
# cau
for i in range(5): H.tok(QX-88+i*13.5,QY+26,"#C9CDD3",11,vien="#6B7280")
H.chu(QX-55,QY+14,"text",13,XAM); H.ten([(QX-19,QY+31.5),(QX-1,QY+31.5)],d=1.6)
# delta
DX=QX+QW+28; H.ten([(QX+QW,QY+67),(DX-3,QY+67)])
for i in range(5):
    for j,c in enumerate(BON): H.tok(DX+i*14,QY+40+j*14,c,11.5,mo=.22)
H.chu(DX+34,QY+26,"residual [[Δ]]~θ~",14.2)
PX=DX+100; H.ten([(DX+70,QY+67),(PX-11,QY+67)]); H.cong(PX,QY+67,mau=CAM,nen="#FFE3CC",r=12)
# duong mau noi tat
H.ten([(SX+140,CY+94),(SX+158,CY+94),(SX+158,CY+110),(PX,CY+110),(PX,QY+54)],CAM,2.4)
H.chu(PX-62,CY+98,"add prototype {{s}}",13.5,CAM,dam=True)
# x mu
EX=PX+32; H.ten([(PX+12,QY+67),(EX-3,QY+67)]); H.luoi(EX,QY+38,4,12.5,2.2); H.mu(EX+28,QY+22,"x",19)
VX=EX+82; H.ten([(EX+58,QY+67),(VX-2,QY+67)])
H.thang(VX,QY+22,50,90,.62,1,chu="𝒟",cs=25); H.bang(VX+50,QY+22,20)
# nguoi ra
H.ten([(VX+25,QY+16),(VX+25,CY+122)])
for k,i in enumerate((2,3,5)): H.anh(f"b6_{i}",X0+632+k*47,CY+32,96,cat=CAT)
H.chu(X0+727,CY+22,"generated motion",14)
# phan hoi
FY=CY+293; H.khoi(DX-14,FY-15,150,36,"3D Pose Feedback","#fff",LAM,14); H.lua(DX+136,FY-14,18)
H.ten([(VX+25,QY+115),(VX+25,FY+3),(DX+139,FY+3)],LAM,2)
H.ten([(DX-14,FY+3),(QX+QW/2,FY+3),(QX+QW/2,QY+QH+2)],LAM,2); H.chu(QX+QW/2+37,FY-8,"{{r}} · 124",13.5,LAM)
H.ten([(EX+28,QY+96),(EX+28,FY+38),(SX+69,FY+38),(SX+69,CY+290)],LAM,2); H.chu(DX-20,FY+28,"update {{y}}~t~",13.5,LAM); H.chu(X0+757,FY+36,"× 6 steps",15,LAM,dam=True)
# ---------------- chu giai
H.o(4,592,1032,36,"#F3F4F6","none",10,0)
x=22
H.lua(x,610,20); H.chu(x+15,610,"trainable",14,neo="start"); x+=112
H.bang(x,610,19); H.chu(x+15,610,"frozen",14,neo="start"); x+=108
H.ten([(x-6,610),(x+24,610)],"#C99A1B",2,"4 3.5",dau=False); H.chu(x+32,610,"shared weights",14,neo="start"); x+=152
H.tok(x,603,"#C9CDD3",14,vien="#6B7280"); H.chu(x+20,610,"text token",14,neo="start"); x+=108
for i in(1,2,3): H.tok(x+(i-1)*9,603,KH[i],14,vien="#4B5563",mo=1)
H.chu(x+38,610,"colored by sign",14,neo="start"); x+=158
H.tok(x,603,THAN,14,net=True,mo=.35); H.chu(x+20,610,"prototype",14,neo="start"); x+=108
H.nhieu(x,603,1,14) if False else H.raw("")
H.tok(x,603,THAN,14); H.chu(x+20,610,"motion token",14,neo="start"); x+=138
H.cong(x+6,610,r=8); H.chu(x+20,610,"add",14,neo="start")
H.luu("h1")
