from ve import *
# Motion autoencoder bon luong
H=Hinh(1040,404)
H.khung(4,4,560,352,"#EEF1FA","(a) Encoder",DAM[THAN]); H.khung(574,4,462,352,"#F4EFE6","(b) Decoder","#8A5A12")
H.anh("that4_4",0,112,118,cat=(0,0,1,.86)); H.chu(62,232,"{{X}}",17); H.chu(62,254,"4[[M]] × 133",14)
Y=[48,122,196,270]; ten=["phan_than","phan_tay","phan_trai","phan_phai"]; dim=["128","206","244","244"]; nhan=["body, face","arms","left hand","right hand"]
for i,c in enumerate(BON):
    y=Y[i]+29
    H.ten([(112,170),(124,170),(124,y),(135,y)],d=1.6)
    H.o(137,Y[i],60,58,"#fff",DAM[c],8,1.3); H.anh(ten[i],140,Y[i]+4,54,50,cat=[(0,0,1,1),(0,.2,1,.6),(0,0,1,1),(0,0,1,1)][i])
    H.ten([(197,y),(222,y)],DAM[c],1.8); H.chu(209,y-12,dim[i],12.5,DAM[c])
    H.thang(224,Y[i]-2,104,62,1,.74,mau=[c]); H.dong(275,y,["Conv1D ↓4","Temporal","Attention ×2"],11.6,cach=1.18,dam=True)
    H.ten([(328,y),(350,y)],DAM[c],1.8); H.ten([(395,y),(415,y)],DAM[c],1.8); H.ten([(460,y),(482,y)],DAM[c],1.8)
    for k in range(5): H.tok(485+k*14,y-6,c,12)
H.lua(328,54,19)
H.o(344,38,122,300,"none","#6B7280",10,1.3,"5 4"); H.chu(447,328,"×2",15,dam=True)
H.khoi(352,50,43,266,[],"#E3E0F4","#5B4FA3"); H.chu(373.5,183,"Spatial Attention",16,"#3F3679",dam=True,xoay=-90)
H.khoi(417,50,43,266,[],"#D9EDF4","#2F7C96"); H.chu(438.5,183,"Temporal Attention",16,"#1F5C70",dam=True,xoay=-90); H.lua(460,52,20)
H.chu(519,50,"{{x}}",18); H.chu(519,336,"[[M]] × 4 × 32",14)
# --- decoder: gop 4 luong -> mot chuoi token 512
cy=170
for i,c in enumerate(BON): H.ten([(555,Y[i]+29),(594,Y[i]+29),(594,cy),(594,cy)] if i in(0,3) else [(555,Y[i]+29),(594,Y[i]+29)],DAM[c],1.8,dau=False)
H.raw(f'<path d="M594 {Y[0]+36}V{Y[3]+22}" stroke="{MUC}" stroke-width="1.8"/>')
H.cong(594,cy+14,"C",11); H.ten([(605,cy+14),(623,cy+14)])
H.khoi(625,50,46,268,[],"#D9EDF4","#2F7C96"); H.chu(648,184,"Temporal Attention ×4",16,"#1F5C70",dam=True,xoay=-90); H.lua(671,52,20)
H.chu(648,336,"[[M]] × 512",14)
H.ten([(671,cy+14),(690,cy+14)],dau=False)
H.raw(f'<path d="M690 {Y[0]+29}V{Y[3]+29}" stroke="{MUC}" stroke-width="1.8" stroke-linecap="round"/>')
cap=[[THAN],[TAY,THAN],[TRAI,TAY],[PHAI,TAY]]
for i,c in enumerate(BON):
    y=Y[i]+29
    H.ten([(690,y),(710,y)]); H.cong(721,y,"C",10)
    n=len(cap[i])
    for k,q in enumerate(cap[i]): H.tok(721-(n*13-1)/2+k*13,y-37,q,12)
    H.ten([(721,y-24),(721,y-11)],d=1.5); H.ten([(731,y),(746,y)])
    H.thang(748,Y[i]+1,92,56,.72,1,mau=[c]); H.dong(795,y,["Upsample ×4","Conv1D"],12,cach=1.25,dam=True)
    H.ten([(840,y),(855,y)],DAM[c],1.8); H.o(857,y-15,56,30,"#fff",DAM[c],7,1.3); H.chu(885,y,"6D, face" if i==0 else "6D rot.",12.2)
    H.ten([(913,y),(923,y),(923,170),(932,170)],d=1.6,dau=i==3)
H.lua(840,46,20)
H.anh("that_4",926,114,110,cat=(0,0,1,.86)); H.mu(981,230,"X",18); H.chu(981,252,"4[[M]] × 133",14)
H.o(4,364,1032,36,"#F3F4F6","none",10,0); x=24
for c,t,w in zip(BON,nhan,(108,76,100,112)): H.tok(x,375,c,14); H.chu(x+20,382,t,14,neo="start"); x+=w
x+=6; H.cong(x+6,382,"C",9); H.chu(x+22,382,"concatenation",14,neo="start"); x+=136
H.tok(x,375,THAN,12); H.ten([(x+16,382),(x+36,382)],d=1.6); H.chu(x+42,382,"skip from {{x}}",14,neo="start"); x+=152
H.lua(x,382,20); H.chu(x+15,382,"trained in Stage 1, then frozen",14,neo="start"); H.bang(x+228,382,19)
H.luu("h2")
