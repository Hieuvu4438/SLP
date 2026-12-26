import os
from PIL import Image, ImageDraw, ImageFont
D=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+"/"
F=ImageFont.truetype("/home/haipd/SLP/outputs/slp_redesign/fonts/NotoSansSC-Bold.otf",21)
R=["Ground truth","Base","Base + Anchor","Ours"]
C={527:["他","坐","飞机","事故","差点","死","差点"],124:["工作","累","喝","咖啡"]}
for n,signs in C.items():
    im=Image.open(f"/home/haipd/SLP/outputs/caf_improve/look/residual/csl_val_{n}.jpg").convert("RGB"); d=ImageDraw.Draw(im)
    for r,name in enumerate(R):
        for c,g in enumerate(signs):
            x,y=300*c,375*r
            bg=im.getpixel((x+262,y+4))
            d.rectangle((x,y,x+264,y+27),fill=bg)
            d.text((x+7,y-3),f"{name}: {g}",font=F,fill="white")
    im.save(D+f"vi_du_{n}.jpg",quality=90)
