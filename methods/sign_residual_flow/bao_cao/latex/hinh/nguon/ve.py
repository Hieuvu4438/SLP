"""Thu vien ve hinh vector (SVG -> PDF qua Chromium)."""
import base64, re, subprocess, glob, os
from pathlib import Path
P=Path(__file__).parent; IMG=P/"img"
CJK=str(next(iter([p for p in ["/home/haipd/SLP/outputs/slp_redesign/fonts/NotoSansSC-Bold.otf"] if os.path.exists(p)])))
os.environ.setdefault("TMPDIR","/tmp"); CHROME=(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium_headless_shell-*/*/*headless*shell*"))+glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/*/chrome")))[0]
THAN,TAY,TRAI,PHAI="#8C98DC","#5DB8AC","#F2B45E","#E8827C"; BON=[THAN,TAY,TRAI,PHAI]
DAM={THAN:"#4C59A8",TAY:"#2A7F74",TRAI:"#B87412",PHAI:"#B0443D"}
KH=["#C9CDD3","#7FB2E5","#F3A56B","#8CC98A","#C79BDB","#EFC94C","#C9CDD3"]  # dau, 5 ky hieu, cuoi
MUC="#2B2F36"; XAM="#6B7280"; CAM="#C2510C"; LAM="#1F5682"; LUC="#26734D"; TIM="#6D3F8F"
class Hinh:
    def __init__(s,w,h): s.w,s.h,s.o,s.d=w,h,[],set()
    def raw(s,t): s.o.append(t)
    def chu(s,x,y,t,cs=16,mau=MUC,neo="middle",dam=False,ng=False,xoay=0,serif=False,them=""):
        # cu phap: *dam*  _nghieng_  {{ky hieu toan dam}}  ~chi so duoi~  ^mu^
        t=t.replace("&","&amp;").replace("<","&lt;")
        t=re.sub(r"\{\{(.+?)\}\}",r'<tspan class="tb">\1</tspan>',t)
        t=re.sub(r"\[\[(.+?)\]\]",r'<tspan class="ti">\1</tspan>',t)
        t=re.sub(r"~(.+?)~",lambda m:f'<tspan class="ti" dy="{cs*.24:.1f}" font-size="{cs*.70:.1f}">{m[1]}</tspan><tspan dy="{-cs*.24:.1f}" font-size="{cs}">&#8203;</tspan>',t)
        t=re.sub(r"\^\((.+?)\)",lambda m:f'<tspan class="ti" dy="{-cs*.36:.1f}" font-size="{cs*.70:.1f}">{m[1]}</tspan><tspan dy="{cs*.36:.1f}" font-size="{cs}">&#8203;</tspan>',t)
        r=f' transform="rotate({xoay} {x} {y})"' if xoay else ""
        s.raw(f'<text x="{x}" y="{y}" font-size="{cs}" fill="{mau}" text-anchor="{neo}" dominant-baseline="central"{" font-weight=\"700\"" if dam else ""}{" font-style=\"italic\"" if ng else ""}{" class=\"se\"" if serif else ""}{r} {them}>{t}</text>')
    def dong(s,x,y,ls,cs=16,cach=1.22,**k):
        for i,l in enumerate(ls): s.chu(x,y+(i-(len(ls)-1)/2)*cs*cach,l,cs,**k)
    def mu(s,x,y,c="x",cs=20,mau=MUC,sub=""):
        """chu dam co dau mu"""
        s.raw(f'<text x="{x}" y="{y}" font-size="{cs}" fill="{mau}" text-anchor="middle" dominant-baseline="central" class="se" font-weight="700">{c}</text>')
        w=cs*.19; u=y-cs*.36; s.raw(f'<path d="M{x-w} {u}L{x} {u-cs*.17}L{x+w} {u}" fill="none" stroke="{mau}" stroke-width="{cs*.075}"/>')
    def o(s,x,y,w,h,nen="#fff",vien=MUC,r=8,d=1.4,net="",bong=False,mo=1):
        if bong: s.raw(f'<rect x="{x+2.5}" y="{y+3}" width="{w}" height="{h}" rx="{r}" fill="#000" fill-opacity=".10"/>')
        s.raw(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" fill="{nen}" fill-opacity="{mo}" stroke="{vien}" stroke-width="{d}"{f" stroke-dasharray=\"{net}\"" if net else ""}/>')
    def khoi(s,x,y,w,h,ls,nen,vien,cs=16,bong=True,r=8,dam=True,mau=MUC,**k):
        s.o(x,y,w,h,nen,vien,r,1.6,bong=bong); s.dong(x+w/2,y+h/2,ls if isinstance(ls,list) else [ls],cs,dam=dam,mau=mau,**k)
    def khung(s,x,y,w,h,nen,tua="",mau=MUC,cs=17.5,vien="none"):
        s.o(x,y,w,h,nen,vien,12,1)
        if tua: s.chu(x+14,y+19,tua,cs,mau,"start",dam=True)
    def thang(s,x,y,w,h,vao,ra,mau=BON,vien=MUC,huong="ngang",chu="",cs=24):
        """hinh thang encoder/decoder, chia dai theo bo phan; vao, ra = ti le chieu cao hai canh"""
        n=len(mau); g=[]
        for i,c in enumerate(mau):
            a,b=i/n-.5,(i+1)/n-.5
            if huong=="ngang": p=[(x,y+h/2+h*vao*a),(x+w,y+h/2+h*ra*a),(x+w,y+h/2+h*ra*b),(x,y+h/2+h*vao*b)]
            else: p=[(x+w/2+w*vao*a,y),(x+w/2+w*vao*b,y),(x+w/2+w*ra*b,y+h),(x+w/2+w*ra*a,y+h)]
            s.raw(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u,v in p)}" fill="{c}" fill-opacity=".50"/>')
        if huong=="ngang": p=[(x,y+h/2-h*vao/2),(x+w,y+h/2-h*ra/2),(x+w,y+h/2+h*ra/2),(x,y+h/2+h*vao/2)]
        else: p=[(x+w/2-w*vao/2,y),(x+w/2+w*vao/2,y),(x+w/2+w*ra/2,y+h),(x+w/2-w*ra/2,y+h)]
        s.raw(f'<polygon points="{" ".join(f"{u:.1f},{v:.1f}" for u,v in p)}" fill="none" stroke="{vien}" stroke-width="1.7" stroke-linejoin="round"/>')
        if chu: s.raw(f'<text x="{x+w/2}" y="{y+h/2}" font-size="{cs}" text-anchor="middle" dominant-baseline="central" class="toan" fill="{MUC}">{chu}</text>')
    def tok(s,x,y,c,a=13,net=False,r=2.6,mo=.85,vien=None):
        s.raw(f'<rect x="{x}" y="{y}" width="{a}" height="{a}" rx="{r}" fill="{c}" fill-opacity="{mo}" stroke="{vien or DAM.get(c,"#555")}" stroke-width=".9"{" stroke-dasharray=\"2.4 1.8\"" if net else ""}/>')
    def luoi(s,x,y,m,a=13,cach=2.5,mau=BON,**k):
        """token bon luong: 4 hang x m cot"""
        for i in range(m):
            for j,c in enumerate(mau): s.tok(x+i*(a+cach),y+j*(a+cach),c,a,**k)
        return m*(a+cach)-cach, len(mau)*(a+cach)-cach
    def nhieu(s,x,y,m,a=13,cach=2.5,hat=3):
        import random; g=random.Random(hat)
        for i in range(m):
            for j in range(4):
                X,Y=x+i*(a+cach),y+j*(a+cach); s.raw(f'<rect x="{X}" y="{Y}" width="{a}" height="{a}" rx="2.6" fill="#E5E7EB" stroke="#6B7280" stroke-width=".9"/>')
                for u in range(4):
                    for v in range(4):
                        t=g.random()
                        if t<.55: s.raw(f'<rect x="{X+1+u*(a-2)/4:.2f}" y="{Y+1+v*(a-2)/4:.2f}" width="{(a-2)/4:.2f}" height="{(a-2)/4:.2f}" fill="#374151" fill-opacity="{.25+.6*t:.2f}"/>')
    def ten(s,ps,mau=MUC,d=1.8,net="",r=7,dau=True,hai=False):
        """mui ten gap khuc bo goc"""
        q=f"M{ps[0][0]} {ps[0][1]}"
        for i in range(1,len(ps)-1):
            (a,b),(c,e),(f,g)=ps[i-1],ps[i],ps[i+1]
            l1=max(1e-6,((c-a)**2+(e-b)**2)**.5); l2=max(1e-6,((f-c)**2+(g-e)**2)**.5); k=min(r,l1/2,l2/2)
            q+=f"L{c-(c-a)/l1*k:.1f} {e-(e-b)/l1*k:.1f}Q{c} {e} {c+(f-c)/l2*k:.1f} {e+(g-e)/l2*k:.1f}"
        (a,b),(c,e)=ps[-2],ps[-1]; l=max(1e-6,((c-a)**2+(e-b)**2)**.5); ux,uy=(c-a)/l,(e-b)/l; k=4.4*d**.6
        if dau: q+=f"L{c-ux*k*1.5:.2f} {e-uy*k*1.5:.2f}"
        else: q+=f"L{c} {e}"
        s.raw(f'<path d="{q}" fill="none" stroke="{mau}" stroke-width="{d}"{f" stroke-dasharray=\"{net}\"" if net else ""}/>')
        def dm(c,e,ux,uy): s.raw(f'<polygon points="{c:.1f},{e:.1f} {c-ux*k*2-uy*k*.8:.1f},{e-uy*k*2+ux*k*.8:.1f} {c-ux*k*1.45:.1f},{e-uy*k*1.45:.1f} {c-ux*k*2+uy*k*.8:.1f},{e-uy*k*2-ux*k*.8:.1f}" fill="{mau}"/>')
        if dau: dm(c,e,ux,uy)
        if hai:
            (a,b),(c,e)=ps[1],ps[0]; l=((c-a)**2+(e-b)**2)**.5; dm(c,e,(c-a)/l,(e-b)/l)
    def cong(s,x,y,t="+",r=10,mau=MUC,nen="#fff"):
        s.raw(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{nen}" stroke="{mau}" stroke-width="1.6"/>'); k=r*.55
        if t=="+": s.raw(f'<path d="M{x-k} {y}H{x+k}M{x} {y-k}V{y+k}" stroke="{mau}" stroke-width="1.7"/>')
        elif t=="x": s.raw(f'<path d="M{x-k*.75} {y-k*.75}L{x+k*.75} {y+k*.75}M{x+k*.75} {y-k*.75}L{x-k*.75} {y+k*.75}" stroke="{mau}" stroke-width="1.7"/>')
        else: s.chu(x,y+.5,t,r*1.25,mau)
    def anh(s,n,x,y,w,h=None,mo=1,cat=None):
        """cat=(trai,tren,rong,cao) theo ti le anh goc"""
        from PIL import Image; import io
        im=Image.open(IMG/f"{n}.png")
        if cat: W,H=im.size; im=im.crop((int(cat[0]*W),int(cat[1]*H),int((cat[0]+cat[2])*W),int((cat[1]+cat[3])*H)))
        h=h or w*im.height/im.width; b=io.BytesIO(); im.save(b,"PNG")
        s.raw(f'<image x="{x}" y="{y}" width="{w}" height="{h}" opacity="{mo}" preserveAspectRatio="xMidYMid meet" href="data:image/png;base64,{base64.b64encode(b.getvalue()).decode()}"/>')
    def bieu(s,n,x,y,a=20):
        t=(P/f"icon/{n}.svg").read_text(); vb=re.search(r'viewBox="([^"]+)"',t)[1]; b=re.search(r"<svg[^>]*>(.*)</svg>",t,re.S)[1]
        s.raw(f'<svg x="{x-a/2}" y="{y-a/2}" width="{a}" height="{a}" viewBox="{vb}">{b}</svg>')
    def lua(s,x,y,a=21): s.bieu("fire",x,y,a)
    def bang(s,x,y,a=21): s.bieu("snowflake",x,y,a)
    def ton_that(s,x,y,t,mau=TIM,w=52,h=28,cs=17):
        s.o(x-w/2,y-h/2,w,h,"#fff",mau,7,1.7); s.raw(f'<text x="{x}" y="{y}" font-size="{cs}" fill="{mau}" text-anchor="middle" dominant-baseline="central"><tspan class="toan">ℒ</tspan><tspan font-size="{cs*.66}" dy="{cs*.24}" font-weight="700">{t}</tspan></text>')
    def luu(s,ten):
        f=lambda n,p,w="normal",st="normal":f'@font-face{{font-family:"{n}";src:url("file://{p}");font-weight:{w};font-style:{st}}}'
        H=P/"font"; css="".join([f("He",H/"texgyreheros-regular.otf"),f("He",H/"texgyreheros-bold.otf","bold"),f("He",H/"texgyreheros-italic.otf",st="italic"),f("He",H/"texgyreheros-bolditalic.otf","bold","italic"),
          f("Te",H/"texgyretermes-regular.otf"),f("Te",H/"texgyretermes-bold.otf","bold"),f("Te",H/"texgyretermes-italic.otf",st="italic"),f("Te",H/"texgyretermes-bolditalic.otf","bold","italic"),f("Ma",H/"texgyretermes-math.otf"),f("CJ",CJK)])
        svg=f'<svg xmlns="http://www.w3.org/2000/svg" width="{s.w}" height="{s.h}" viewBox="0 0 {s.w} {s.h}">{"".join(s.o_())}</svg>'
        html=f'<!doctype html><meta charset="utf-8"><style>{css}@page{{size:{s.w}px {s.h}px;margin:0}}html,body{{margin:0;padding:0}}svg{{display:block}}text{{font-family:He,CJ}}.se{{font-family:Te,CJ}}.tb{{font-family:Te;font-weight:700;font-style:normal}}.ti{{font-family:Te;font-style:italic;font-weight:400}}.toan{{font-family:Ma}}</style>{svg}'
        (P/f"{ten}.html").write_text(html)
        subprocess.run([CHROME,"--headless","--no-sandbox","--disable-gpu","--allow-file-access-from-files","--no-pdf-header-footer","--virtual-time-budget=4000",f"--print-to-pdf={P/ten}.pdf",f"file://{P/ten}.html"],check=True,capture_output=True,timeout=90)
        import fitz; d=fitz.open(P/f"{ten}.pdf"); pg=d[0]; pg.get_pixmap(matrix=fitz.Matrix(2000/pg.rect.width,2000/pg.rect.width)).save(P/f"{ten}.png"); print(ten,len(d),"trang",pg.rect,os.path.getsize(P/f"{ten}.pdf")//1024,"KB")
    def o_(s): return s.o
Hinh.raw=lambda s,t:s._l.append(t)
_i=Hinh.__init__
def _init(s,w,h): s.w,s.h,s._l=w,h,[]
Hinh.__init__=_init; Hinh.o_=lambda s:s._l
