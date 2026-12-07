"""Rebuild the website's editable architecture scenes from the four paper plates.

Build-time dependencies: mutool, PyMuPDF, Pillow, numpy. The website itself needs
only its native SVG renderer. Coordinates are in PDF points, not screenshot pixels.
"""
import io
import json
import math
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path
from collections import defaultdict

import fitz
import numpy as np
from PIL import Image

DOCS = Path(__file__).resolve().parents[1] / "docs"
ART = DOCS / "static/images/paper-artwork"
STAGES = {
    "overview": ["Shared start and goal", "Decision neighborhood", "Geometry write-back", "Physical tasks"],
    "alignment": ["Candidate set", "Predictive plasticity", "Relational alignment", "Self-attention", "Correction head"],
    "composition": ["Ordinal evidence", "Set interaction", "Candidate descriptor", "Aligned ordering", "Calibrated composition"],
    "representation": ["Transport coefficient", "Matched-step update", "Rank to radius", "Terminal direction", "Native future"],
}


def part(name, x, y):
    if name == "overview":
        return 3 if y>.46 else 0 if x<.29 else 1 if x<.765 else 2
    if name == "alignment":
        return (0 if y < .24 else 1 if x < .30 else 2) if x < .678 else (3 if y < .419 or x < .875 else 4)
    if name == "composition":
        return 4 if y > .79 else (0 if y < .51 else 3) if x < .49 else (1 if y < .57 else 2)
    return (0 if x < .25 else 1) if x < .519 else (4 if y > .70 else 2 if x < .68 else 3)


def n(x):
    return round(float(x), 3) or 0


def xy(m, x, y):
    a,b,c,d,e,f = m
    return [n(a*x+c*y+e), n(b*x+d*y+f)]


def geometry(el):
    m = list(map(float, el.attrib["transform"].split()))
    seg, pts = [], []
    for k in el:
        keys = {"moveto": ("M", [""]), "lineto": ("L", [""]), "curveto": ("C", ["1","2","3"])}
        if k.tag == "closepath":
            seg.append("Z")
        elif k.tag in keys:
            op, fields = keys[k.tag]
            coords = [xy(m,float(k.get("x"+v)),float(k.get("y"+v))) for v in fields]
            pts.extend(coords)
            seg.append(op+" ".join(" ".join(str(z) for z in pt) for pt in coords))
    bounds = [min(p[0] for p in pts),min(p[1] for p in pts),max(p[0] for p in pts),max(p[1] for p in pts)] if pts else [0]*4
    return "".join(seg),bounds


def rgb(v):
    return "#%02x%02x%02x" % tuple(int(round(x)) for x in v[:3])


def push_scene(im):
    """Visible silhouettes from the original simulator frame, including occlusion."""
    colors=np.array([[255,255,255],[149,238,149],[146,164,183],[74,117,232]],dtype=float)
    rgba=np.asarray(im.convert("RGBA"))
    distance=np.stack([np.square(rgba[:,:,:3]-color).sum(axis=2) for color in colors])
    labels=distance.argmin(axis=0)
    labels[rgba[:,:,3]<128]=0
    def simplify(points,tol):
        if len(points)<3:return points
        v=points[-1]-points[0];delta=points-points[0]
        u=np.clip((delta@v)/max(1.,v@v),0,1)
        errors=np.square(delta-u[:,None]*v).sum(axis=1)
        k=int(np.argmax(errors))
        if errors[k]<=tol*tol:return points[[0,-1]]
        return np.vstack((simplify(points[:k+1],tol)[:-1],simplify(points[k:],tol)))
    layers=[]
    for role in range(1,4):
        m=np.pad(labels==role,1)
        edges=defaultdict(list)
        for dy,dx,(ax,ay),(bx,by) in [(-1,0,(0,0),(1,0)),(0,1,(1,0),(1,1)),(1,0,(1,1),(0,1)),(0,-1,(0,1),(0,0))]:
            yy,xx=np.nonzero(m & ~np.roll(m,(-dy,-dx),(0,1)))
            for x,y in zip(xx-1,yy-1):edges[(x+ax,y+ay)].append((x+bx,y+by))
        rings=[]
        while edges:
            start=cur=next(iter(edges));loop=[start]
            while True:
                nxt=edges[cur].pop()
                if not edges[cur]:del edges[cur]
                loop.append(nxt);cur=nxt
                if cur==start:break
            q=np.asarray(loop,dtype=float)
            area=abs(np.sum(q[:-1,0]*q[1:,1]-q[1:,0]*q[:-1,1]))/2
            if area<max(3,im.width**2*.00003):continue
            q=simplify(q,max(.72,im.width/700))
            rings.append("M"+"L".join(f"{n(x)} {n(y)}" for x,y in q[:-1])+"Z")
        layers.append("".join(rings))
    return [im.width,im.height,layers]


def vector_icon(im):
    # Trace only a single illustration primitive (lock, token, taper, etc.).
    im = im.convert("RGBA")
    im.thumbnail((56,56))
    arr = np.array(im)
    q = np.asarray(im.convert("RGB").quantize(8).convert("RGB"))
    h,w = q.shape[:2]
    # Merge identical horizontal runs vertically to keep flat edges precise.
    paths = defaultdict(list)
    open_runs = {}
    for y in range(h+1):
        runs = {}
        if y<h:
            x=0
            while x<w:
                color=(*map(int,q[y,x]),int(arr[y,x,3])//32)
                j=x+1
                while j<w and (*map(int,q[y,j]),int(arr[y,j,3])//32)==color:
                    j+=1
                if color[3]:
                    key=(x,j,color)
                    runs[key]=open_runs.get(key,y)
                x=j
        for (x,j,c),start in open_runs.items():
            if (x,j,c) not in runs:
                paths[c].append(f"M{x} {start}h{j-x}v{y-start}H{x}Z")
        open_runs=runs
    return [w,h,[[rgb(col),round((col[3]+1)/8,2),"".join(paths[col])] for col in paths]]


def build(name):
    file = ART/(name+".pdf")
    doc=fitz.open(file); p=doc[0]; W,H=p.rect.width,p.rect.height
    trace=ET.fromstring(subprocess.check_output(["mutool","draw","-F","trace","-o","-",str(file)],stderr=subprocess.DEVNULL))
    blocks=iter(b for b in p.get_text("dict",flags=fitz.TEXT_PRESERVE_IMAGES,clip=fitz.INFINITE_RECT())["blocks"] if b["type"]==1)
    texts=iter(p.get_texttrace()); clips=[]; ops=[]; icons=[]; icon_cache={}
    def emit(kind,bounds,*args):
        x0,y0,x1,y1=bounds
        if x1<0 or y1<0 or x0>W or y0>H:return
        stage=part(name,(x0+x1)/(2*W),(y0+y1)/(2*H))
        if x1-x0>.75*W and y1-y0>.5*H:stage=-1
        ops.append([kind,stage,*args])

    def walk(el,tiled=False):
        k=el.tag
        if k in ("document","page","group","tile"):
            for child in el:walk(child,tiled or k=="tile")
        elif k=="clip_path":clips.append(geometry(el))
        elif k=="clip_image_mask":clips.append(None)
        elif k=="pop_clip":clips.pop()
        elif k in ("fill_path","stroke_path"):
            path,b=geometry(el)
            color=rgb([float(v)*255 for v in el.get("color").split()])
            if b[0]<0 and b[1]<0 and b[2]>W and b[3]>H:return
            if k=="fill_path":emit("fill",b,path,color,el.get("winding")=="eofill",n(el.get("alpha",1)))
            else:
                a,c,*_=map(float,el.get("transform").split());scale=math.hypot(a,c)
                dash=[n(float(d)*scale) for d in el.get("dash","").split()]
                emit("stroke",b,path,color,n(float(el.get("linewidth"))*scale),dash,el.get("linejoin"),el.get("linecap","0")[0])
        elif k=="fill_text":
            sp=next(texts); chars=sp["chars"]; direction=sp["dir"]
            angle=round(math.degrees(math.atan2(direction[1],direction[0])))
            ax,ay=chars[0][2]; offsets=[n((x-ax)*direction[0]+(y-ay)*direction[1]) for _,_,(x,y),_ in chars]
            label="".join(chr(c[0]) for c in chars)
            # These Times subsets encode different visible letters as punctuation.
            if name=="alignment" and sp["font"].startswith("Times") and label in ("!",'"'):
                label=("h" if ay<150 else "x" if label=='"' or (ax<760 and "Italic" in sp["font"]) else "d" if ax>750 else "2" if ax>700 else "1")
            emit("text",sp["bbox"],n(ax),n(ay),angle,n(sp["size"]),sp["font"],rgb([x*255 for x in sp["color"]]),offsets,label)
        elif k in ("fill_image","fill_shade"):
            bl=next(blocks)
            if not bl["width"] or not bl["height"]:return
            im=Image.open(io.BytesIO(bl["image"])).convert("RGBA")
            if bl.get("mask"):
                im.putalpha(Image.open(io.BytesIO(bl["mask"])).convert("L").resize(im.size))
            if k=="fill_shade" or tiled:
                choices=[v for v in clips if v]
                # The outline precedes the tile cell's rectangular safety clips.
                path,b=min(choices,key=lambda v:round(max(0,v[1][2]-v[1][0])*max(0,v[1][3]-v[1][1]),1))
                ar=np.array(im)
                if tiled:
                    key=(im.size,im.tobytes())
                    if key not in icon_cache:icon_cache[key]=len(icons);icons.append(vector_icon(im))
                    emit("pattern",b,path,icon_cache[key],n(bl["bbox"][2]-bl["bbox"][0]))
                else:
                    if ar[:,:,3].max()<32:return
                    dx,dy=map(float,el.get("start","0 0").split());ex,ey=map(float,el.get("end","1 0").split());vertical=abs(ey-dy)>abs(ex-dx)
                    samples=[]
                    for frac in [.08,.5,.92]:
                        pa=ar[min(ar.shape[0]-1,int(ar.shape[0]*frac)),:,:] if vertical else ar[:,min(ar.shape[1]-1,int(ar.shape[1]*frac)),:]
                        px=pa[pa[:,3]>48]
                        if not len(px):px=ar[ar[:,:,3]>31]
                        samples.append(rgb(np.median(px[:,:3],axis=0)))
                    emit("gradient",b,path,vertical,samples)
            else:
                x,y,X,Y=bl["bbox"]
                if name=="overview" and im.size in ((176,176),(320,320),(469,470)):
                    samples=[im.getpixel((min(im.width-1,round((im.width-1)*(.5+i/40))),im.height//2)) for i in range(21)]
                    emit("ring",bl["bbox"],n((X+x)/2),n((Y+y)/2),n((X-x)/2),n((Y-y)/2),[[rgb(v),n(v[3]/255)] for v in samples])
                    return
                if name=="overview" and (im.size==(537,83) or im.size==(790,205)):
                    emit("mini",bl["bbox"],n(x),n(y),n(X-x),n(Y-y),"relations" if im.width==790 else "writeback")
                    return
                if name=="overview" and y<300 and x<300 and im.width==im.height and im.width>100:
                    cut=[v for v in clips if v and v[1][0]>=0 and v[1][2]<=W and v[1][3]-v[1][1]<H*.4]
                    emit("pusht",bl["bbox"],n(x),n(y),n(X-x),n(Y-y),push_scene(im),cut[-1][0] if cut else "")
                    return
                observation = name=="overview" and y>390 and im.height>100 and im.width>100
                if (name=="alignment" and im.width in (247,249) and im.height==212) or observation:
                    dest=("overview-frame-"+str(bl["number"]) if observation else "architecture-"+("context" if x<100 else "goal"))+".webp"
                    im.thumbnail((320,320))
                    im.save(DOCS/"static/images/recorded-insets"/dest,quality=94)
                    cut=[v for v in clips if v and v[1][0]>=0 and v[1][2]<=W and v[1][3]-v[1][1]<H*.4]
                    emit("photo",bl["bbox"],n(x),n(y),n(X-x),n(Y-y),dest,cut[-1][0] if cut else "")
                else:
                    key=(im.size,im.tobytes())
                    if key not in icon_cache:icon_cache[key]=len(icons);icons.append(vector_icon(im))
                    emit("icon",bl["bbox"],n(x),n(y),n(X-x),n(Y-y),icon_cache[key])
    walk(trace)
    assert not clips and next(blocks,None) is None and next(texts,None) is None
    return {"size":[n(W),n(H)],"stages":STAGES[name],"ops":ops,"icons":icons}


if __name__=="__main__":
    scenes={name:build(name) for name in STAGES}
    (DOCS/"static/js/architecture-layout.js").write_text("// Measured paper coordinates; generated by scripts/build_site_architecture.py.\nwindow.DJArchitecture="+json.dumps(scenes,ensure_ascii=False,separators=(",",":"))+";\n")
