"""Fixed-camera change proposals, not object detection. All logic runs locally.
Masks and boxes are candidate changes only. No inferred component category or pin locations.
"""
from PIL import Image,ImageFilter
import numpy as np
def connected(mask):
    # Union connected horizontal runs; 8-connectivity. Output (bbox, area).
    runs=[];parent=[]
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    def union(a,b):
        a,b=root(a),root(b)
        if a!=b:parent[b]=a
    prev=[]
    for y,row in enumerate(mask):
        edges=np.flatnonzero(np.diff(np.pad(row.astype(np.int8),1)))
        curr=[];j=0
        for x1,x2 in zip(edges[::2],edges[1::2]):
            i=len(runs);runs.append((int(x1),y,int(x2),y+1));parent.append(i)
            while j<len(prev) and prev[j][1]<x1:j+=1
            k=j
            while k<len(prev) and prev[k][0]<=x2:
                union(i,prev[k][2]);k+=1
            curr.append((x1,x2,i))
        prev=curr
    groups={}
    for i,(x1,y1,x2,y2) in enumerate(runs):
        k=root(i);a=x2-x1
        if k in groups:
            x,y,r,b,n=groups[k];groups[k]=(min(x,x1),min(y,y1),max(r,x2),max(b,y2),n+a)
        else:groups[k]=(x1,y1,x2,y2,a)
    return list(groups.values())
def detect_changes(before,after,roi=None,threshold=26,max_width=1000,body_first=False):
    if before.size!=after.size:raise ValueError('Baseline and photo must have the same pixel dimensions')
    w,h=after.size
    x0,y0,x1,y1=roi or (0,0,w,h)
    if not (0<=x0<x1<=w and 0<=y0<y1<=h):raise ValueError('Invalid scan area')
    W,H=x1-x0,y1-y0
    if min(W,H)<48:raise ValueError('Scan area too small')
    scale=min(1,max_width/max(W,H));ww,hh=max(1,round(W*scale)),max(1,round(H*scale))
    a=np.asarray(before.crop((x0,y0,x1,y1)).resize((ww,hh),Image.Resampling.BILINEAR)).astype(np.int16)
    b=np.asarray(after.crop((x0,y0,x1,y1)).resize((ww,hh),Image.Resampling.BILINEAR)).astype(np.int16)
    # Search small shifts with a robust median error on subsampled pixels.
    # Baseline is shifted toward current frame without moving the latter.
    rad=4;pad=rad+2
    fixed=b[pad:hh-pad:3,pad:ww-pad:3]
    best=(float('inf'),0,0)
    for dy in range(-rad,rad+1):
        for dx in range(-rad,rad+1):
            d=fixed-a[pad-dy:hh-pad-dy:3,pad-dx:ww-pad-dx:3]
            d=d-np.median(d,axis=(0,1))
            score=float(np.mean(np.minimum(np.max(np.abs(d),axis=2),35)))+.02*(abs(dx)+abs(dy))
            if score<best[0]:best=(score,dx,dy)
    _,dx,dy=best
    a=np.roll(a,(dy,dx),axis=(0,1))
    cut=rad+1
    d=b-a
    d=d-np.median(d[cut:-cut,cut:-cut],axis=(0,1))
    dev=np.max(np.abs(d),axis=2)
    mid=float(np.median(dev));mad=float(np.median(np.abs(dev-mid)))
    cutval=max(threshold,mid+6*max(mad,1))
    mask=dev>=cutval
    mask[:cut]=False;mask[-cut:]=False;mask[:,:cut]=False;mask[:,-cut:]=False
    frac=float(mask.mean())
    if frac>.18 or mid>18 or abs(dx)==rad or abs(dy)==rad:
        return [],{'reason':'Large change / unstable camera or lighting. Retake or select body manually.','fraction':frac,'shift':[dx,dy]}
    # Remove isolated pixels and bridge small gaps. Use changed regions as proposals, not true labels.
    m=Image.fromarray(mask.astype(np.uint8)*255).filter(ImageFilter.MedianFilter(3))
    if body_first:
        # Morphological opening breaks thin conductive leads before grouping.
        # A small final expansion restores the outline without joining distant parts.
        m=m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
    else:m=m.filter(ImageFilter.MaxFilter(5))
    boxes=[]
    for l,t,r,b,n in connected(np.asarray(m)>0):
        if n<(24 if body_first else 35) or min(r-l,b-t)<4:continue
        if body_first and (max(r-l,b-t)/max(1,min(r-l,b-t))>13 or n/((r-l)*(b-t))<.20):continue
        pad2=2 if body_first else 3
        box=(max(x0,x0+round((l-pad2)*W/ww)),max(y0,y0+round((t-pad2)*H/hh)),
             min(x1,x0+round((r+pad2)*W/ww)),min(y1,y0+round((b+pad2)*H/hh)))
        boxes.append((box,n))
    boxes.sort(key=lambda x:-x[1])
    if body_first:
        # A disconnected highlight/colour patch inside a body is not another part.
        kept=[]
        for box,n in sorted(boxes,key=lambda z:-((z[0][2]-z[0][0])*(z[0][3]-z[0][1]))):
            l,t,r,b=box
            if any(max(0,min(r,q[2])-max(l,q[0]))*max(0,min(b,q[3])-max(t,q[1])) >= .85*(r-l)*(b-t) for q,_ in kept):
                continue
            kept.append((box,n))
        boxes=kept
    if len(boxes)>25:return [],{'reason':'Too many changes. Check lighting and board alignment, or add one part at a time.','fraction':frac,'shift':[dx,dy]}
    return [box for box,n in boxes],{'reason':'Compare proposals; shadows, leads and wires can be included.' if boxes else 'No significant change detected.','fraction':frac,'shift':[dx,dy],'threshold':cutval}
