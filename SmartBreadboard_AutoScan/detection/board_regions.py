"""High-resolution body proposals for white solderless boards.
Morphological opening suppresses the repeated pin-hole grid and thin leads.
These proposals are not detections until classified by the trained head.
"""
from PIL import Image,ImageFilter
import numpy as np
from vision import connected

def grid_pitch(gray):
    # Detect periodic hole spacing along each axis, suppress broad gradients.
    h,w=gray.shape
    small=np.asarray(Image.fromarray(gray.astype(np.uint8)).filter(ImageFilter.GaussianBlur(3))).astype(np.float32)
    a=gray.astype(np.float32)-small
    scores={}
    for d in range(5,min(40,min(h,w)//5)):
        v=[]
        for axis in (0,1):
            x,y=(a[:-d,:],a[d:,:]) if axis==0 else (a[:,:-d],a[:,d:])
            v.append(float((x*y).mean()/max(1,np.sqrt((x*x).mean()*(y*y).mean()))))
        scores[d]=max(v)
    peaks=[(v,d) for d,v in scores.items() if v>.12 and v>scores.get(d-1,0) and v>scores.get(d+1,0)]
    if peaks:
        best=max(v for v,d in peaks);return min(d for v,d in peaks if v>best*.72)
    return max(8,min(20,round(max(w,h)/55)))

def proposals(im):
    a=np.asarray(im.convert('RGB')).astype(np.int16)
    gray=(a[:,:,0]*.299+a[:,:,1]*.587+a[:,:,2]*.114).astype(np.uint8)
    h,w=gray.shape
    pitch=grid_pitch(gray)
    # Light surface estimated locally, robust to vignetting.
    fine=np.asarray(Image.fromarray(gray).filter(ImageFilter.MaxFilter(max(7,2*(pitch//2)+1))).filter(ImageFilter.MinFilter(max(7,2*(pitch//2)+1)))).astype(np.int16)
    diff=fine-gray.astype(np.int16);sat=a.max(axis=2)-a.min(axis=2)
    # Suppress near-white hole edges; dark and chromatic passes recover different body types.
    masks=[(gray<np.maximum(65,fine-45))&(gray<145), (sat>43)&(gray<235), (diff>30)&(gray<190), (sat>35)&(diff>12)]
    out=[]
    for mask in masks:
        k=max(3,2*round(pitch*.19)+1)
        if mask is masks[0]:k=max(5,2*round(pitch*.27)+1)
        if mask is masks[1]:k=max(3,k-2)
        m=Image.fromarray(mask.astype(np.uint8)*255).filter(ImageFilter.MinFilter(k)).filter(ImageFilter.MaxFilter(k))
        if mask is masks[0] or mask is masks[1]:
            m=m.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
        for x,y,r,b,n in connected(np.asarray(m)>0):
            bw,bh=r-x,b-y
            if min(bw,bh)<max(4,.36*pitch) or max(bw,bh)<.85*pitch or max(bw,bh)>max(150,11*pitch):continue
            if n<.32*pitch*pitch or n/(bw*bh)<.28 or max(bw,bh)/min(bw,bh)>7:continue
            if x==0 or y==0 or r==w or b==h:continue
            # Color patches may represent a band's interior; use small context.
            pad=max(2,round(pitch*.15))
            bb=(max(0,x-pad),max(0,y-pad),min(w,r+pad),min(h,b+pad))
            out.append((n,bb))
    out.sort(reverse=True)
    return out,pitch
