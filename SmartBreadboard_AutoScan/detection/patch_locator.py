"""V12 learned foreground/body locator, independent of the older YOLO proposals."""
import numpy as np
from neural import tensor, normalize
from scene import overlap

def centers(w,h):
    scale=204/max(w,h);rw,rh=max(1,round(w*scale)),max(1,round(h*scale))
    x,y=np.meshgrid(np.arange(16)*14+7,np.arange(16)*14+7)
    return np.column_stack(((x.ravel()-(224-rw)//2)/rw,(y.ravel()-(224-rh)//2)/rh))

def patch_features(tokens):
    if tokens.shape[1:] != (257,384):raise ValueError('Unexpected patch encoder dimensions')
    return normalize(tokens[:,1:]).astype(np.float32)

def candidates(enc,head,images,regions,limit=18):
    out=[]
    for s in range(0,len(images),8):
        z=patch_features(enc.run(tensor(images[s:s+8])))
        scores=1/(1+np.exp(-np.clip(z@head['weight']+head['bias'],-40,40)))
        geom=z@head['reg_weight'].T+head['reg_bias']
        for i,im in enumerate(images[s:s+8]):
            w,h=im.size;tile=regions[s+i];px=centers(w,h)
            picked=[]
            for j in np.argsort(scores[i].ravel())[::-1]:
                p=float(scores[i,j]);cx,cy=px[j]
                if p<.66:break
                if not(.01<cx<.99 and .01<cy<.99):continue
                dx,dy,lw,lh=geom[i,j];cx+=np.clip(dx,-.22,.22);cy+=np.clip(dy,-.22,.22)
                bw,bh=np.exp(np.clip([lw,lh],-4.8,-.25))
                box=(max(0,round((cx-bw/2)*w)),max(0,round((cy-bh/2)*h)),min(w,round((cx+bw/2)*w)),min(h,round((cy+bh/2)*h)))
                if min(box[2]-box[0],box[3]-box[1])<6:continue
                if any(overlap(box,b)[0]>.45 or overlap(box,b)[1]>.85 for b in picked):continue
                picked.append(box)
                out.append((1.0+.17*p,(box[0]+tile[0],box[1]+tile[1],box[2]+tile[0],box[3]+tile[1]),None))
                if len(picked)>=limit:break
    return out
