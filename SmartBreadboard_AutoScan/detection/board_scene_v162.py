"""Shared registered-board analysis; body proposals from repeated substrate subtraction."""
from pathlib import Path
from dataclasses import dataclass
import cv2,numpy as np
from scipy import ndimage as ndi
from PIL import Image
from board_registration import project, match, suggest_profile
from board_map import build,BoardMap

P=24
PAD=7
def warp_board(im,reg):
    p=reg.profile
    T=np.array([[P,0,P*PAD],[0,P,P*PAD],[0,0,1.]])@np.linalg.inv(reg.H)
    w=round((p.columns-1+2*PAD)*P)+1;h=round((p.rows[-1]+2*PAD)*P)+1
    a=cv2.warpPerspective(np.asarray(im.convert('RGB')),T,(w,h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return a,T

def substrate(a,reg):
    # Learn the repeated board texture at the same lattice phase. Use long-axis
    # samples, so markings and the centre trench are not treated as darkness.
    s=P;p=reg.profile;h,w=a.shape[:2]
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY).astype(np.float32)
    # At each x position use independent locations from both directions.
    # Median per color rejects foreground and shadows on individual components.
    x=np.arange(w);lo=PAD*P;hi=(PAD+p.columns-1)*P
    imgs=[]
    for sh in (-14,-10,-7,-4,4,7,10,14):
        xx=x+sh*s
        # reflect out-of-bounds references using shift in integer pitches.
        xx=np.where(xx<lo,xx+min(2*abs(sh),p.columns-1)*P,xx)
        xx=np.where(xx>hi,xx-min(2*abs(sh),p.columns-1)*P,xx)
        xx=np.clip(xx,0,w-1)
        imgs.append(a[:,xx,:])
    base=np.median(np.array(imgs),axis=0).astype(np.float32)
    # Distance to typical local colour, including normalized chromaticity
    # (shadows largely multiply all channels).
    aa=a.astype(np.float32);gbase=cv2.cvtColor(base,cv2.COLOR_RGB2GRAY)
    # Smooth background light field and local brightness/reflectance.
    ratio=aa/(base+8)
    chroma=(aa/(aa.sum(2,keepdims=True)+1)-base/(base.sum(2,keepdims=True)+1))
    chrom=np.max(abs(chroma),axis=2)*255
    delta=gbase-g
    # Absolute dark residual and unusual hue, avoiding rail stripes and
    # board-hole edges via morphology below.
    chromatic=(chrom>14)&(np.max(abs(aa-base),axis=2)>25)
    dark=(delta>42)&(g<190);light=(delta<-46)&(g>100)
    # The printed patterns and aperture residuals are normally smaller than a
    # package body. At source ~12 px/pitch, preserve 0.6-pitch thin bodies.
    # Estimate material-like cores separately from cast shadows. Shadows on
    # the warm phone scene are red/brown with preserved hole texture; darker
    # neutral metal cans remain near-neutral and bright colourful parts have
    # texture/chroma unlike the substrate. Use loose photometric criteria,
    # not a hard-coded component colour classifier.
    R,G,B=aa.transpose(2,0,1);norm=aa/(aa.sum(2,keepdims=True)+1)
    rb,gb,bb=norm.transpose(2,0,1);base_norm=base/(base.sum(2,keepdims=True)+1)
    vivid=((G>R*1.08)&(G>B*1.15))|((B>R*1.12)&(B>G*1.05))|((R>G*1.55)&(R>90))|((B<G*.30)&(G>83)&(R>G*.85))
    neutral=(g<150)&(bb>.205)&(np.abs(rb-gb)<.084)&(delta>24)
    # For warm backgrounds use an explicit shadow veto; neutral-board
    # shadows are handled by hole-texture and learned rejection.
    warm_shadow=(bb<base_norm[:,:,2]*.91)&(rb>base_norm[:,:,0]+.022)&(delta>25)&~vivid
    material=(vivid & (chrom>12)) | neutral | (chromatic & ~warm_shadow & (delta>11))
    dark=dark & ~warm_shadow
    return base,delta,chrom,material,dark,light

@dataclass
class Candidate:
    box:tuple
    plane_box:tuple
    mask:np.ndarray
    crop:np.ndarray
    evidence:float
    signals:dict

def body_candidates(im,reg,debug=None):
    a,T=warp_board(im,reg)
    b,delta,chrom,col,dark,light=substrate(a,reg)
    g=cv2.cvtColor(a,cv2.COLOR_RGB2GRAY)
    p=reg.profile;h,w=g.shape
    # Exact board strip footprint including rails; leave a little overhang
    # (LED above a rail). Do not scan unrelated desk/shadow outside it.
    m=np.zeros(g.shape,bool);railpad=6.6 if p.columns>=30 else 2.3
    l=max(0,round((PAD-.75)*P));r=min(w,round((PAD+p.columns-1+.75)*P)+1)
    t=max(0,round((PAD-railpad)*P));z=min(h,round((PAD+p.rows[-1]+railpad)*P)+1)
    m[t:z,l:r]=1
    # A dark projected body can obscure predicted holes. Only subtract real
    # observed apertures; never paint away unobserved estimates. Expansion
    # suppresses connected shadow patches that preserve the hole texture.
    actual=np.zeros(g.shape,np.uint8);gridp=reg.profile.points
    ii,jj,_=match(reg.H,reg.profile,reg.candidates,.22)
    sitexy=(gridp[ii]+PAD)*P
    for u,v in sitexy:cv2.circle(actual,(round(u),round(v)),round(.36*P),1,-1)
    # Rail holes are independently fitted and not mistaken for bodies.
    rails=reg.export().get('rails',[])
    for rail in rails:
        for hole in rail['holes']:
            if hole['status']=='aperture_candidate':
                u,v=project(T,[hole['image_xy']])[0];cv2.circle(actual,(round(u),round(v)),round(.37*P),1,-1)
    actual=actual.astype(bool)
    raw=(col|dark|light)&m&~actual
    # Suppress easy pattern residuals in rail apertures & terminal apertures
    # by using structural pixels only if their color matches substrate.
    masks=[]
    for name,x in [('material',col),('dark',dark),('combined',raw)]:
        x=(x&m&~actual).astype(np.uint8)
        # Curved shadows can be wide but are photometrically achromatic.
        # Use separate colour proposals so they don't merge with shadows.
        for k in ((.34,.52) if name!='material' else (.24,.38)):
            sz=max(3,round(k*P)|1);kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(sz,sz))
            y=cv2.morphologyEx(x,cv2.MORPH_OPEN,kernel)
            y=cv2.morphologyEx(y,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(max(3,round(.20*P)|1),)*2))
            masks.append((name,y))
    # Dark or coloured substrates need a separate polarity-independent
    # material mask. Detect tan, white or otherwise chromatically different
    # bodies, then close narrow colour bands before splitting proposals.
    centre=a[PAD*P:round((PAD+p.rows[-1])*P),PAD*P:round((PAD+p.columns-1)*P)]
    if np.median(cv2.cvtColor(centre,cv2.COLOR_RGB2GRAY))<115:
        aa=a.astype(np.float32);R,G,B=aa.transpose(2,0,1)
        x=((chrom>16)&(delta<-15)&m).astype(np.uint8)
        # Ignore tiny pin reflections; restore continuous solid regions.
        x=cv2.morphologyEx(x,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(round(.38*P)|1,)*2))
        x=cv2.morphologyEx(x,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(round(.36*P)|1,)*2))
        masks.append(('light substrate contrast',x))
    cs=[]
    for name,mask in masks:
        n,lab,stats,cen=cv2.connectedComponentsWithStats(mask,8)
        for i,(x,y,bw,bh,area) in enumerate(stats[1:],1):
            if not (.34*P<=min(bw,bh) and .66*P<=max(bw,bh)<=15*P and area>=.21*P*P and area/(bw*bh)>=.25):continue
            if name=='material' and max(bw,bh)>7*P:continue
            if max(bw,bh)/max(1,min(bw,bh))>8:continue
            submask=(lab[y:y+bh,x:x+bw]==i)
            # At least one part-sized compact region. Rail bands and desk edge
            # shadows appear as long stripe fragments, not independent parts.
            q=(x,y,x+bw,y+bh)
            observed_fraction=float(actual[y:y+bh,x:x+bw].mean())
            # Remove fragments with many genuinely visible holes, unless
            # the foreground itself is strongly chromatic (e.g. LED).
            if observed_fraction>.22 and np.percentile(chrom[y:y+bh,x:x+bw][submask],65)<20:continue
            signals={'observed_fraction':observed_fraction,'name':name,'area_pitch2':float(area/P**2),'width_pitch':float(bw/P),'height_pitch':float(bh/P),'fill':float(area/(bw*bh)),'chroma':float(np.percentile(chrom[y:y+bh,x:x+bw][submask],65)),'dark_delta':float(np.percentile(delta[y:y+bh,x:x+bw][submask],65))}
            score=float(min(1,area/(1.5*P**2))+.012*min(45,signals['chroma'])+(.32 if name=='material' else .62 if name=='light substrate contrast' else 0))
            cs.append((score,q,submask,signals))
    # Select a tight body, not two nested full box and interior highlight.
    from scene import overlap,area
    cs.sort(key=lambda q:q[0],reverse=True)
    selected=[]
    for score,q,ma,sig in cs:
        if any(overlap(q,v[1])[0]>.40 or overlap(q,v[1])[1]>.80 for v in selected):continue
        selected.append((score,q,ma,sig))
    out=[]
    Tinv=np.linalg.inv(T)
    for score,q,mask,sig in selected:
        x,y,X,Y=q;pad=max(2,round(.10*P))
        x=max(0,x-pad);y=max(0,y-pad);X=min(w,X+pad);Y=min(h,Y+pad)
        pts=project(Tinv,[[x,y],[X,y],[X,Y],[x,Y]])
        bb=(max(0,int(np.floor(pts[:,0].min()))),max(0,int(np.floor(pts[:,1].min()))),min(im.width,int(np.ceil(pts[:,0].max()))),min(im.height,int(np.ceil(pts[:,1].max()))))
        if min(bb[2]-bb[0],bb[3]-bb[1])<4:continue
        cm=np.zeros((Y-y,X-x),np.uint8);xx,yy,XX,YY=q;cm[yy-y:YY-y,xx-x:XX-x]=mask
        out.append(Candidate(bb,(x,y,X,Y),cm,a[y:Y,x:X].copy(),score,sig))
    if debug:
        from PIL import ImageDraw
        d=Image.fromarray(a);dr=ImageDraw.Draw(d)
        for i,c in enumerate(out):dr.rectangle(c.plane_box,outline='lime',width=2);dr.text(c.plane_box[:2],str(i),fill='red')
        d.save(str(debug)+'_plane.jpg');Image.fromarray(raw.astype(np.uint8)*255).save(str(debug)+'_mask.png')
        Image.fromarray(b.astype('uint8')).save(str(debug)+'_bg.jpg')
    return out,a,T
