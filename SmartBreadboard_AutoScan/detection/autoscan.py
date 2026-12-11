"""Single snapshot background calibration, exhaustive overlapping tiles, learned rejection."""
from dataclasses import replace
import numpy as np
from PIL import Image,ImageOps,ImageEnhance
from scipy import ndimage as ndi
from scene import FAMILY, area, overlap, translate
from detector import Detection,Prediction
from memory import IGNORE
from board_geometry import grid_support,supported
from refine import verify,strong_first_pass
from scipy.spatial import cKDTree

def tiles(roi,size,step=.63):
    x,y,r,b=roi
    def starts(n):
        if n<=size:return [0]
        return sorted(set([*range(0,n-size+1,max(1,int(size*step))),n-size]))
    return [(x+i,y+j,min(r,x+i+size),min(b,y+j+size)) for j in starts(b-y) for i in starts(r-x)]

def surface(im):
    """Estimate white board appearance on the same populated image, never subtract identical photos."""
    a=np.asarray(im.convert('RGB'),dtype=np.float32)
    gray=a@np.array([.299,.587,.114],np.float32)
    h,w=gray.shape
    # Estimate periodicity on representative central region, using autocorrelation projections.
    scale=min(1,800/max(h,w));tiny=np.asarray(im.convert('L').resize((max(1,round(w*scale)),max(1,round(h*scale)))))/255
    hp=tiny-ndi.gaussian_filter(tiny,2)
    vals=[]
    for d in range(3,min(62,min(tiny.shape)//4)):
        v=(.55*max(np.mean(hp[d:]*hp[:-d]),np.mean(hp[:,d:]*hp[:,:-d]))+.45*min(np.mean(hp[d:]*hp[:-d]),np.mean(hp[:,d:]*hp[:,:-d])))/(np.mean(hp**2)+1e-8)
        vals.append((d,v))
    peaks=[(d,v) for i,(d,v) in enumerate(vals) if 0<i<len(vals)-1 and v>.13 and v>=vals[i-1][1] and v>=vals[i+1][1]]
    pitch=max(5,min(65,round(min((d for d,v in peaks if v>=.75*max(z[1] for z in peaks)),default=max(5,round(max(h,w)*scale/65)))/scale)))
    # Maximum-filter/closing suppresses holes and dark bodies, smoothed illumination supports shadows.
    k=2*max(3,round(pitch*.72))+1
    bg=ndi.gaussian_filter(ndi.grey_closing(gray,size=(k,k)),max(1,pitch*.40))
    return a,gray,bg,pitch

def confirmed_holes(g,bg,sat,pitch):
    """Only suppress tiny, repeated neutral holes supported by neighboring grid sites."""
    h,w=g.shape;m=(bg-g>38)&(g<154)&(sat<48)&(bg>152)
    lab,_=ndi.label(m);counts=np.bincount(lab.ravel());ids=[];xy=[]
    for i,sl in enumerate(ndi.find_objects(lab),1):
        if sl is None:continue
        bh=sl[0].stop-sl[0].start;bw=sl[1].stop-sl[1].start
        if min(bh,bw)>=2 and max(bh,bw)<=max(3,pitch*.58) and max(bh,bw)<=1.65*min(bh,bw) and counts[i]>=.4*bh*bw:
            ids.append(i);xy.append(((sl[1].start+sl[1].stop)/2,(sl[0].start+sl[0].stop)/2))
    if len(ids)<35:return np.zeros_like(m)
    points=np.array(xy);dist,idx=cKDTree(points).query(points,k=min(7,len(ids)))
    vec=points[idx[:,1:]]-points[:,None];d=dist[:,1:]
    valid=(d>pitch*.70)&(d<pitch*1.35)
    match=[]
    for i,j in enumerate(ids):
        v=vec[i,valid[i]]
        if len(v)<2:continue
        v=v/np.maximum(1e-6,np.linalg.norm(v,axis=1,keepdims=True))
        if np.any(np.abs(v@v.T)<.24):match.append(j)
    if len(match)<20:return np.zeros_like(m)
    return np.isin(lab,match)

def proposals(im,board_mask=None):
    a,g,bg,pitch=surface(im);h,w=g.shape
    sat=a.max(axis=2)-a.min(axis=2);diff=bg-g
    masks=[((diff>34)&(g<175),.20),((sat>32)&(diff>8),.14),((diff>22)&(g<210),.25),((g<90)&(diff>25),.25)]
    # Dark hole rims are small and regular; saturated bodies and weak local contrast
    # can still be detected independently when a shadow joins several components.
    local=ndi.gaussian_filter(g,max(1,pitch*.75))-g
    masks.extend([((local>15)&(diff>17),.10),((sat>22)&(diff>6),.09)])
    for ch in range(3):
        other=[i for i in range(3) if i!=ch]
        masks.append(((a[:,:,ch]-np.maximum(a[:,:,other[0]],a[:,:,other[1]])>17)&(sat>25)&(diff>3),.10))
    # Light bodies (resistors or metal cans) on dark/coloured boards.
    # More selective than treating every saturated board hole as a component.
    if np.median(g)<115:
        bg_dark=ndi.gaussian_filter(g,max(2,pitch*1.3))
        masks.append(((g-bg_dark>20)&(g>110),.12))
        masks.append(((g>135)&(sat>15)&(a[:,:,0]>a[:,:,2]*1.12),.12))
    masks.extend([((diff>35)&(g<150),.48),((g<100)&(diff>22),.38)])
    found=[]
    holes=confirmed_holes(g,bg,sat,pitch)
    if board_mask is not None:holes=holes|board_mask
    for mask,frac in masks:
        # Only dark, neutral repeating holes are removed; colored parts survive.
        mask=mask & ~holes
        k=max(2,round(pitch*frac))
        m=ndi.binary_opening(mask,structure=np.ones((k,k),bool))
        m=ndi.binary_closing(m,structure=np.ones((max(2,k),max(2,k)),bool))
        lab,n=ndi.label(m);counts=np.bincount(lab.ravel())
        for i,sl in enumerate(ndi.find_objects(lab),1):
            if sl is None:continue
            y,r=sl[0].start,sl[0].stop;x,b=sl[1].start,sl[1].stop
            bw,bh=b-x,r-y;count=counts[i]
            if min(bw,bh)<max(4,pitch*.25) or max(bw,bh)<pitch*.60 or count<pitch*pitch*.19 or count/(bw*bh)<.25 or max(bw,bh)>max(130,pitch*13) or max(bw,bh)>7*min(bw,bh):continue
            if bw>.45*w or bh>.45*h:continue
            pad=max(2,round(.14*pitch))
            found.append((min(.95,.35+count/(8*pitch*pitch)),(max(0,x-pad),max(0,y-pad),min(w,b+pad),min(h,r+pad)),None))
    return found,pitch

def views(im,box):
    x,y,r,b=box;crop=im.crop(box);p=max(2,round(min(r-x,b-y)*.16))
    return [crop,im.crop((max(0,x-p),max(0,y-p),min(im.width,r+p),min(im.height,b+p))),crop.transpose(Image.Transpose.ROTATE_90)]

def scan(im,model,locator,roi=None,memory=None,detailed=True,progress=lambda *a:None,_rotation=True,confidence_floor=.55,board_map=None,geometry_enabled=True):
    full=roi or (0,0,*im.size);x,y,r,b=full;w,h=r-x,b-y
    if not (0<=x<r<=im.width and 0<=y<b<=im.height and min(w,h)>=40):raise ValueError('Scan area too small')
    # No automatic crop that could exclude a second board. Whole frame unless user chooses area.
    progress('Mapping observed breadboard holes and rails',.04)
    if geometry_enabled and board_map is None:
        from board_map import build
        board_map=build(im)
    mapped=board_map is not None and board_map.valid and geometry_enabled
    geom=board_map.summary() if board_map is not None and geometry_enabled else {'valid':False,'disabled':True}
    removed=0
    # Work at original size up to 3000 px (camera 2560px stays native).
    if max(w,h)>3000:
        k=3000/max(w,h);sub=im.crop(full).resize((round(w*k),round(h*k)),Image.Resampling.LANCZOS)
        det,info=scan(sub,model,locator,None,memory,detailed,progress,_rotation,confidence_floor,None,geometry_enabled)
        return [Detection(tuple(round(v/k)+(x if i%2==0 else y) for i,v in enumerate(d.box)),d.prediction) for d in det],info
    # The locator's board box is a second, independent board localization signal.
    # Include every supported board box; don't trust the first (may be partial).
    # Keep the full-frame detector hits, but exclude far-off textured backgrounds
    # when a substantial board is identified. Manual ROI always takes precedence.
    initial=locator.predict(im.crop(full),confidence=.19 if detailed else .25)
    board_boxes=[translate(d.box,x,y) for d in initial if d.raw_label=='Breadboard' and d.confidence>=.30 and area(d.box)>.035*w*h]
    if roi is None and board_boxes:
        lx=min(a[0] for a in board_boxes);ly=min(a[1] for a in board_boxes)
        rx=max(a[2] for a in board_boxes);by=max(a[3] for a in board_boxes)
        px=round((rx-lx)*.13);py=round((by-ly)*.13)
        auto=(max(x,lx-px),max(y,ly-py),min(r,rx+px),min(b,by+py))
        if area(auto)<.85*w*h and min(auto[2]-auto[0],auto[3]-auto[1])>=40:
            # Original-scale supplemental search, not a low-res enlargement.
            d,info=scan(im,model,locator,auto,memory,detailed,progress,False,confidence_floor,board_map,geometry_enabled)
            info['reason']='Board-localized snapshot | '+info['reason']
            return d,info
    support=grid_support(im.crop(full)) if roi is None else None
    if _rotation and detailed and support is not None and abs(support[2])>=7:
        angle=support[2];progress(f'Grid skew {angle:+.1f}° — scanning original and straightened views',.05)
        first,info=scan(im,model,locator,roi,memory,detailed,lambda msg,p:progress('Original | '+msg,.05+.45*p),False,confidence_floor,board_map,geometry_enabled)
        rotated=im.rotate(angle,Image.Resampling.BICUBIC,expand=True,fillcolor=(205,205,205))
        second,other=scan(rotated,model,locator,None,memory,detailed,lambda msg,p:progress('Straightened | '+msg,.50+.50*p),False,confidence_floor,None,geometry_enabled)
        c,s=np.cos(np.radians(angle)),np.sin(np.radians(angle))
        def back(box):
            a,b,rr,bb=box
            v=np.array([(xx-rotated.width/2,yy-rotated.height/2) for xx,yy in ((a,b),(a,bb),(rr,b),(rr,bb))])
            v=v@np.array([[c,s],[-s,c]])+[im.width/2,im.height/2]
            return (max(0,round(v[:,0].min())),max(0,round(v[:,1].min())),min(im.width,round(v[:,0].max())),min(im.height,round(v[:,1].max())))
        merged=[]
        # Prioritize confirmed predictions, then higher scores; straightened pass can recover tight body features.
        converted=[Detection(back(d.box),d.prediction) for d in second]
        for d in sorted(first+converted,key=lambda d:(d.prediction.label is not None,d.prediction.score or 0),reverse=True):
            if area(d.box)<=0:continue
            if any(overlap(d.box,q.box)[0]>.30 or overlap(d.box,q.box)[1]>.85 for q in merged):continue
            merged.append(d)
        return sorted(merged,key=lambda d:(d.box[1]//30,d.box[0])),{'reason':f'Auto baseline • {angle:+.1f}° skew corrected • original + straightened passes • {info["tiles"]+other["tiles"]} tiles','tiles':info['tiles']+other['tiles'],'proposals':info['proposals']+other['proposals'],'capped':info['capped'] or other['capped'],'pitch':info['pitch'],'board_map':geom,'structural_rejected':info.get('structural_rejected',0)+other.get('structural_rejected',0)}
    raw,pitch=proposals(im.crop(full),board_map.mask_for(full) if mapped else None) if mapped else proposals(im.crop(full))
    raw=[(q,translate(box,x,y),f) for q,box,f in raw]
    sizes=[max(320,min(720,round(max(w,h)*.48)))]
    if detailed:sizes.append(max(240,min(420,round(max(w,h)*.30))))
    regions=list(dict.fromkeys([full]+[t for s in sizes for t in tiles(full,s)]))
    for j,t in enumerate(regions):
        progress(f'Looking for components — tile {j+1}/{len(regions)}',.10+.48*j/len(regions))
        for d in (initial if j==0 else locator.predict(im.crop(t),confidence=.19 if detailed else .25)):
            family=FAMILY.get(d.raw_label)
            if not family:continue
            bb=translate(d.box,*t[:2])
            if min(bb[2]-bb[0],bb[3]-bb[1])<6 or area(bb)>.55*w*h:continue
            if j and ((bb[0]<=t[0]+2 and t[0]>x) or (bb[1]<=t[1]+2 and t[1]>y) or (bb[2]>=t[2]-2 and t[2]<r) or (bb[3]>=t[3]-2 and t[3]<b)):continue
            raw.append((1+d.confidence,bb,family))
    # Recovery pass: native-scale smaller tiles centred on independent unexplained
    # foreground proposals. No resizing a whole 5 MP image to 640 pixels for this pass.
    if detailed and max(w,h)>=600:
        neural_boxes=[bb for q,bb,f in raw if f]
        extra=[];size=max(180,min(300,round(pitch*14)))
        for q,bb,f in sorted(raw,key=lambda a:a[0],reverse=True):
            if f or any(overlap(bb,nb)[1]>.55 for nb in neural_boxes):continue
            if support is not None and not supported(translate(bb,-x,-y),support):continue
            cx=(bb[0]+bb[2])//2;cy=(bb[1]+bb[3])//2
            tx=max(x,min(r-size,cx-size//2));ty=max(y,min(b-size,cy-size//2))
            t=(tx,ty,min(r,tx+size),min(b,ty+size))
            if any(overlap(t,a)[0]>.38 for a in extra):continue
            extra.append(t)
            if len(extra)>=24:break
        for j,t in enumerate(extra):
            progress(f'Recovering overlooked small parts — {j+1}/{len(extra)}',.54+.05*j/max(1,len(extra)))
            for d in locator.predict(im.crop(t),confidence=.20):
                family=FAMILY.get(d.raw_label)
                if not family:continue
                bb=translate(d.box,*t[:2])
                if min(bb[2]-bb[0],bb[3]-bb[1])<5 or area(bb)>.55*w*h:continue
                if (bb[0]<=t[0]+2 and t[0]>x) or (bb[1]<=t[1]+2 and t[1]>y) or (bb[2]>=t[2]-2 and t[2]<r) or (bb[3]>=t[3]-2 and t[3]<b):continue
                raw.append((1+d.confidence,bb,family))
        regions+=extra
    # Independent learned foreground detector: native-size tiles, not a whole-frame resize.
    learned_count=0
    if detailed and getattr(model,'patch_head',None) is not None:
        from patch_locator import candidates as body_candidates
        size=max(220,min(430,round(pitch*19)))
        dense_tiles=tiles(full,size,.69)
        while len(dense_tiles)>96:
            size=round(size*1.15);dense_tiles=tiles(full,size,.69)
        progress(f'Learned component-body search • {len(dense_tiles)} overlapping tiles',.58)
        new=body_candidates(model.encoder,model.patch_head,[im.crop(t) for t in dense_tiles],dense_tiles,limit=14)
        raw.extend(new);learned_count=len(new)
    # Only use detected hole-grid support if substantial evidence exists; otherwise retain full frame.
    if support is not None:
        raw=[a if supported(translate(a[1],-x,-y),support) else (a[0]-.12,a[1],a[2])
             for a in raw if a[2] is not None or supported(translate(a[1],-x,-y),support)]
    # Filter only boxes overwhelmingly explained by actually observed structural
    # pixels. Strong neural family proposals are retained for verification.
    if mapped:
        prior=len(raw)
        raw=[a for a in raw if (a[2] is not None and a[0]>=1.65) or not board_map.board_only(a[1])]
        removed=prior-len(raw)
    # Reject near-identical proposals only, allowing real small parts inside an erroneous giant box.
    selected=[]
    for q,box,f in sorted(raw,key=lambda a:a[0],reverse=True):
        if any(overlap(box,a[1])[0]>.68 for a in selected):continue
        selected.append((q,box,f))
    # Spatially spread the morphology budget; retain all neural proposals up to the cap.
    neural=[a for a in selected if a[2]]
    learned=[a for a in selected if not a[2] and a[0]>=1.0]
    morph=[a for a in selected if not a[2] and a[0]<1.0]
    cells={}
    for a in morph:
        bx=a[1];cell=(int(8*((bx[0]+bx[2])/2-x)/w),int(6*((bx[1]+bx[3])/2-y)/h))
        cells.setdefault(cell,[]).append(a)
    spread=[]
    while any(cells.values()):
        for cell in cells.values():
            if cell:spread.append(cell.pop(0))
    # Keep spatially diverse learned regions rather than exhausting the cap on one cluster.
    picks=[]
    for a in learned:
        if any(overlap(a[1],q[1])[0]>.26 for q in picks):continue
        picks.append(a)
    selected=(neural[:155]+picks[:100]+spread[:max(65,320-min(155,len(neural))-min(100,len(picks)))])[:320] if detailed else (neural+spread)[:180]
    candidates=[];pending=[]
    # First pass: tight and context images. Only plausible/ambiguous regions
    # receive further expensive comparisons, keeping preview independent of inference.
    for i in range(0,len(selected),8):
        progress(f'Pass 1 — body screening {min(i+8,len(selected))}/{len(selected)}',.59+.20*i/max(1,len(selected)))
        chunk=selected[i:i+8]
        imgs=[v for _,bb,_ in chunk for v in views(im,bb)[:2]]
        probs,objs,z=model.camera_probabilities(imgs)
        for k,(q,bb,family) in enumerate(chunk):
            rows=probs[2*k:2*k+2];obj=float(objs[2*k:2*k+2].mean());vecs=z[2*k:2*k+2]
            memory_hit=memory.match(vecs) if memory else None
            if memory_hit:
                name,sim=memory_hit
                if name!=IGNORE:candidates.append((3+sim,Detection(bb,Prediction(name,name,'Remembered tag',None,0,0,sim))))
                continue
            p=rows.mean(0);top,second=np.argsort(p)[-2:][::-1]
            if family or (obj>=.39 and (model.classes[top]!='Other' or p[top]<.75)):
                pending.append((q,bb,family,rows,objs[2*k:2*k+2]))
    records=[];meta=[];saved_views=0
    for i in range(0,len(pending),6):
        progress(f'Pass 2 — independent crop comparisons {min(i+6,len(pending))}/{len(pending)}',.80+.07*i/max(1,len(pending)))
        chunk=pending[i:i+6]
        # Every candidate receives a rotated view. Easy candidates need not
        # pay for redundant contrast/180-degree transforms; disagreement
        # receives both extra views followed by bounded adaptive retries.
        crops=[im.crop(bb) for q,bb,family,rows,obj in chunk]
        pp,oo,_=model.camera_probabilities([c.transpose(Image.Transpose.ROTATE_90) for c in crops])
        base=[(np.concatenate((r,pp[k:k+1])),np.concatenate((o,oo[k:k+1]))) for k,(_,_,_,r,o) in enumerate(chunk)]
        hard=[k for k,(_,_,fam,_,_) in enumerate(chunk) if detailed and not strong_first_pass(base[k][0],base[k][1],model.classes,confidence_floor,fam)]
        if detailed:saved_views+=2*(len(chunk)-len(hard))
        if hard:
            ims=[v for k in hard for v in (ImageEnhance.Contrast(crops[k]).enhance(1.26),crops[k].transpose(Image.Transpose.ROTATE_180))]
            p2,o2,_=model.camera_probabilities(ims)
            for j,k in enumerate(hard):
                rp,ro=base[k];base[k]=(np.concatenate((rp,p2[2*j:2*j+2])),np.concatenate((ro,o2[2*j:2*j+2])))
        for (q,bb,family,_,_), (rows,obj) in zip(chunk,base):
            records.append((bb,family,rows,obj));meta.append(q)
    results=verify(model,im,records,confidence_floor,2 if detailed else 0,progress)
    retries=sum(n for _,n in results)
    for (bb,family,rows,objs),q,((accepted,name,score,gap,obj,votes,need),rounds) in zip(records,meta,results):
        agree=family==name
        if name in {'Fuse','Pin header','IC socket','Bridge rectifier','Rocker switch','7-segment display','Buzzer','Crystal / resonator','Resistor network','DIP switch'} and not agree and score<max(confidence_floor,.65):accepted=False
        if not family and min(bb[2]-bb[0],bb[3]-bb[1])<pitch*.60 and score<.74:accepted=False
        if not family and name in {'DIP integrated circuit','IC socket','DIP switch','7-segment display'} and max(bb[2]-bb[0],bb[3]-bb[1])<pitch*1.7:accepted=False
        if accepted:
            state=('Adaptive match' if rounds else 'Multi-pass match')+f' ({rounds} rescans)'
            candidates.append((1.2+score+(.16 if agree else 0),Detection(bb,Prediction(name,name,state,None,gap,0,score))))
        elif (family and q>=1.38 and obj>=.50 and (score>=.34 or family==name)) or (q>=1.0 and obj>=.73 and name!='Other' and score>=.34 and min(bb[2]-bb[0],bb[3]-bb[1])>=pitch*.62) or (not family and obj>=.90 and name!='Other' and score>=.46 and votes>=need and min(bb[2]-bb[0],bb[3]-bb[1])>=pitch*.82):
            hint=family if name=='Other' else name
            candidates.append((.5+score*.4+obj*.3,Detection(bb,Prediction(None,hint,f'Review / tag ({rounds} rescans)',None,gap,0,score))))
    result=[]
    # Strong matches win; large boxes cannot suppress several small disjoint components.
    for q,d in sorted(candidates,key=lambda a:a[0],reverse=True):
        if any(overlap(d.box,o.box)[0]>.38 or (overlap(d.box,o.box)[1]>.84 and (d.prediction.candidate==o.prediction.candidate or min(area(d.box),area(o.box))/max(1,max(area(d.box),area(o.box)))>.20)) for o in result):continue
        result.append(d)
    accepted=[d for d in result if d.prediction.label is not None]
    reviewed=[d for d in result if d.prediction.label is None]
    # Keep the most evidence-supported review regions readable. Do not cap labels.
    review_limit=max(12,2*len(accepted))
    hidden=max(0,len(reviewed)-review_limit)
    result=accepted+reviewed[:review_limit]
    result.sort(key=lambda d:(d.box[1]//max(10,2*pitch),d.box[0]))
    progress('Scan complete',1.)
    return result,{'reason':f'Background estimated from snapshot ({"grid support" if support is not None else "full-frame fallback"}) | {len(regions)} tiles | {len(selected)} candidate regions, {len(pending)} second-pass comparisons | {learned_count} learned proposals | {retries} adaptive rescans | {saved_views} redundant views skipped | grid scale ~{pitch}px (estimate).'+(f' {hidden} low-priority review regions omitted.' if hidden else ''),'board_map':geom,'structural_rejected':removed,'redundant_views_skipped':saved_views,'pitch':pitch,'tiles':len(regions),'proposals':len(selected),'capped':len(neural)+len(learned)+len(spread)>len(selected)}
