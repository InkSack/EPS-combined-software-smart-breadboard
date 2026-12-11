"""Bounded adaptive verification. Never pick the maximum score over retries."""
import numpy as np
from PIL import Image,ImageEnhance,ImageOps,ImageFilter
from detector import Prediction
# High-risk lookalike classes require a slightly stronger margin and consistent evidence.
LOOKALIKES=({'Diode','Fuse','Resistor','Inductor','Thermistor'},
            {'LED','Ceramic capacitor','Film capacitor','Electrolytic capacitor','Photoresistor'})
def ambiguous(a,b):return any(a in g and b in g for g in LOOKALIKES)

def evidence(rows,objs,classes,floor=.55,family=None):
    p=np.asarray(rows).mean(0);top,second=np.argsort(p)[-2:][::-1]
    name,other=classes[top],classes[second];score=float(p[top]);gap=score-float(p[second])
    votes=int(np.count_nonzero(np.argmax(rows,axis=1)==top))
    tricky=ambiguous(name,other) or (family is not None and family!=name and ambiguous(name,family))
    required=min(.97,floor+(.035 if tricky else 0))
    obj=float(np.mean(objs));need=max(2,int(np.ceil(len(rows)*(.65 if tricky else .57))))
    ok=(name!='Other' and score>=required and gap>=(.18 if tricky else .12) and obj>=.58 and votes>=need)
    # In the retry path the last two independent crop views must not both contradict the proposed label.
    if len(rows)>5 and not np.any(np.argmax(rows[-2:],axis=1)==top):ok=False
    return ok,name,score,gap,obj,votes,need

def strong_first_pass(rows,objs,classes,floor,family):
    """Three independent views required, even for a high first-pass match.
    Easy candidates omit two expensive transforms; unclear ones still use
    the normal adaptive evidence path. No maximum-score selection.
    """
    p=np.asarray(rows)
    i=int(p.mean(0).argmax());order=np.sort(p,axis=1)
    return (classes[i]!='Other' and (family is None or family==classes[i])
            and np.all(p.argmax(1)==i) and p[:,i].min()>=max(.82,floor+.14)
            and np.min(order[:,-1]-order[:,-2])>=.38 and np.min(objs)>=.76)

def retry_views(im,box,n):
    x,y,r,b=box; w,h=r-x,b-y;crop=im.crop(box)
    def pad(f):
        a=max(2,round(w*f));c=max(2,round(h*f))
        return im.crop((max(0,x-a),max(0,y-c),min(im.width,r+a),min(im.height,b+c)))
    if n==0:
        # Include leads/context, compare subtly corrected native crop, and rotate.
        return [pad(.23),ImageOps.autocontrast(crop,cutoff=1),crop.transpose(Image.Transpose.ROTATE_270)]
    # Modest boundary contractions avoid reclassifying the neighboring component.
    a=max(0,round(w*.075));c=max(0,round(h*.075))
    inner=im.crop((x+a,y+c,r-a,b-c))
    return [inner,ImageEnhance.Sharpness(pad(.12)).enhance(1.35),ImageEnhance.Color(crop).enhance(.75)]

def verify(model,im,records,floor=.55,max_rounds=2,progress=lambda *a:None):
    # Records: (box, locator family, evidence probability rows, objectness rows).
    work=[(b,f,np.asarray(p),np.asarray(o).ravel()) for b,f,p,o in records]
    counts=[0]*len(work)
    for k in range(max_rounds):
        eligible=[i for i,(b,f,p,o) in enumerate(work) if not evidence(p,o,model.classes,floor,f)[0]
            and np.mean(o)>=.40 and (model.classes[np.argmax(p.mean(0))]!='Other' or f is not None)]
        if not eligible:break
        # Strong ambiguous candidates first; bounded total by caller's candidate cap.
        for start in range(0,len(eligible),5):
            ids=eligible[start:start+5];progress(f'Adaptive verification {k+1}/{max_rounds} • {min(start+5,len(eligible))}/{len(eligible)} uncertain regions',.87+.11*(k+(start/max(1,len(eligible))))/max_rounds)
            imgs=[v for i in ids for v in retry_views(im,work[i][0],k)]
            pp,oo,_=model.camera_probabilities(imgs)
            for j,i in enumerate(ids):
                b,f,p,o=work[i];work[i]=(b,f,np.concatenate((p,pp[3*j:3*j+3])),np.concatenate((o,oo[3*j:3*j+3])))
                counts[i]+=1
    return [(evidence(p,o,model.classes,floor,f),counts[i]) for i,(b,f,p,o) in enumerate(work)]

def single(model,im,box,floor=.55,detailed=True,progress=lambda *a:None):
    from autoscan import views
    imgs=views(im,box)+retry_views(im,box,0)[:2]
    pp,oo,_=model.camera_probabilities(imgs)
    (ok,name,score,gap,obj,votes,need),n=verify(model,im,[(box,None,pp,oo)],floor,2 if detailed else 0,progress)[0]
    return Prediction(name if ok else None,name,('Verified match' if ok else 'Review / tag')+f' ({n} rescans)',None,gap,0,score)
