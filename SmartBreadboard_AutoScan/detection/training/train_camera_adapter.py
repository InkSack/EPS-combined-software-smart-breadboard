"""Train low-resolution/board-context recognition head offline. No user input.
Sources reused from V9 attributed photographs, sprites and procedural packages.
"""
import sys,io,random,json,collections
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
from PIL import Image,ImageDraw,ImageEnhance,ImageFilter
from neural import features,tensor,softmax
from neural import CPUModel
if "--native" in sys.argv:
    from tools.native_ort_check import Session
else:Session=CPUModel
from sklearn.linear_model import LogisticRegression
from training.train_board_adaptation import atlas,real_crops,board,add_sprite,alias
from training.render_packages import package,body_leads
ROOT=Path(__file__).resolve().parents[1]; R=random.Random(1041); N=np.random.default_rng(1041)
classes=np.load(ROOT/'models/classifier.npz')['classes'].tolist()
samples=[];labels=[];groups=[];kinds=[];val=[]
def add(im,label,g,kind,holdout=False):
    if label in classes and min(im.size)>=6:
        samples.append(im.convert('RGB'));labels.append(label);groups.append(g);kinds.append(kind);val.append(holdout)
def camera(im,small=True):
    """Illustrative simulated sensor degradation, NOT actual camera photographs."""
    im=im.convert('RGB')
    if small:
        # Body short edge may only be 7–28 actual camera pixels.
        target=R.randint(8,30);s=min(1,target/min(im.size))
        im=im.resize((max(6,round(im.width*s)),max(6,round(im.height*s))),Image.Resampling.BILINEAR)
    if R.random()<.7:im=im.filter(ImageFilter.GaussianBlur(R.uniform(.25,1.1)))
    im=ImageEnhance.Brightness(im).enhance(R.uniform(.68,1.22))
    im=ImageEnhance.Contrast(im).enhance(R.uniform(.70,1.12))
    a=np.asarray(im).astype(np.float32);a*=np.array([R.uniform(.92,1.10),R.uniform(.94,1.04),R.uniform(.89,1.09)])[None,None,:]
    a+=N.normal(0,R.uniform(.3,4),a.shape)
    im=Image.fromarray(np.clip(a,0,255).astype(np.uint8))
    b=io.BytesIO();im.save(b,format='JPEG',quality=R.randint(50,94));b.seek(0)
    return Image.open(b).convert('RGB')
def padding(im,b,p):
    x,y,r,d=b;return (max(0,x-p),max(0,y-p),min(im.width,r+p),min(im.height,d+p))
def region(im,b,cl,g,kind,hold=False):
    # Tight body, a little context, and a different exposure/blur/size.
    add(im.crop(b),cl,g,kind,hold)
    add(camera(im.crop(padding(im,b,max(2,round(min(b[2]-b[0],b[3]-b[1])*.20))))),cl,g,kind+' degraded',hold)
def main():
    rows=list(atlas());by=collections.defaultdict(list)
    for _,cl,g in rows:
        if g not in by[cl]:by[cl].append(g)
    held={v[-1] for v in by.values() if len(v)>3}
    for im,cl,g in rows:
        add(im,cl,g,'real atlas',g in held);add(camera(im),cl,g,'atlas camera simulation',g in held)
    for im,cl,g in real_crops():
        add(im,cl,g,'real mounted',False)
        for k in range(3):add(camera(im),cl,g,'mounted camera simulation',False)
    sprites=json.loads((ROOT/'reference/sprites/manifest.json').read_text())
    sprites=[r for r in sprites if r['original_file'] not in held and alias(r['family']) in classes]
    mp={'LED':'LED','Electrolytic capacitor':'Electrolytic capacitor','Ceramic capacitor':'Ceramic capacitor','Film capacitor':'Film capacitor','Transistor / TO-92':'Transistor','DIP integrated circuit':'IC','Resistor':'Resistor','Diode':'Diode','Inductor':'Inductor','Push button':'Switch','TO-220 semiconductor':'TO-220 package','Potentiometer':'Potentiometer','Buzzer':'Buzzer','Fuse':'Fuse','Pin header':'Header'}
    for n in range(75):
        hold=n>=65
        im,p=board();placed=[]
        # Different layout and dense board context; synthetic validation scenes separate by group.
        for j in range(6):
            cx=(3+j%3*7)*p+R.randint(-p//2,p//2);cy=(3+j//3*6)*p+R.randint(-p//2,p//2)
            if R.random()<.35 and not hold:
                r=R.choice(sprites);cl=alias(r['family']);spr=Image.open(ROOT/'reference/sprites'/r['file']).convert('RGBA')
                scale=p*R.uniform(1.6,3.6)/max(spr.size)
                spr=spr.resize((max(6,round(spr.width*scale)),max(6,round(spr.height*scale))),Image.Resampling.LANCZOS).rotate(R.choice([0,90,180,270])+R.uniform(-35,35),Image.Resampling.BICUBIC,expand=True)
            else:
                cl=R.choice(list(mp));spr,w,h,lead=package(R,mp[cl]);w,h=max(6,round(w*p)),max(6,round(h*p))
                a=R.choice([0,90,180,270])+R.uniform(-25,25)
                spr=spr.resize((w,h),Image.Resampling.LANCZOS).rotate(a,Image.Resampling.BICUBIC,expand=True)
                body_leads(ImageDraw.Draw(im),R,cx,cy,w,h,a,lead,p)
            b=add_sprite(im,spr,(cx,cy));placed.append((b,cl))
        # Vary whole board before clipping patches. Preserve original geometry.
        im=ImageEnhance.Brightness(im).enhance(R.uniform(.65,1.17))
        for b,cl in placed:region(im,b,cl,'synthetic-'+str(n),'synthetic mounted',hold)
        # Negatives: empty holes, power rails, wires, cropped background, not overlapping a body.
        for k in range(12):
            x=R.randint(0,im.width-2*p);y=R.randint(0,im.height-2*p)
            b=(x,y,min(im.width,x+R.randint(p,3*p)),min(im.height,y+R.randint(p,3*p)))
            if any(max(0,min(b[2],a[2])-max(b[0],a[0]))*max(0,min(b[3],a[3])-max(b[1],a[1]))>0 for a,_ in placed):continue
            add(camera(im.crop(b)),'Other','synthetic-'+str(n),'synthetic negative',hold)
            if k>8:break
    # Real negatives selected from source scenes which do not cover a labelled component.
    for fn,bb in {'lm358_board':[(1000,175,1090,238),(1400,350,1500,430),(1450,650,1660,750),(400,85,550,125),(100,750,220,850)],'bits_dali':[(100,100,280,220),(1000,470,1100,530),(1280,410,1340,490),(1360,20,1530,110),(1480,650,1600,790)],'etekcity':[(20,600,200,800),(1500,50,1650,200),(20,1040,200,1200)]}.items():
        im=Image.open(ROOT/'research/board_photos'/f'{fn}.jpg')
        for i,b in enumerate(bb):
            for _ in range(6):add(camera(im.crop(b)),'Other',fn,'real negative simulation')
    print('Embedding',len(samples),collections.Counter(kinds),flush=True)
    enc=Session(ROOT/'models/dinov2_small_quantized.onnx');z=[]
    for i in range(0,len(samples),8):
        z.append(features(enc.run(tensor(samples[i:i+8]))))
        if i%160==0:print(i,flush=True)
    z=np.concatenate(z);y=np.array(labels);v=np.array(val)
    lr=LogisticRegression(C=7,max_iter=600,class_weight='balanced').fit(z[~v],y[~v]);assert list(lr.classes_)==classes
    pred=lr.predict(z[v]);obj=LogisticRegression(C=2,max_iter=400,class_weight='balanced').fit(z[~v],y[~v]!='Other')
    np.savez_compressed(ROOT/'models/camera_adapter.npz',classes=np.array(classes),weights=lr.coef_.astype(np.float32),bias=lr.intercept_.astype(np.float32),object_weights=obj.coef_.astype(np.float32),object_bias=obj.intercept_.astype(np.float32))
    report={'train_views':int((~v).sum()),'val_views':int(v.sum()),'validation_top1':float((pred==y[v]).mean()),'validation_objectness_accuracy':float((obj.predict(z[v])==(y[v]!='Other')).mean()),'counts_by_source':dict(collections.Counter(kinds)),'training_by_class':dict(collections.Counter(y[~v].tolist())),'note':'Holdout of new adaptation atlas file groups and synthetic scenes; old model may have seen some prior photos. Simulations are not real new camera photos and crop accuracy is not scene accuracy.'}
    (ROOT/'research/V10_camera_training.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
