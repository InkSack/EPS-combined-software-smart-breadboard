"""Reproducible supervised adaptation, using local attributed photos only.
Run from package root using Python with numpy, Pillow, scikit-learn, ORT.
--native uses the development Linux ORT shim instead of Python ORT.
"""
from pathlib import Path
import argparse,sys,json,random,collections
import numpy as np
from PIL import Image,ImageDraw,ImageEnhance,ImageFilter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from neural import CPUModel,tensor,features,softmax
from sklearn.linear_model import LogisticRegression
ROOT=Path(__file__).resolve().parents[1]
rng=random.Random(20261207)
def alias(s):return {'Rotary potentiometer':'Potentiometer','TO-220 regulator':'TO-220 semiconductor'}.get(s,s)
def augment(im):
    im=im.rotate(rng.uniform(-180,180),Image.Resampling.BICUBIC,expand=True,fillcolor=tuple(np.asarray(im)[0,0]))
    w,h=im.size;im=im.resize((max(12,int(w*rng.uniform(.65,1.1))),max(12,int(h*rng.uniform(.65,1.1)))),Image.Resampling.BICUBIC)
    if rng.random()<.6:
        scale=rng.uniform(.24,.75);im=im.resize((max(8,round(im.width*scale)),max(8,round(im.height*scale))),Image.Resampling.BILINEAR)
    im=ImageEnhance.Brightness(im).enhance(rng.uniform(.75,1.25))
    return ImageEnhance.Color(im).enhance(rng.uniform(.65,1.3))
def atlas():
    rows=json.loads((ROOT/'research/atlas_photo_manifest.json').read_text())
    sheets=sorted((ROOT/'research').glob('0[1-5]*.jpg')); opened=[Image.open(p).convert('RGB') for p in sheets]
    for row in rows:
        r,c=map(int,row['slot'].split('.')); x=25+(c-1)*215;y=113+(r-1)*205
        im=opened[int(row['sheet'][:2])-1].crop((x+2,y+33,x+200,y+181))
        a=np.asarray(im).astype(int);m=np.max(abs(a-[241,244,245]),axis=2)>18
        ys,xs=np.where(m)
        if len(xs)>12:im=im.crop((xs.min(),ys.min(),xs.max()+1,ys.max()+1))
        if min(im.size)>6:yield im,alias(row['family']),row['original_file']
def board():
    p=rng.randint(12,23);w,h=22*p,13*p
    im=Image.new('RGB',(w,h),tuple(rng.randint(208,247) for _ in range(3)));d=ImageDraw.Draw(im)
    for j in range(1,12):
        if j==6:continue
        for i in range(1,22):
            x,y=i*p,j*p;s=max(2,p//7)
            d.rectangle((x-s,y-s,x+s,y+s),fill=(76,70,66))
            d.line((x-s,y-s,x+s,y-s),fill=(163,157,151),width=1)
    for j,color in [(0,'#af3939'),(12,'#396b9e')]:d.line((0,j*p+3,w,j*p+3),fill=color,width=2)
    for _ in range(5):
        x,y=rng.randrange(1,20)*p,rng.randrange(1,11)*p
        d.line([(x,y),(min(w-1,x+3*p),min(h-1,y+p))],fill=rng.choice(['#1b2425','#bc1e20','#ddb013','#1b745c']),width=max(3,p//4))
    return im,p
def add_sprite(im,s,center):
    x,y=center;w,h=s.size;im.paste(s,(x-w//2,y-h//2),s)
    return (max(0,x-w//2-3),max(0,y-h//2-3),min(im.width,x+(w+1)//2+3),min(im.height,y+(h+1)//2+3))
def real_crops():
    # Hand-labelled body boxes drawn on the 1100px inspection image.
    lm={
        'Resistor':[(222,138),(165,192),(420,149),(402,224),(299,260),(174,319),(220,370),(330,341),(415,375),(626,198),(687,159),(609,264),(703,270),(796,305),(743,330),(683,378),],
        'DIP integrated circuit':[(182,257),(333,260),(484,264),(647,270),(786,267)],
        'Electrolytic capacitor':[(327,165),(580,171),(853,305)],
        'Photoresistor':[(630,287),(647,365)],
        'Film capacitor':[(205,164),(773,342),(633,348)],
        'Potentiometer':[(85,407),(551,384)]}
    im=Image.open(ROOT/'research/board_photos/lm358_board.jpg').convert('RGB');s=im.width/1100
    for cl,centers in lm.items():
        for i,(x,y) in enumerate(centers):
            if cl=='Resistor':
                # orientation inferred by the visually inspected photo.
                vertical=(x,y) in [(222,138),(420,149),(299,260),(220,370),(415,375),(687,159),(609,264),(703,270),(683,378),]
                w,h=(17,44) if vertical else (44,19)
            else:w,h={'DIP integrated circuit':(65,45),'Electrolytic capacitor':(49,58),'Photoresistor':(37,38),'Film capacitor':(77,41),'Potentiometer':(125,180)}[cl]
            box=tuple(round(v*s) for v in (x-w/2,y-h/2,x+w/2,y+h/2))
            yield im.crop(box),cl,'lm358_board:'+str(cl)+str(i)
    im=Image.open(ROOT/'research/board_photos/bits_dali.jpg').convert('RGB')
    for i,(cl,box) in enumerate([('Resistor',(582,378,638,397)),('Resistor',(627,394,678,422)),('Resistor',(591,479,637,500)),('Resistor',(771,363,824,387)),('Resistor',(771,616,826,655)),('Diode',(851,406,891,430)),('Bridge rectifier',(879,353,953,438))]):
        yield im.crop(box),cl,'bits_dali:'+str(i)
    # Water-level photo was previously used as a development test. It now becomes
    # TRAINING data (never count final results on it as independent validation).
    im=Image.open(ROOT/'research/board_photos/water_level.jpg').convert('RGB');s=im.width/1000
    # Coordinates on the 1000px inspection view; annotate clearly visible bodies.
    water={
      'LED':[(346,266,20,23),(317,433,22,25),(403,444,23,24),(497,438,23,24),(600,445,22,25),(656,445,23,25)],
      'Electrolytic capacitor':[(313,302,24,30),(450,251,23,29),(443,326,35,27),(323,502,28,27),(414,503,26,32),(500,503,29,29),(612,510,38,25),(673,501,37,27)],
      'Transistor / TO-92':[(406,262,22,17),(365,299,18,17),(399,304,19,17),(296,480,20,18),(388,481,18,18),(480,481,20,17),(581,480,18,18),(638,481,19,18)],
      'Resistor':[(280,239,12,28),(360,204,23,14),(445,202,20,17),(497,203,12,24),(375,307,12,25),(455,307,22,14),(295,397,14,25),(417,386,14,24),(488,389,14,23),(548,406,24,15),(631,391,14,25),(276,457,25,13),(364,460,25,14),(461,448,25,13),(553,458,25,14),(680,470,24,13),(280,479,13,30),(376,480,13,25),(456,478,13,25),(566,484,13,29)],
      'Diode':[(277,366,13,25)]}
    for cl,boxes in water.items():
        for i,(x,y,w,h) in enumerate(boxes):
            box=tuple(round(v*s) for v in (x-w/2,y-h/2,x+w/2,y+h/2))
            yield im.crop(box),cl,'water_level:'+str(cl)+str(i)
def main():
    a=argparse.ArgumentParser();a.add_argument('--native',action='store_true');args=a.parse_args()
    if args.native:
        from tools.native_ort_check import Session
    else:Session=CPUModel
    classes=np.load(ROOT/'models/classifier.npz')['classes'].tolist()
    samples=[];labels=[];splits=[];kinds=[]
    def add(im,cl,split,kind):
        if cl in classes:samples.append(im.convert('RGB'));labels.append(cl);splits.append(split);kinds.append(kind)
    atlas_rows=list(atlas());by=collections.defaultdict(list)
    for _,cl,g in atlas_rows:
        if g not in by[cl]:by[cl].append(g)
    val={groups[-1] for groups in by.values() if len(groups)>2}
    for im,cl,g in atlas_rows:
        split='val' if g in val else 'train'
        add(im,cl,split,'archived real individual photo');add(augment(im),cl,split,'individual augmented')
    sprites=json.loads((ROOT/'reference/sprites/manifest.json').read_text())
    usable=[r for r in sprites if r['original_file'] not in val and alias(r['family']) in classes]
    scene_dir=ROOT/'research'/'synthetic_montages';scene_dir.mkdir(exist_ok=True)
    for n in range(35):
        im,p=board(); placed=[]
        for j,r in enumerate(rng.sample(usable,min(6,len(usable)))):
            sprite=Image.open(ROOT/'reference/sprites'/r['file']).convert('RGBA')
            target=rng.uniform(1.4,3.7)*p;scale=target/max(sprite.size)
            sprite=sprite.resize((max(4,round(sprite.width*scale)),max(4,round(sprite.height*scale))),Image.Resampling.LANCZOS).rotate(rng.uniform(-180,180),Image.Resampling.BICUBIC,expand=True)
            x=(3+j%3*7)*p;y=(3+j//3*6)*p
            box=add_sprite(im,sprite,(x,y));placed.append((box,alias(r['family'])))
        im=ImageEnhance.Brightness(im).enhance(rng.uniform(.80,1.15))
        for box,cl in placed:
            crop=im.crop(box)
            add(crop,cl,'train','synthetic mounted component')
            add(augment(crop),cl,'train','synthetic mounted augmented')
        for j in range(3):
            x,y=rng.randint(1,20)*p,rng.choice([1,6,11])*p
            add(im.crop((max(0,x-p),max(0,y-p),min(im.width,x+p),min(im.height,y+p))), 'Other','train' if n<29 else 'val','synthetic board negative')
        if n<5:im.save(scene_dir/f'scene_{n+1}.jpg')
    # Procedural overhead packages supply dome, can-top, lead and pin patterns
    # that are often absent in side-on catalog photos. Explicitly synthetic.
    from training.render_packages import package,body_leads
    package_map={'LED':'LED','Electrolytic capacitor':'Electrolytic capacitor','Ceramic capacitor':'Ceramic capacitor','Film capacitor':'Film capacitor','Transistor / TO-92':'Transistor','DIP integrated circuit':'IC','Resistor':'Resistor','Diode':'Diode','Inductor':'Inductor','Push button':'Switch','TO-220 semiconductor':'TO-220 package','Potentiometer':'Potentiometer','Buzzer':'Buzzer','Fuse':'Fuse','Pin header':'Header'}
    for cl,kind in package_map.items():
        for i in range(34 if cl in ('LED','Electrolytic capacitor','Transistor / TO-92','Ceramic capacitor') else 14):
            im,p=board();s0,w,h,lead=package(rng,kind)
            angle=rng.choice([0,90,180,270])+rng.uniform(-18,18)
            w,h=round(w*p),round(h*p*rng.uniform(.68,1.15))
            sprite=s0.resize((max(5,w),max(5,h)),Image.Resampling.LANCZOS).rotate(angle,Image.Resampling.BICUBIC,expand=True)
            cx,cy=im.width//2,im.height//2
            body_leads(ImageDraw.Draw(im),rng,cx,cy,w,h,angle,lead,p)
            box=add_sprite(im,sprite,(cx,cy));crop=im.crop(box)
            if i%3==0:crop=crop.resize((max(9,crop.width//2),max(9,crop.height//2)),Image.Resampling.BILINEAR)
            crop=ImageEnhance.Brightness(crop).enhance(rng.uniform(.60,1.15))
            add(crop,cl,'train','procedural top-view package crop')
    # More accurate full-body crops of real mounted components (not just catalog cutouts).
    for im,cl,g in real_crops():
        add(im,cl,'train','new real mounted crop');add(augment(im),cl,'train','new real mounted augmented')
        if g.startswith('water_level:'):
            for _ in range(3):add(augment(im),cl,'train','new real mounted augmented')
    # Explicit negative patches of rails, holes, wiring and empty backdrop.
    for name,boxes in {'lm358_board':[(1000,175,1090,238),(1400,350,1500,430),(1450,650,1660,750),(400,85,550,125),(100,750,220,850)],'bits_dali':[(100,100,280,220),(1000,470,1100,530),(1280,410,1340,490),(1360,20,1530,110),(1480,650,1600,790)],'etekcity':[(20,600,200,800),(1500,50,1650,200),(20,1040,200,1200)]}.items():
        im=Image.open(ROOT/'research/board_photos'/f'{name}.jpg')
        for b in boxes:
            p=im.crop(b)
            for _ in range(5):add(augment(p),'Other','train','new real negative')
    print('Embedding',len(samples),collections.Counter(kinds),flush=True)
    s=Session(ROOT/'models/dinov2_small_quantized.onnx')
    z=[]
    for k in range(0,len(samples),8):
        z.append(features(s.run(tensor(samples[k:k+8]))))
        if k%80==0:print(k,flush=True)
    z=np.concatenate(z);y=np.array(labels);v=np.array(splits)=='val'
    lr=LogisticRegression(C=10,max_iter=700,class_weight='balanced').fit(z[~v],y[~v])
    assert list(lr.classes_)==classes
    weights=lr.coef_.astype(np.float32);bias=lr.intercept_.astype(np.float32)
    p=softmax(z[v]@weights.T+bias);pred=np.array(classes)[p.argmax(axis=1)]
    report={'training_views':int((~v).sum()),'validation_views':int(v.sum()),'counts_by_source':dict(collections.Counter(kinds)),'training_by_class':dict(collections.Counter(y[~v].tolist())),'validation_crop_top1':float(np.mean(pred==y[v])),'validation_limit':'New adaptation photo-group holdout; previous V8 head may have seen the atlas. Synthetic negatives only. Not scene accuracy.'}
    np.savez_compressed(ROOT/'models/board_adapter.npz',classes=np.array(classes),weights=weights,bias=bias)
    (ROOT/'research/board_adapter_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2),flush=True)
if __name__=='__main__':main()
