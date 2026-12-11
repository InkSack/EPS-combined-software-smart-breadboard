"""Offline feature learning for the V14 visual comparison module.
Trains only explicit train images; reserved older photo tests and new source
groups never contribute to fitting, prototypes or normalization.
"""
import sys,csv,json,collections,random,zipfile,io
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageEnhance,ImageFilter,ImageDraw
from sklearn.linear_model import LogisticRegression
from shape_features import shape
from visual_cues import GROUPS,features,compare,unit
from training.train_board_adaptation import board,add_sprite
from training.render_packages import package,body_leads
from training.train_camera_adapter import camera,padding
R=random.Random(14014); rows=[]
def add(im,c,g,source,test=False,new=False):
    if c not in set(sum(GROUPS,())) or min(im.size)<5:return
    rows.append((im.convert('RGB'),c,g,source,test,new))
# Old isolated and mounted material: all known splits respected.
p=ROOT/'research/v11_photos'
for r in json.load(open(p/'manifest.json')):
    im=Image.open(p/r['file'])
    for c,b in r.get('annotations',[]):add(im.crop(b) if b else im,c,r['file'],'old mounted' if r['category']=='board' else 'old isolated',r['split']!='train')
p=ROOT/'research/V12_photo_library'
for file in ['source_manifest.csv','specialist_source_manifest.csv']:
    groups=collections.defaultdict(list)
    for r in csv.DictReader(open(p/file)):
        if r['split']=='test':add(Image.open(p/r['filename']),r['class'],r['source_group'],'old '+r['source'],True)
        else:groups[r['class']].append(r)
    for c,rs in groups.items():
        for r in R.sample(rs,min(65,len(rs))):add(Image.open(p/r['filename']),c,r['source_group'],'old '+r['source'])
for name in ['V13_photo_library','V13_targeted_library']:
    p=ROOT/'research'/name
    for r in json.load(open(p/'manifest.json')):add(Image.open(p/r['crop']),r['class_name'],r['group'],name,r['split']=='test')
# New photographs, with a disjoint capture-prefix development holdout.
# MME physical specimen identity is unknown; this is not a new-specimen test.
p=ROOT/'research/V14_photo_library';manifest=json.load(open(p/'manifest.json'))
for r in manifest:
    c=r['class_name'];g=r['source_group'];t=r['split']=='test' or g in {'MME-68','MME-63'}
    if g in {'MME-68','MME-63'}:r['split']='test'
    add(Image.open(p/r['filename']),c,g,'new MME' if g.startswith('MME') else 'new Commons',t,True)
(p/'manifest.json').write_text(json.dumps(manifest,indent=2))
# Transparent procedural renderings supplement scarce physical examples.
mp={'DIP integrated circuit':'IC','Pin header':'Header','TO-220 semiconductor':'TO-220 package','Transistor / TO-92':'Transistor','Push button':'Switch','Crystal / resonator':'Crystal'}
for c in dict.fromkeys(sum(GROUPS,())):
    for i in range(34):
        im,pitch=board();spr,w,h,lead=package(R,mp.get(c,c));w=max(7,round(w*pitch*R.uniform(.65,1.13)));h=max(7,round(h*pitch*R.uniform(.65,1.13)))
        ang=R.uniform(0,360);spr=spr.resize((w,h),Image.Resampling.LANCZOS).rotate(ang,Image.Resampling.BICUBIC,expand=True)
        x,y=im.width//2,im.height//2;body_leads(ImageDraw.Draw(im),R,x,y,w,h,ang,lead,pitch)
        b=add_sprite(im,spr,(x,y));b=padding(im,b,round(pitch*R.uniform(.05,.45)))
        add(camera(im.crop(b)),c,f'v14-synth-{c}-{i}','simulated mounted',i>=29)
# Physically realistic augmentations only in training. New photos get more
# views; duplicate views are counted as such and weighted by source.
real_count=sum(not t and n for _,_,_,_,t,n in rows)
orig=len(rows)
for im,c,g,s,t,n in rows[:orig]:
    if t:continue
    add(camera(im.rotate(R.choice([90,180,270]),expand=True)),c,g,'augmented '+s,False,n)
    if n:add(ImageEnhance.Color(im).enhance(R.uniform(.7,1.25)),c,g,'augmented '+s,False,n)
print('Extracting',len(rows),'views',flush=True);X=np.stack([features(r[0]) for r in rows]);B=np.stack([shape(r[0]) for r in rows])
Y=np.array([r[1] for r in rows]);G=np.array([r[2] for r in rows]);S=np.array([r[3] for r in rows]);T=np.array([r[4] for r in rows]);N=np.array([r[5] for r in rows])
heads={};report={'new_real_training_crops':real_count,'new_real_total_crops':len(manifest),'training_views':int((~T).sum()),'evaluation_views':int(T.sum()),'groups':[]}
for k,group in enumerate(GROUPS):
    sel=np.isin(Y,group);tr=sel&~T;te=sel&T;classes=np.array(group)
    y=Y[tr];c=collections.Counter(y);gc=collections.Counter(zip(y,G[tr]))
    w=np.array([np.clip(100/c[a],.3,3.)*min(1,9/gc[a,g]) for a,g in zip(y,G[tr])]);w*=np.where(N[tr],1.6,1)
    xm=X[tr].mean(0);xs=np.maximum(X[tr].std(0),.005);v=np.clip((X[tr]-xm)/xs,-6,6)
    model=LogisticRegression(max_iter=400,C=.6).fit(v,y,sample_weight=w)
    # Class order explicit, independent of sklearn ordering.
    idx=[list(model.classes_).index(c) for c in classes]
    proto=[];pi=[]
    for j,c in enumerate(classes):
        a=unit(v[y==c]);n=min(28,len(a));first=int(np.argmax(a@a.mean(0)));used=[first];best=a@a[first]
        for _ in range(n-1):
            q=int(np.argmin(best));used.append(q);best=np.maximum(best,a@a[q])
        proto.extend(a[used]);pi.extend([j]*n)
    heads.update({f'mean{k}':xm,f'std{k}':xs,f'weights{k}':model.coef_[idx].astype(np.float32),f'bias{k}':model.intercept_[idx].astype(np.float32),f'prototypes{k}':np.array(proto,np.float32),f'indices{k}':np.array(pi)})
    a,p,q,sim=compare(X[te],heads,k);pred=classes[a.argmax(1)];truth=Y[te]
    # Earlier shape descriptor baseline trained without V14 photos.
    bt=tr&~N;bm=B[bt].mean(0);bs=np.maximum(B[bt].std(0),.005)
    baseline=LogisticRegression(max_iter=400,C=.6).fit(np.clip((B[bt]-bm)/bs,-6,6),Y[bt])
    old=baseline.predict(np.clip((B[te]-bm)/bs,-6,6))
    order=np.sort(a,axis=1);mask=(p.argmax(1)==q.argmax(1))&(order[:,-1]>.60)&(order[:,-1]-order[:,-2]>.25)&(sim[np.arange(len(a)),a.argmax(1)]>.38)
    # Real photo vs synthetic separately. Enable if real heldouts give useful
    # selective evidence, with at least five accepted examples, not simply high scores.
    real=S[te]!='simulated mounted';m=real&mask
    enabled=int(m.sum())>=5 and (pred[m]==truth[m]).mean()>=.75
    heads[f'enabled{k}']=np.array(enabled)
    def score(m):return {'n':int(m.sum()),'old_shape_correct':int((old[m]==truth[m]).sum()),'new_cue_correct':int((pred[m]==truth[m]).sum()),'evidence_eligible':int((mask&m).sum()),'eligible_correct':int((pred[mask&m]==truth[mask&m]).sum())}
    report['groups'].append({'classes':list(group),'enabled':bool(enabled),'real_photo':score(real),'simulated':score(~real),'per_class_real':{c:score(real&(truth==c)) for c in group}})
    print(group,report['groups'][-1]['real_photo'],'enabled',enabled,flush=True)
np.savez_compressed(ROOT/'models/visual_cues_v14.npz',**heads)
(ROOT/'research/V14_cue_training.json').write_text(json.dumps(report,indent=2))
with open(ROOT/'research/V14_sample_manifest.csv','w',newline='') as f:
 w=csv.writer(f);w.writerow(['class','source_group','source','split']);w.writerows((c,g,s,'test' if t else 'train') for _,c,g,s,t,_ in rows)
print(json.dumps(report,indent=2),flush=True)
