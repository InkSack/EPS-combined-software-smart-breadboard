"""Fit a context-adapted recognition and objectness head; train only on recorded splits."""
import sys,json,csv,random,collections,hashlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw,ImageEnhance,ImageFilter
import numpy as np
from sklearn.linear_model import LogisticRegression
from neural import NeuralModel
from v13_head import combine
from training.train_board_adaptation import board,add_sprite
from training.train_camera_adapter import camera,padding
from training.render_packages import package,body_leads
ROOT=Path(__file__).resolve().parents[1];R=random.Random(133021)
model=NeuralModel();model.v13=None;classes=model.classes
old=np.load(ROOT/'models/ensemble_v12.npz');f=np.load(ROOT/'models/ensemble_v11.npz')
rows=[]
def add(im,c,g,s,h):
    if c in classes and min(im.size)>=6:rows.append((im.convert('RGB'),c,g,s,h))
def real(im,c,g,s,h,aug=1):
    add(im,c,g,s,h)
    if not h:
        for _ in range(aug):
            rot=im.rotate(R.choice([0,90,180,270]),expand=True)
            add(camera(rot),c,g,s+' degraded',False)
# Remove crops with partial bodies, other objects or labels visually ambiguous.
p=ROOT/'research/V13_photo_library';raw=json.load(open(p/'manifest.json'));keep={0,1,2,4,8,9,10,11,12,13,14,15,16,24,25,26,29,30,31,32,33,34,35,37,38,46,49,50,52,53}
new=[]
for r in raw:
    if int(r['crop'][4:7]) not in keep:
        (p/r['crop']).unlink(missing_ok=True);continue
    new.append(r);real(Image.open(p/r['crop']),r['class_name'],r['group'],'new attributed photos',r['split']=='test',3)
(p/'manifest.json').write_text(json.dumps(new,indent=2))
# V12 real-photo rehearsal plus old test independent of V13 fit.
lib=ROOT/'research/V12_photo_library';rr=list(csv.DictReader(open(lib/'source_manifest.csv')))
by=collections.defaultdict(list)
for r in rr:
    if r['split']=='test':
        add(Image.open(lib/r['filename']),r['class'],r['source_group'],'V12 heldout photo',True)
    else:by[r['class']].append(r)
for c,group in by.items():
    for r in R.sample(group,min(len(group),35)):
        real(Image.open(lib/r['filename']),c,r['source_group'],'V12 real replay',False,1)
# Real mounted training-only source locations and contextual crop perturbations.
bp=ROOT/'research/v11_photos';bm=json.load(open(bp/'manifest.json'))
for r in bm:
    if r['category']!='board' or r['split']!='train':continue
    im=Image.open(bp/r['file']).convert('RGB')
    for c,b in r.get('annotations',[]):
        real(im.crop(b),c,r['file'],'existing mounted photo replay',False,1)
        add(camera(im.crop(padding(im,b,max(2,round(min(b[2]-b[0],b[3]-b[1])*.35))))),c,r['file'],'mounted wider context',False)
# New varied board scenes, independent seeds and dense neighboring parts.
priority={'Diode','Fuse','LED','Ceramic capacitor','Film capacitor','Electrolytic capacitor','Inductor','Resistor'}
mp={c:c for c in classes if c!='Other'}
mp.update({'DIP integrated circuit':'IC','Transistor / TO-92':'Transistor','TO-220 semiconductor':'TO-220 package','Push button':'Switch','Pin header':'Header','Crystal / resonator':'Crystal'})
for c,k in mp.items():
    count=26 if c in priority else 12
    for i in range(count):
        im,pitch=board();spr,w,h,lead=package(R,k)
        w=max(6,round(w*pitch*R.uniform(.58,1.2)));h=max(6,round(h*pitch*R.uniform(.65,1.18)))
        angle=R.uniform(0,360);spr=spr.resize((w,h),Image.Resampling.LANCZOS).rotate(angle,Image.Resampling.BICUBIC,expand=True)
        x,y=im.width//2,im.height//2
        # Neighbouring wire, grid, lead geometry and additional off-centre bodies.
        for j in range(2):
            s2,ww,hh,_=package(R,R.choice(list(mp.values())))
            s2=s2.resize((max(6,round(ww*pitch*.8)),max(6,round(hh*pitch*.8))),Image.Resampling.LANCZOS)
            add_sprite(im,s2,(x+(-1 if j else 1)*6*pitch,y+R.randint(-2,2)*pitch))
        body_leads(ImageDraw.Draw(im),R,x,y,w,h,angle,lead,pitch)
        b=add_sprite(im,spr,(x,y));b=padding(im,b,round(pitch*R.uniform(.05,.8)))
        add(camera(im.crop(b)),c,f'v13-render-{c}-{i}','new dense simulated mounted',i>=count-3)
# Numerous hard-negative patches. Synthetic board only, no unlabeled real
# populated region treated as negative. Rails, shadows, holes, markings and wires.
for i in range(210):
    im,pitch=board();d=ImageDraw.Draw(im)
    for j in range(4):d.text((R.randrange(im.width-24),R.randrange(im.height-10)),str(R.randint(1,64)),fill=(90,90,90))
    if i%3==0:d.line((30,2*pitch,im.width-20,2*pitch),fill='#af3d40',width=2)
    x=R.randrange(im.width-3*pitch);y=R.choice([0,im.height-3*pitch,R.randrange(im.height-3*pitch)])
    add(camera(im.crop((x,y,x+R.randint(pitch,3*pitch),y+R.randint(pitch,3*pitch)))),'Other',f'v13-negative-{i}','new simulated board negatives',i>=180)
# Original V12 targeted photo manifest included train-only.
print('Embedding',len(rows),collections.Counter(r[3] for r in rows),flush=True)
zz=[];pp=[];oo=[]
for i in range(0,len(rows),12):
    p,o,z=model.camera_probabilities([r[0] for r in rows[i:i+12]])
    zz.append(z);pp.append(p);oo.append(o)
    if i%120==0:print('Processed',i,flush=True)
z=np.concatenate(zz);prev=np.concatenate(pp);obj=np.concatenate(oo)
y=np.array([r[1] for r in rows]);v=np.array([r[4] for r in rows]);src=np.array([r[3] for r in rows])
X=np.concatenate([z[~v],f['refs'],old['new_refs'].astype(np.float32)])
Y=np.concatenate([y[~v],np.array(classes)[f['indices']],np.array(classes)[old['new_indices']]])
cnt=collections.Counter(Y);sample=np.array([min(3,max(.25,200/cnt[c])) for c in Y]);sample[:(~v).sum()]*=1.6
lr=LogisticRegression(C=5,max_iter=350).fit(X,Y,sample_weight=sample);assert lr.classes_.tolist()==classes
o=LogisticRegression(C=3,max_iter=350,class_weight='balanced').fit(X,Y!='Other',sample_weight=sample)
head={'classes':np.array(classes),'weights':lr.coef_.astype(np.float32),'bias':lr.intercept_.astype(np.float32),'object_weights':o.coef_.astype(np.float32),'object_bias':o.intercept_.astype(np.float32),'new_refs':z[~v].astype(np.float16),'new_indices':np.array([classes.index(c) for c in y[~v]])}
p2,o2=combine(prev[v],obj[v],z[v],head)
oldp=np.array(classes)[prev[v].argmax(1)];newp=np.array(classes)[p2.argmax(1)]
report={'training_views':int((~v).sum()),'heldout_views':int(v.sum()),'rehearsal_feature_vectors':len(f['refs'])+len(old['new_refs']),'new_real_photo_crops':len(new),'new_source_files':len({r['file'] for r in new}),'new_photo_training_crops':sum(r['split']=='train' for r in new),'source_counts':dict(collections.Counter(src)),'class_results':{},'source_results':{}}
for key,arr in [('source_results',src[v]),('class_results',y[v])]:
    for k in sorted(set(arr)):
        m=arr==k;report[key][k]={'n':int(m.sum()),'v12_correct':int((oldp[m]==y[v][m]).sum()),'v13_correct':int((newp[m]==y[v][m]).sum())}
# Avoid regressing previous independent real photos by more than 2 correct crops.
m=src[v]=='V12 heldout photo'
if (newp[m]==y[v][m]).sum()+2<(oldp[m]==y[v][m]).sum():
    report['decision']='Candidate head not promoted: pre-existing independent real-photo regression';print(report['decision'],flush=True)
    np.savez_compressed(ROOT/'models/ensemble_v13_candidate.npz',**head)
else:
    report['decision']='Promoted context-adaptation head';np.savez_compressed(ROOT/'models/ensemble_v13.npz',**head)
(ROOT/'research/V13_training.json').write_text(json.dumps(report,indent=2))
with open(ROOT/'research/V13_sample_manifest.csv','w',newline='') as fp:
    wr=csv.writer(fp);wr.writerow(['class','source_group','origin','split']);wr.writerows((c,g,s,'test' if h else 'train') for _,c,g,s,h in rows)
print(json.dumps(report,indent=2),flush=True)
