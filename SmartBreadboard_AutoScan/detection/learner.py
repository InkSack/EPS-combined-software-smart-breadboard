"""Local incremental nearest-neighbour learner; visual suggestions, not probabilities.
Only explicitly saved, confirmed tight body crops are used. Training, validation and
test groups are isolated; calibration is invalidated whenever training changes.
"""
import json, hashlib, uuid
from pathlib import Path
from PIL import Image,ImageOps
import numpy as np

CLASSES=['Resistor','Ceramic capacitor','Electrolytic capacitor','Film capacitor','LED','Diode','Inductor',
         'TO-92 package','TO-220 package','DIP IC','Tactile switch','DIP switch','Potentiometer',
         'Crystal','Resistor network','Header','Buzzer','Fuse','Jumper wire','Other / negative']
def _hist(a,bins,range):
    counts=np.histogram(a,bins=bins,range=range)[0].astype(float)
    return counts/max(1,counts.sum())
def feature(im):
    # Preserve aspect; central texture + colour and histogram of gradient orientations.
    # Rotational comparison occurs in feature_variants. Tight, consistent boxes needed.
    im=im.convert('RGB')
    ratio=np.log(max(im.width,im.height)/max(1,min(im.width,im.height)))
    x=np.asarray(im.resize((40,40),Image.Resampling.BILINEAR),dtype=float)/255
    hsv=np.asarray(im.resize((40,40)).convert('HSV'),dtype=float)/255
    g=x.mean(axis=2);dy,dx=np.gradient(g);mag=np.hypot(dx,dy)
    angle=(np.arctan2(dy,dx)+np.pi)%np.pi
    hog=[]
    for i in range(0,40,10):
        for j in range(0,40,10):
            v=np.histogram(angle[i:i+10,j:j+10],bins=8,range=(0,np.pi),weights=mag[i:i+10,j:j+10])[0]
            hog.extend(v/(np.linalg.norm(v)+.005))
    hog=np.array(hog)/4
    hue=hsv[:,:,0];sat=hsv[:,:,1];val=hsv[:,:,2]
    select=sat>.15
    col=np.concatenate([_hist(hue[select],12,(0,1)),_hist(sat,8,(0,1)),_hist(val,8,(0,1))])
    # Low-resolution relative grayscale pattern captures bands, rims, package shapes.
    tiny=np.asarray(im.convert('L').resize((8,8),Image.Resampling.BILINEAR),dtype=float)/255
    tiny=(tiny-tiny.mean()).flatten()/8
    return np.concatenate([hog*.65,col*.45,tiny*.5,[min(ratio,3)*.20]])
def variants(im):
    return np.stack([feature(im.rotate(a,expand=True,resample=Image.Resampling.BILINEAR)) for a in (0,90,180,270)])
class Library:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.index=self.root/'index.json';self.calfile=self.root/'calibration.json'
        self.records=json.loads(self.index.read_text(encoding='utf8')) if self.index.exists() else []
        self._cache={}
    def _write(self,path,data):
        t=path.with_suffix('.tmp');t.write_text(json.dumps(data,indent=2),encoding='utf8');t.replace(path)
    def add(self,im,label,group,split='train',note=''):
        if label not in CLASSES or not group.strip() or split not in ('train','val','test'):raise ValueError('Choose class, nonempty specimen/session group and split')
        group=group.strip()
        if any(r['group']==group and r['split']!=split for r in self.records):
            raise ValueError('This specimen/session group already belongs to a different split')
        if min(im.size)<10:raise ValueError('Select a bigger, clear component crop (at least 10 pixels per side)')
        # Hash decoded crop, reject exact duplicate across all splits.
        signature=hashlib.sha256(str(im.size).encode()+im.convert('RGB').tobytes()).hexdigest()
        if any(r.get('sha256')==signature for r in self.records):raise ValueError('This exact image crop already exists')
        name=uuid.uuid4().hex+'.png';im.convert('RGB').save(self.root/name)
        record={'file':name,'class':label,'group':group,'split':split,'note':note,'sha256':signature}
        self.records.append(record);self._write(self.index,self.records);return record
    def fingerprint(self):
        t=[r for r in self.records if r['split'] in ('train','val')]
        return hashlib.sha256(json.dumps(t,sort_keys=True).encode()).hexdigest()
    def vector(self,r):
        name=r['file']
        if name not in self._cache:
            with Image.open(self.root/name) as im:self._cache[name]=feature(im)
        return self._cache[name]
    def distances(self,im,exclude_group=None):
        q=variants(im);d={}
        for r in self.records:
            if r['split']!='train' or r['group']==exclude_group:continue
            v=self.vector(r);dist=float(np.linalg.norm(q-v[None,:],axis=1).min())
            label=r['class'];groups=d.setdefault(label,{})
            groups[r['group']]=min(dist,groups.get(r['group'],float('inf')))
        # Median of two nearest distinct specimens (single specimen only for exploratory suggestion).
        ranked=[]
        for label,grouped in d.items():
            vals=sorted(grouped.values());ranked.append((float(np.mean(vals[:2])),label,len(vals)))
        return sorted(ranked)
    def propose(self,im,exclude_group=None):
        rank=self.distances(im,exclude_group)
        if not rank:return {'label':None,'status':'No training examples. Select a body and teach a class.'}
        dist,label,ng=rank[0]
        margin=rank[1][0]-dist if len(rank)>1 else 0.0
        state='Unvalidated suggestion — confirm manually'
        accepted=False
        if self.calfile.exists():
            c=json.loads(self.calfile.read_text(encoding='utf8'))
            if c.get('fingerprint')==self.fingerprint() and c.get('thresholds'):
                t=c['thresholds']
                accepted=(ng>=3 and len(rank)>=2 and label!='Other / negative' and dist<=t['max_distance'] and margin>=t['min_margin'])
                state='Validated threshold passed — STILL confirm' if accepted else 'Uncertain — confirm manually'
        return {'label':label,'distance':dist,'margin':margin,'groups':ng,'accepted':accepted,'status':state,'alternatives':[(l,round(v,3)) for v,l,n in rank[:3]]}
    def predict_records(self,split):
        result=[]
        for r in self.records:
            if r['split']!=split:continue
            with Image.open(self.root/r['file']) as im:p=self.distances(im,exclude_group=r['group'])
            if p:
                dist,label,ng=p[0];gap=p[1][0]-dist if len(p)>1 else 0
                result.append({'truth':r['class'],'prediction':label,'distance':dist,'margin':gap,'groups':ng,'two_classes':len(p)>1,'group':r['group']})
            else:result.append({'truth':r['class'],'prediction':None,'distance':None,'margin':None,'groups':0,'two_classes':False,'group':r['group']})
        return result
def evaluate(rows,t):
    counts=dict(correct=0,wrong=0,rejected=0,positive=0)
    for r in rows:
        positive=r['truth']!='Other / negative';counts['positive']+=positive
        accept=t and r['prediction'] not in (None,'Other / negative') and r['two_classes'] and r['groups']>=3 and r['distance']<=t['max_distance'] and r['margin']>=t['min_margin']
        if not accept:counts['rejected']+=1
        elif r['truth']==r['prediction']:counts['correct']+=1
        else:counts['wrong']+=1
    c,w,n=counts['correct'],counts['wrong'],counts['positive']
    return {**counts,'examples':len(rows),'precision':c/max(1,c+w),'recall':c/max(1,n),'accepted':c+w}
def calibrate(lib):
    rows=lib.predict_records('val')
    if len(rows)<20 or len(set(r['group'] for r in rows))<5:
        raise ValueError('Need at least 20 validation crops across 5 distinct held-out groups')
    distances=sorted(set(r['distance'] for r in rows if r['distance'] is not None))
    margins=sorted(set(r['margin'] for r in rows if r['margin'] is not None and r['margin']>0))
    best=None
    def grid(vals):
        return [vals[i] for i in sorted(set(np.linspace(0,len(vals)-1,min(48,len(vals)),dtype=int)))] if vals else []
    for d in grid(distances):
        for m in grid(margins):
            t={'max_distance':d,'min_margin':m};ev=evaluate(rows,t)
            if ev['accepted']>=10 and ev['precision']>=.90:
                key=(ev['recall'],ev['precision'],-d,m)
                if best is None or key>best[0]:best=(key,t,ev)
    data={'fingerprint':lib.fingerprint(),'thresholds':best[1] if best else None,'validation':best[2] if best else evaluate(rows,None),'note':'Exploratory crop validation only; not whole-scene detection or a calibrated probability. Independent test required.'}
    lib._write(lib.calfile,data);return data
