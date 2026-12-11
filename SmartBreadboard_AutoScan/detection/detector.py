"""Read-only, local inference against a V7/V7.1 learned library.
No training, labeling, calibration or automatic disk writes at inference time.
Candidate regions come from registered empty-board frame differencing.
"""
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
import hashlib
import json
import math
import numpy as np
from PIL import Image
from learner import CLASSES, feature, variants
from vision import detect_changes

NEGATIVE='Other / negative'

class InferenceModel:
    """Load the stored examples once, freeze vectors/thresholds for the session."""
    def __init__(self,folder):
        folder=Path(folder)
        index=folder/'index.json'
        if not index.is_file():
            raise ValueError('Select the local_library folder containing index.json and labelled PNG crops.')
        records=json.loads(index.read_text(encoding='utf-8'))
        if not isinstance(records,list):raise ValueError('Invalid library index.')
        train=[];vectors=[];groups={}
        for r in records:
            if not isinstance(r,dict) or r.get('class') not in CLASSES or r.get('split') not in ('train','val','test') or not isinstance(r.get('group'),str) or not r['group'].strip():
                raise ValueError('Invalid library record.')
            if r['group'] in groups and groups[r['group']]!=r['split']:
                raise ValueError('The same specimen group appears in different data splits.')
            groups[r['group']]=r['split']
            if r['split']!='train':continue
            path=r.get('file','')
            if not isinstance(path,str) or not path or Path(path).name!=path or not path.lower().endswith('.png'):
                raise ValueError('Invalid training crop filename.')
            photo=folder/path
            if not photo.is_file():raise ValueError(f'Missing training crop: {path}. Copy the whole local_library folder.')
            with Image.open(photo) as im:
                if min(im.size)<10 or im.width*im.height>30_000_000:raise ValueError(f'Invalid crop dimensions: {path}')
                im=im.convert('RGB')
                if r.get('sha256'):
                    digest=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
                    if digest!=r['sha256']:raise ValueError(f'Training crop differs from its index: {path}')
                vectors.append(feature(im))
            train.append(r)
        if not train:raise ValueError('No training examples in this folder. Use an existing learned library.')
        self.folder=folder
        self.train=train;self.vectors=np.stack(vectors)
        self.counts=Counter(r['class'] for r in train)
        self.thresholds=None;self.calibration_status='Uncalibrated — nearest matches only'
        self.validation=None
        fingerprint=hashlib.sha256(json.dumps([r for r in records if r['split'] in ('train','val')],sort_keys=True).encode()).hexdigest()
        calfile=folder/'calibration.json'
        if calfile.is_file():
            cal=json.loads(calfile.read_text(encoding='utf8'))
            if cal.get('fingerprint')!=fingerprint:self.calibration_status='Calibration out of date — nearest matches only'
            else:
                t=cal.get('thresholds')
                if t is None:self.calibration_status='No passing calibration — nearest matches only'
                elif isinstance(t,dict) and all(type(t.get(k)) in (int,float) and math.isfinite(t[k]) and t[k]>=0 for k in ('max_distance','min_margin')):
                    self.thresholds={k:float(t[k]) for k in ('max_distance','min_margin')}
                    self.validation=cal.get('validation')
                    self.calibration_status='Crop calibration loaded — verify scene labels'
                else:raise ValueError('Invalid calibration thresholds in model folder.')
        self.group_counts={label:len({r['group'] for r in train if r['class']==label}) for label in self.counts}

    def predict(self,crop):
        q=variants(crop)
        d=np.linalg.norm(q[:,None,:]-self.vectors[None,:,:],axis=2).min(axis=0)
        by_class={}
        for r,dist in zip(self.train,d):
            by_group=by_class.setdefault(r['class'],{})
            by_group[r['group']]=min(float(dist),by_group.get(r['group'],float('inf')))
        rank=sorted((float(np.mean(sorted(g.values())[:2])),label,len(g)) for label,g in by_class.items())
        dist,label,ng=rank[0]
        gap=rank[1][0]-dist if len(rank)>1 else 0.
        accepted=(self.thresholds is not None and len(rank)>=2 and ng>=3 and label!=NEGATIVE
                  and dist<=self.thresholds['max_distance'] and gap>=self.thresholds['min_margin'])
        if label==NEGATIVE:state='Other / negative'
        elif accepted:state='Threshold passed'
        elif self.thresholds is None:state='Unvalidated match'
        else:state='Uncertain'
        return Prediction(label if accepted else None,label,state,dist,gap,ng)

@dataclass(frozen=True)
class Prediction:
    label: str | None
    candidate: str | None
    state: str
    distance: float | None = None
    margin: float | None = None
    groups: int = 0
    score: float | None = None

class ReferenceStarter:
    """Archived photographic atlas, explicitly NOT calibrated component detections."""
    def __init__(self):
        from reference_match import corpus
        self.rows=corpus()
        self.vectors=np.stack([v for _,_,v in self.rows])
        self.counts=Counter(r['cl'] for r,_,_ in self.rows)
    def predict(self,crop):
        q=variants(crop)
        d=np.linalg.norm(q[:,None,:]-self.vectors[None,:,:],axis=2).min(axis=0)
        by_class={}
        for (r,_,_),dist in zip(self.rows,d):
            label=r['cl'];by_class[label]=min(by_class.get(label,float('inf')),float(dist))
        rank=sorted((dist,label) for label,dist in by_class.items())
        dist,label=rank[0];gap=rank[1][0]-dist if len(rank)>1 else 0.
        groups=len({r['original_file'] for r,_,_ in self.rows if r['cl']==label})
        return Prediction(None,label,'Reference only',dist,gap,groups)

@dataclass(frozen=True)
class Detection:
    box: tuple
    prediction: Prediction
    wire_tips: tuple = ()

def scan(before,after,model=None,roi=None):
    """Automatic proposal + inference; no person selects each component."""
    batch=hasattr(model,'classify_regions')
    boxes,info=detect_changes(before,after,roi,body_first=batch)
    if batch:
        usable=[b for b in boxes if min(b[2]-b[0],b[3]-b[1])>=10]
        found=[Detection(b,p) for b,p in zip(usable,getattr(model,"classify_board_regions",model.classify_regions)(after,usable))]
        return found,info
    found=[]
    for b in boxes:
        crop=after.crop(b)
        if model is None:pred=Prediction(None,None,'No learned model')
        elif min(crop.size)<10:pred=Prediction(None,None,'Region too small')
        else:pred=model.predict(crop)
        found.append(Detection(b,pred))
    return found,info
