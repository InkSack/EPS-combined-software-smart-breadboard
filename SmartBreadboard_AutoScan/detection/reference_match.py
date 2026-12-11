"""Experimental similarity search across previous attributed photo crops.
Not training evidence for the XIAO camera. Kept separate from the local learner."""
from pathlib import Path
import json
import numpy as np
from PIL import Image
from learner import feature,variants
ROOT=Path(__file__).parent/'reference'/'sprites'
def corpus():
    rows=[]
    for r in json.loads((ROOT/'manifest.json').read_text()):
        with Image.open(ROOT/r['file']) as src:
            im=Image.new('RGB',src.size,(230,230,230));im.paste(src,mask=src.convert('RGBA').getchannel('A'))
        rows.append((r,im,feature(im)))
    return rows
def search(im,rows,exclude=None,limit=3):
    q=variants(im)
    ranked=[]
    for r,photo,v in rows:
        if r['original_file']==exclude:continue
        ranked.append((float(np.linalg.norm(q-v[None,:],axis=1).min()),r,photo))
    return sorted(ranked,key=lambda x:x[0])[:limit]
def benchmark():
    data=corpus();correct=0;counts={}
    for r,im,_ in data:
        result=search(im,data,r['original_file'],1)
        if not result:continue
        cl=r['cl'];pred=result[0][1]['cl'];correct+=cl==pred
        n=counts.setdefault(cl,[0,0]);n[0]+=cl==pred;n[1]+=1
    return {'correct':correct,'total':len(data),'top1':correct/max(len(data),1),'per_family':counts,'note':'Leave-original-photo-out among tiny approximate body crops from prior atlas. Not real XIAO or breadboard detection performance.'}
if __name__=='__main__':print(json.dumps(benchmark(),indent=2))
