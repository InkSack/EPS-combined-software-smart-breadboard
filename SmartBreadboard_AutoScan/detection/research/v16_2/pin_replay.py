"""Independent synthetic regression plus the real phone development case."""
import json,sys,time
from pathlib import Path
R=Path(__file__).resolve().parents[2];sys.path[:0]=[str(R),str(R/'research/v16_1')]
from realistic_scenes import scene
from pin_mapping import PinMapper,Region,overlay
from registered_scan import register_board
from scene_rank_v162 import SceneRanker
from PIL import Image
out=[];base=R/'research/v16_2';old=json.load(open(R/'models/pin_rank_v16_1.json'))
for k in range(16):
 seed=31550+k;kind=['axial','radial','triple','dip'][k%4];stress=['normal','bent','clutter','hidden'][k//4]
 im,r,rs,truth,visible=scene(seed,kind,stress)
 m=PinMapper(im,r,rs);new=m.run()[0];m.tracer.model=old;prev=m.run()[0]
 def stats(a):
  return {'status':a['status'],'complete_correct':set(a['proposed_sites'])==set(truth[0]),'matched_sites':len(set(a['proposed_sites'])&set(truth[0])),'proposed':a['proposed_sites']}
 row={'seed':seed,'kind':kind,'stress':stress,'truth':truth[0],'new':stats(new),'old_ranker':stats(prev)};out.append(row);print(seed,kind,stress,row['new'],flush=True)
json.dump(out,open(base/'pin_synthetic_replay.json','w'),indent=2)
im=Image.open(base/'phone_development.jpeg').convert('RGB');r=register_board(im).reg
ds,_=SceneRanker().scan(im,r)
# Research convention: orientation IDs provisional, not a claim of verified numbering.
r.confirmed=True
rs=[Region(f'C{i+1}',d.prediction.label or 'Unknown',d.box,'Automatic development replay') for i,d in enumerate(ds)]
m=PinMapper(im,r,rs);res=m.run()
for v in res:print(v['id'],v['label'],v['status'],v['proposed_sites'],flush=True)
json.dump(res,open(base/'phone_pin_provisional.json','w'),indent=2)
overlay(im,m.sites,res,show_all=True).save(base/'phone_pin_provisional.jpg')
