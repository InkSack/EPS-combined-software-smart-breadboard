"""Real image replay; previous attributed manual BODY annotations, not detector output."""
import sys,json,time
from pathlib import Path
from PIL import Image
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from board_registration import Profile,register
from pin_mapping import Region,PinMapper,overlay,export_map
base=Path(__file__).resolve().parent; atlas=base.parent/'v11_photos'
manifest={a['file']:a for a in json.loads((atlas/'manifest.json').read_text())}
# Approximate visible lead tips read from board_03 original before mapping;
# not verified below the board, nor an independent hole-occupancy measurement.
tips={'C1':[[126,155],[338,159]],'C2':[[337,110],[540,112]],'C3':[[550,161],[738,161]],'C4':[[551,192],[560,439]],'C5':[[731,236],[735,444]]}
out=[]
for name,n in [('board_03.jpg',17),('board_18.jpg',30),('board_11.jpg',63),('board_15.jpg',63)]:
    photo=manifest[name]; im=Image.open(atlas/name).convert('RGB');t=time.time();reg=register(im,Profile(n))
    rec={'file':name,'license':photo['license'],'artist':photo['artist'],'url':photo['url'],'grid_valid':reg.valid,'seconds_grid':round(time.time()-t,2)}
    if reg.valid:
        # Research convention only: image-relative orientation; NOT confirmation of printed labels.
        reg.confirmed=True
        regions=[Region('C'+str(i+1),a,tuple(b),'Previously annotated body') for i,(a,b) in enumerate(photo['annotations'])]
        t=time.time();mapper=PinMapper(im,reg,regions);results=mapper.run()
        rec['seconds_pin']=round(time.time()-t,2);rec['components']=[{k:r.get(k) for k in ('id','label','status','proposed_sites','pin_evidence','reason')} for r in results]
        rec['numbering']='Research-only image-relative orientation; no actual numbering assertion'
        if name=='board_03.jpg':
            coords={s.id:np.array(s.xy) for s in mapper.sites}
            for r in rec['components']:
                tps=tips.get(r['id'])
                if tps:
                    nearest=[min(coords,key=lambda i:np.linalg.norm(coords[i]-p)) for p in tps]
                    r['approx_visible_tips_px']=tps;r['nearest_grid_to_approx_tips']=nearest
                    r['agrees_with_approx_tips']=set(nearest)==set(r['proposed_sites'])
        overlay(im,mapper.sites,results,show_all=True).save(base/('pins_'+name))
        (base/('map_'+name+'.json')).write_text(json.dumps(export_map(reg,results),indent=2))
    print(name,rec['grid_valid'],[(r['id'],r['status'],r['proposed_sites'],r.get('agrees_with_approx_tips')) for r in rec.get('components',[])],flush=True)
    out.append(rec)
(base/'real_pin_replay.json').write_text(json.dumps(out,indent=2))
