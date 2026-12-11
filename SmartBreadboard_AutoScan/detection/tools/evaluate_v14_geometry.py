"""Visual development replay on attributed real board images, no electrical inference."""
from pathlib import Path
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from board_map import build
from autoscan import proposals
from PIL import Image,ImageDraw
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];source=ROOT/'research/v11_photos';rows=json.load(open(source/'manifest.json'));results=[]
sheet=Image.new('RGB',(1100,1600),'#ecf1f6');d=ImageDraw.Draw(sheet)
d.text((18,12),'V14 OBSERVED GRID — original photo (left) / traced grid (right)',fill='#102743')
# Four varied images, fully attributable to existing source manifest.
for j,name in enumerate(['board_05.jpg','board_08.jpg','board_10.jpg','board_11.jpg','board_18.jpg']):
 im=Image.open(source/name).convert('RGB');m=build(im)
 for i,view in enumerate([im,m.overlay(im)]):
  view=view.copy();view.thumbnail((530,280));sheet.paste(view,(12+i*545+(530-view.width)//2,55+j*305))
 d.text((18,38+j*305),f'{name} — {len(m.holes)} visible aperture candidates; {len(m.rails)} rail traces',fill='#102743')
sheet.save(ROOT/'research/V14_atlas_grid_examples.jpg',quality=92)
for r in rows:
 if r['category']!='board':continue
 im=Image.open(source/r['file']).convert('RGB');m=build(im)
 # Same images, same morphology settings; neural detector not scored by this.
 old,_=proposals(im);new,_=proposals(im,m.mask_for((0,0,*im.size))) if m.valid else (old,0)
 before=len(old);after=len([a for a in new if not m.board_only(a[1])])
 bodies=[(c,b) for c,b in r.get('annotations',[]) if c!='Other']
 result={'file':r['file'],'split':r['split'],'geometry':m.summary(),'morph_raw_before':before,'morph_raw_after':after,'annotated_component_boxes':len(bodies),'component_boxes_marked_board_only':sum(m.board_only(b) for _,b in bodies),'note':'Morphology proposals are duplicate candidates, not finished detection counts. Existing annotations can be partial.'}
 print(result,flush=True);results.append(result)
(ROOT/'research/V14_grid_replay.json').write_text(json.dumps(results,indent=2))
