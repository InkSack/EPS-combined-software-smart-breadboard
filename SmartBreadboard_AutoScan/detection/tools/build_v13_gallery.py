import json,html
from pathlib import Path
from PIL import Image,ImageDraw
from collections import Counter
root=Path(__file__).resolve().parents[1]/'research'
rows=[]
for folder in ('V13_photo_library','V13_targeted_library'):
 for r in json.loads((root/folder/'manifest.json').read_text()):
  rows.append((folder,r))
cards=[]
for folder,r in rows:
 e=html.escape;href=e(r['url'],quote=True);src=e(folder+'/'+r['crop'],quote=True)
 cards.append(f'<article><img src="{src}" loading="lazy"><h3>{e(r["class_name"])}</h3><small>{e(r["split"])}</small><p><a href="{href}">{e(r["title"])}</a><br>{e(r["author"] or "See original source")}; <a href="{e(r["license_url"] or r["url"],quote=True)}">{e(r["license"])}</a>. Cropped/resized.</p></article>')
(root/'V13_PHOTO_LIBRARY.html').write_text('<!doctype html><html><meta charset="utf-8"><title>EPS V13 | Additional Photo Library</title><style>body{font-family:Segoe UI,Arial;background:#ecf1f6;margin:32px;color:#193046}main{display:grid;grid-template-columns:repeat(auto-fill,minmax(210px,1fr));gap:12px}article{background:white;border:1px solid #ced8df;border-radius:8px;padding:12px;overflow:hidden}img{width:100%;height:160px;object-fit:contain;background:#f4f5f6}h3{margin:6px 0;font-size:16px}p{font-size:12px;word-wrap:break-word}small{color:#436783}a{color:#15659d}</style><h1>EPS Smart Breadboard — V13 real photo library</h1><p>'+str(len(rows))+' selected component crops. Independent source photos and grouped test splits; not all are unique physical specimens. See individual source and licence for each cropped reproduction.</p><p><a href="V12_photo_library/PHOTO_LIBRARY.html">Open V12 photo library (985 earlier crops)</a></p><main>'+''.join(cards)+'</main></html>')
sheet=Image.new('RGB',(1100,((len(rows)+7)//8)*136+35),'#ecf1f6');d=ImageDraw.Draw(sheet);d.text((12,10),'V13 NEW REAL-PHOTO CROPS — see V13_PHOTO_LIBRARY.html for attribution and splits',fill='#173653')
for i,(folder,r) in enumerate(rows):
 im=Image.open(root/folder/r['crop']).convert('RGB');im.thumbnail((130,108));x=i%8*137;y=i//8*136+35;sheet.paste(im,(x+(137-im.width)//2,y));d.text((x+3,y+111),r['class_name'][:22],fill='#173653')
sheet.save(root/'V13_atlas_new_photos.jpg',quality=92)
print(len(rows),Counter(r['class_name'] for _,r in rows))
