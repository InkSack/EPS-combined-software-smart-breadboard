"""Retrieve openly licensed reference photos for manual annotation, not automatic labels."""
import urllib.request as rq,urllib.parse as up,json,concurrent.futures as cf,re,io,time,html
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[1]; out=R.parent/'v14_source';out.mkdir(exist_ok=True)
terms={'Diode':['1N4007 diode','1N4148 diode','Zener diode photograph','Schottky diode axial','rectifier diode DO-201','germanium diode glass'],'Fuse':['glass cartridge fuse','axial lead fuse','pico fuse','ceramic fuse cartridge','radial fuse electronic'],'LED':['5 mm light emitting diode','3 mm LED electronic','through hole LED clear','light emitting diode red green blue','infrared LED component'],'Ceramic capacitor':['ceramic disc capacitor','ceramic capacitor radial','multilayer ceramic leaded capacitor'],'Film capacitor':['film capacitor polyester','polypropylene capacitor radial','tantalum bead capacitor'],'Electrolytic capacitor':['radial electrolytic capacitor','aluminum electrolytic capacitor component'],'Inductor':['axial inductor component','radial inductor coil','toroidal inductor','choke coil electronic component'],'Thermistor':['thermistor NTC component','axial thermistor','disc thermistor'],'Photoresistor':['photoresistor component','cadmium sulfide photoresistor'],'DIP integrated circuit':['DIP integrated circuit chip','dual in line IC chip'],'Transistor / TO-92':['TO-92 transistor','2N2222 transistor'],'TO-220 semiconductor':['TO-220 transistor MOSFET','TO-220 voltage regulator'],'Push button':['tactile switch electronic component','tact switch'],'Crystal / resonator':['quartz crystal HC-49','ceramic resonator component'],'Resistor network':['SIP resistor array','resistor network SIP'],'Pin header':['pin header electronic component'],'DIP switch':['DIP switch component'],'Potentiometer':['trimmer potentiometer','rotary potentiometer component'],'Bridge rectifier':['bridge rectifier component'],'Buzzer':['piezo buzzer component'],'IC socket':['DIP IC socket'],'7-segment display':['seven segment display component'],'Rocker switch':['rocker switch component'],'Resistor':['axial carbon film resistor','metal film resistor axial']}
old=set()
for p in R.glob('research/**/*.json'):
 if p.name not in {'manifest.json','V12_targeted_sources.json','additional_researched_image_sources.json','atlas_photo_manifest.json','atlas_photo_manifest.json'}:continue
 try:
  for row in json.load(open(p)):
   if isinstance(row,dict):
    for k in ['title','url','source','original']:
     if k in row and isinstance(row[k],str):old.add(up.unquote(row[k]).lower().replace('_',' '))
 except Exception:pass
def read(u):
 with rq.urlopen(rq.Request(u,headers={'User-Agent':'EPSBreadboardStudentResearch/1.0 (Open educational component identification)' }),timeout=20) as f:return f.read()
def query(t):
 c,q=t; params={'action':'query','generator':'search','gsrsearch':q+' filetype:bitmap','gsrnamespace':6,'gsrlimit':12,'prop':'imageinfo','iiprop':'url|extmetadata','iiurlwidth':500,'format':'json'}
 try:
  found=json.loads(read('https://commons.wikimedia.org/w/api.php?'+up.urlencode(params))).get('query',{}).get('pages',{}).values()
  result=[]
  for page in found:
   title=page['title']; inf=page['imageinfo'][0]; meta=inf['extmetadata']; license=meta.get('LicenseShortName',{}).get('value','')
   if not title.lower().endswith(('.jpg','.jpeg','.png')) or title.lower().replace('_',' ') in old or not (license.startswith(('CC BY','CC0','Public domain'))):continue
   if any(word in title.lower() for word in ['diagram','schematic','symbol','circuit diagram','cross section','drawing','simulation','wikipedia','plot','datasheet','dimensions']):continue
   result.append(dict(hint=c,title=title,url=inf['descriptionurl'],download=inf.get('thumburl',inf['url']),original=inf['url'],author=html.unescape(re.sub('<[^>]*>','',meta.get('Artist',{}).get('value','Unknown'))),license=license,license_url=meta.get('LicenseUrl',{}).get('value','')))
  return result
 except Exception as e:print('Query failed',q,repr(e),flush=True);return []
with cf.ThreadPoolExecutor(6) as pool: rr=list(pool.map(query,[(c,q) for c,qs in terms.items() for q in qs]))
d={}
for rs in rr:
 for x in rs:d.setdefault(x['title'],x)
rows=list(d.values());print('Eligible titles',len(rows),flush=True)
# bounded queue; exclude already sourced photos via page titles above
def dl(a):
 i,r=a
 try:
  im=Image.open(io.BytesIO(read(r['download']))).convert('RGB');im.thumbnail((600,600))
  if min(im.size)<60:return None
  r['file']=f'{i:04}.jpg';im.save(out/r['file'],quality=91);return r
 except Exception as e:return None
with cf.ThreadPoolExecutor(7) as pool:
 result=[]
 for j,r in enumerate(pool.map(dl,enumerate(rows))):
  if r:result.append(r)
  if j%30==0:print('Downloaded',j,len(result),flush=True)
  if j%20==0:(out/'manifest.json').write_text(json.dumps(result,indent=2))
(out/'manifest.json').write_text(json.dumps(result,indent=2));print('Done',len(result),flush=True)
