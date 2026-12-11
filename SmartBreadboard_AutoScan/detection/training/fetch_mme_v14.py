"""Select novel source frames from published MMEWaste RGB/label ZIP ranges.
The source archive is CC BY 4.0, Ma and Jiang, DOI 10.5281/zenodo.17239217.
Manually review proposed crops; broad source labels are not always visual families.
"""
import zipfile,urllib.request as rq,random,collections,concurrent.futures as cf,csv,json,struct,io,re
from pathlib import Path
from PIL import Image
R=Path(__file__).resolve().parents[1];base=R.parent;z=zipfile.ZipFile(base/'mme_sparse.zip')
out=base/'v14_mme';out.mkdir(exist_ok=True)
url='https://zenodo.org/api/records/17239217/files/MMEWaste.zip/content'
old=[r.get('original_filename','') for r in csv.DictReader(open(R/'research/V12_photo_library/source_manifest.csv')) if 'MME' in r['source']]
old+= [r.get('original_filename','') for r in csv.DictReader(open(R/'research/V12_photo_library/specialist_source_manifest.csv')) if 'MME' in r.get('source','')]
known={re.sub(r'[^0-9]','',s) for s in old}
labels=[]
for i in z.infolist():
 if '/03-labels/01-Low dimness/' not in i.filename or i.is_dir():continue
 n=i.filename.split('/')[-1].replace('.txt','')
 if re.sub(r'[^0-9]','',n) in known:continue
 rows=[list(map(float,l.split())) for l in z.read(i).decode().splitlines() if l.strip()]
 labels.append((n,rows))
random.Random(1404).shuffle(labels)
# Choose diverse capture ranges, emphasize diode, capacitor, inductor, semiconductor.
groups=collections.Counter();selected=[]
for n,rr in sorted(labels,key=lambda t:sum(x[0] in (0,1,2,4,5,6) for x in t[1]),reverse=True):
 key=re.sub(r'[^0-9]','',n)[:2]
 if groups[key]>=3 or len(selected)>=34:continue
 groups[key]+=1; selected.append((n,rr))
print('Selected',len(selected),flush=True)
def get(t):
 n,rows=t;name='MMEWaste/01-rgb-images/01-Low dimness/'+n+'.jpg';i=z.getinfo(name)
 try:
  a=i.header_offset;b=a+i.compress_size+1023
  with rq.urlopen(rq.Request(url,headers={'Range':f'bytes={a}-{b}','User-Agent':'EPSBreadboardResearch/1.0'}),timeout=30) as f:
   if f.status!=206 or not f.headers.get('Content-Range','').startswith(f'bytes {a}-'):return []
   bb=f.read()
  namelen,extralen=struct.unpack_from('<HH',bb,26);data=bb[30+namelen+extralen:30+namelen+extralen+i.compress_size]
  if i.compress_type==8:
   import zlib
   data=zlib.decompress(data,-15)
  import zlib
  if zlib.crc32(data)&0xffffffff!=i.CRC:return []
  im=Image.open(io.BytesIO(data)).convert('RGB');w,h=im.size;result=[]
  # exclude tiny/huge or overlapping difficult annotations by manual contact sheet later
  for j,(c,x,y,ww,hh) in enumerate(rows):
   if int(c) not in (0,1,2,4,5,6,7):continue
   box=(max(0,round((x-ww/2)*w)),max(0,round((y-hh/2)*h)),min(w,round((x+ww/2)*w)),min(h,round((y+hh/2)*h)))
   if min(box[2]-box[0],box[3]-box[1])<25:continue
   cr=im.crop(box);cr.thumbnail((320,320));file=f'{re.sub(r"[^0-9]","",n)}_{j:02}_{int(c)}.jpg';cr.save(out/file,quality=92)
   result.append(dict(file=file,source_frame=name,box=list(box),source_class=int(c),group='MME-'+re.sub(r'[^0-9]','',n)[:2],license='CC BY 4.0',source='https://doi.org/10.5281/zenodo.17239217',author='Wanqi Ma and Yu Jiang'))
  return result
 except Exception as e:print(n,str(e),flush=True);return []
result=[]
with cf.ThreadPoolExecutor(3) as pool:
 for j,rs in enumerate(pool.map(get,selected)):
  result.extend(rs);print(j,len(result),flush=True);(out/'manifest.json').write_text(json.dumps(result,indent=2))
