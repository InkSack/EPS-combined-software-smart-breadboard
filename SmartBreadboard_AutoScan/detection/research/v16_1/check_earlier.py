"""Optional snapshot regression using separate rendered sequences."""
import sys,json,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from realistic_scenes import scene
from pin_mapping import PinMapper
def main():
    out=[]
    for i in range(16):
        k=['axial','radial','triple','dip'][i%4];s=['normal','bent','clutter','lowcontrast'][i//4]
        im,g,r,t,v,ref=scene(27000+i,k,s,True)
        a=PinMapper(im,g,r).run()[0]
        q={'seed':27000+i,'kind':k,'stress':s,'truth':t[0],'single':a['proposed_sites'],'single_exact':set(a['proposed_sites'])==set(t[0])}
        try:
            b=PinMapper(im,g,r,reference=ref).run()[0]
            q.update(paired=b['proposed_sites'],paired_exact=set(b['proposed_sites'])==set(t[0]),paired_status=b['status'],alignment=b.get('earlier_snapshot'))
        except ValueError as e:q.update(rejected=str(e))
        out.append(q);print(q['seed'],q.get('single_exact'),q.get('paired_exact'),q.get('rejected'),flush=True)
    Path('research/v16_1/earlier_regression.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
