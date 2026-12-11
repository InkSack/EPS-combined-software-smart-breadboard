import unittest,sys,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image
from pin_mapping import PinMapper, Region, export_map, overlay, Site
from lead_trace import FEATURES
from pin_assignment import resolve_collisions
from research.v16.pin_benchmark import scene
from research.v16_1.realistic_scenes import scene as realistic

class V161Tests(unittest.TestCase):
    def test_trained_weights(self):
        j=json.loads((ROOT/'models/pin_rank_v16_1.json').read_text())
        self.assertEqual(j['features'],list(FEATURES))
        self.assertGreater(j['count'],20000)
        self.assertGreater(j['positive'],600)
        self.assertTrue(np.all(np.isfinite(j['coef'])))
    def test_basic_layouts(self):
        for i,k in enumerate(['axial','radial','triple','dip']):
            im,reg,r,t=scene(3200+i,k);m=PinMapper(im,reg,r);out=m.run()[0]
            self.assertIsNotNone(m.tracer.model)
            self.assertEqual(set(out['proposed_sites']),set(t[0]),k)
            self.assertEqual(overlay(im,m.sites,[out],show_all=True).size,im.size)
            json.dumps(export_map(reg,[out]))
    def test_path_evidence_and_real_pixel_pass(self):
        im,reg,r,t=scene(3200,'axial')
        im=im.resize((im.width*2,im.height*2));reg.size=im.size
        reg.H=np.diag([2.,2.,1.])@reg.H;reg.candidates=reg.candidates*2
        r=[Region('C1','Resistor',tuple(x*2 for x in r[0].box))]
        m=PinMapper(im,reg,r);out=m.run()[0]
        self.assertEqual(set(out['proposed_sites']),set(t[0]))
        leads=out['options'][0]['leads']
        self.assertTrue(any('source_detail_support' in e for e in leads))
        for e in leads:self.assertEqual(len(e['path']),len(e['path_support']))
    def test_negative_hidden(self):
        for i,k in enumerate(['axial','radial','triple','dip']):
            im,reg,r,t,v=realistic(18400+i,k,'hidden')
            out=PinMapper(im,reg,r).run()[0]
            self.assertNotEqual(out['status'],'Strong proposal')
    def test_earlier_frame_and_alignment(self):
        im,reg,r,t,v,ref=realistic(24000,'axial','normal',True)
        m=PinMapper(im,reg,r,reference=ref)
        self.assertGreater(m.earlier.info['alignment_correlation'],.9)
        vals=[float(m.earlier.scores[i]) for i,s in enumerate(m.sites) if s.id in t[0]]
        self.assertGreater(min(vals),0)
        self.assertLess(float(np.median(m.earlier.scores)),.1)
        with self.assertRaises(ValueError):PinMapper(im,reg,r,reference=Image.new('RGB',im.size,'white'))
        with self.assertRaises(ValueError):PinMapper(im,reg,r,reference=ref.resize((100,100)))
    def test_joint_allocation(self):
        def opt(ids,score):
            return {'sites':ids,'score':score,'leads':[{'site':k,'score':.9,'support':1.} for k in ids]}
        r=[{'id':'C1','status':'Strong proposal','rank_score':.9,'proposed_sites':['A1','A2'],'options':[opt(['A1','A2'],.9)]},
           {'id':'C2','status':'Review candidate','rank_score':.82,'proposed_sites':['A2','A3'],'options':[opt(['A2','A3'],.82),opt(['A3','A4'],.78),opt(['A3','A5'],.74)]},
           {'id':'C3','status':'Strong proposal','rank_score':.9,'proposed_sites':['A4','A6'],'options':[opt(['A4','A6'],.9)]}]
        sites=[Site('A'+str(i),(i,0),(i,0),'observed') for i in range(1,7)]
        q=resolve_collisions(r,sites)
        allids=[i for r in q for i in r['proposed_sites']]
        self.assertEqual(len(set(allids)),len(allids))
        self.assertEqual(q[1]['proposed_sites'],['A3','A5'])
        self.assertEqual(q[1]['status'],'Review candidate')
    def test_not_a_probability(self):
        im,reg,r,t=scene(3200);m=PinMapper(im,reg,r);out=m.run()
        self.assertIn('No polarity',export_map(reg,out)['warning'])
        self.assertFalse('electrical_verified' in out[0])
if __name__=='__main__':unittest.main()
