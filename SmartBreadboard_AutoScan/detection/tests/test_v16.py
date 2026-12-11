import unittest,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from research.v16.pin_benchmark import scene
from pin_mapping_v16_reference import Region,PinMapper,export_map,sites_from_registration,overlay

class V16Tests(unittest.TestCase):
    def test_unconfirmed_grid_refused(self):
        im,reg,regions,_=scene(3200);reg.confirmed=False
        with self.assertRaises(ValueError):PinMapper(im,reg,regions)
    def test_image_size_guard(self):
        im,reg,regions,_=scene(3200)
        with self.assertRaises(ValueError):PinMapper(im.resize((20,20)),reg,regions)
    def test_supported_layouts(self):
        for seed,kind in [(3200,'axial'),(3201,'radial'),(3202,'triple'),(3203,'dip')]:
            with self.subTest(kind=kind):
                im,reg,regions,truth=scene(seed,kind)
                mapper=PinMapper(im,reg,regions);r=mapper.run()[0]
                self.assertEqual(set(r['proposed_sites']),set(truth[0]))
                self.assertIn(r['status'],('Strong proposal','Review candidate'))
                self.assertEqual(set(p['site'] for p in r['pin_evidence']),set(truth[0]))
                self.assertEqual(overlay(im,mapper.sites,[r],show_all=True).size,im.size)
    def test_hidden_never_strong(self):
        for seed,kind in [(3244,'axial'),(3245,'radial'),(3246,'triple'),(3247,'dip')]:
            im,reg,regions,_=scene(seed,kind,'hidden');r=PinMapper(im,reg,regions).run()[0]
            self.assertNotEqual(r['status'],'Strong proposal')
            if kind in ('radial','triple'):
                self.assertTrue(r['geometry_options'])
                self.assertTrue(all('Geometry only' in x['reason'] for x in r['geometry_options']))
    def test_missing_dip_pin_is_estimated(self):
        im,reg,regions,truth=scene(6451,'dip','one_missing')
        r=PinMapper(im,reg,regions).run()[0]
        self.assertEqual(r['status'],'Review candidate')
        self.assertEqual(set(r['proposed_sites']),set(truth[0]))
        self.assertIn('geometry only',[x['basis'] for x in r['pin_evidence']])
    def test_unknown_manual(self):
        im,reg,regions,_=scene(3200)
        q=Region('C1','Unknown',regions[0].box)
        r=PinMapper(im,reg,[q]).run()[0]
        self.assertEqual(r['status'],'Unresolved');self.assertEqual(r['proposed_sites'],[])
        self.assertEqual(export_map(reg,[r])['schema'],'eps-v16-pin-proposals-1')
    def test_conflict_downgraded(self):
        im,reg,regions,_=scene(3200)
        m=PinMapper(im,reg,regions+[Region('C2',regions[0].label,regions[0].box)])
        results=m.run()
        self.assertFalse(all(x['status']=='Strong proposal' for x in results))
    def test_low_resolution_abstain(self):
        im,reg,regions,_=scene(3200)
        m=PinMapper(im,reg,regions);m.source_pitch=5
        self.assertEqual(m.run()[0]['status'],'Unresolved')
if __name__=='__main__':unittest.main()
