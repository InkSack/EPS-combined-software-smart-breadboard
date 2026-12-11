"""V15 geometry tests independent of third-party model runtime."""
import sys,unittest,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from board_registration import *
from research.v15.benchmark import render,error
from lens_calibration import correct

class TestV15(unittest.TestCase):
    def test_profiles_counts_and_gap(self):
        for n in (17,30,63):
            p=Profile(n);self.assertEqual(len(p.points),n*10);self.assertEqual(p.rows[5]-p.rows[4],3);self.assertEqual(p.label(n*10-1),f'J{n}')
    def test_estimated_grid_and_numbering(self):
        im,p,H=render(7124,30,'heavy');r=register(im,p);self.assertTrue(r.valid);self.assertLess(error(r,H)[1],.35)
        data=r.export();self.assertEqual(len(data['holes']),300);self.assertFalse(data['numbering_confirmed']);self.assertTrue(all(x['id'] is None for x in data['holes']))
        self.assertTrue(any(x['status']=='estimated_unobserved' for x in data['holes']))
        self.assertTrue(all(x['candidate_xy'] is None for x in data['holes'] if x['status']=='estimated_unobserved'))
        before=np.array(data['holes'][0]['image_xy']);r.confirmed=True;r.flipped(x=True);self.assertFalse(r.confirmed);self.assertGreater(np.linalg.norm(before-r.export()['holes'][0]['image_xy']),10)
        r.confirmed=True;self.assertEqual(r.export()['holes'][0]['id'],'A1')
    def test_long_projective(self):
        im,p,H=render(19022,63);r=register(im,p);self.assertTrue(r.valid);self.assertLess(error(r,H)[1],.35)
    def test_named_interior_anchors(self):
        im,p,H=render(19001,30);labels=['B3','A28','I29','J2'];m={p.label(i):uv for i,uv in enumerate(p.points)};a=project(H,[m[k] for k in labels])
        r=from_named_anchors(im,p,labels,a);self.assertTrue(r.valid);self.assertTrue(r.confirmed)
        self.assertLess(np.max(np.linalg.norm(project(r.H,p.points)-project(H,p.points),axis=1)),5)
        with self.assertRaises(ValueError):from_named_anchors(im,p,['A1','A2','A3','A4'],a)
    def test_no_grid_random(self):
        im,p,_=render(19008,30,'background');r=register(im,p);self.assertFalse(r.valid);self.assertEqual(r.export()['holes'],[])
    def test_no_gap(self):
        im,p,_=render(28035,63,'regular');r=register(im,p);self.assertFalse(r.valid)
    def test_cropped(self):
        im,p,_=render(19007,17,'cropped');self.assertFalse(register(im,p).valid)
    def test_lens_identity_and_size_guard(self):
        im=Image.new('RGB',(120,80),'white');c={'schema':'eps-v15-lens-1','image_size':[120,80],'camera_matrix':[[100,0,60],[0,100,40],[0,0,1]],'distortion':[[0,0,0,0,0]]}
        self.assertEqual(correct(im,c).size,im.size)
        with self.assertRaises(ValueError):correct(im.resize((100,100)),c)
    def test_aruco_roundtrip(self):
        from marker_calibration import detect,learn,register_markers
        im,p,H=render(19001,30);margin=150;canvas=Image.new('RGB',(im.width+2*margin,im.height+2*margin),'white');canvas.paste(im,(margin,margin))
        dct=cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        for k,(x,y) in enumerate([(25,25),(canvas.width-105,25),(canvas.width-105,canvas.height-105),(25,canvas.height-105)]):
            a=cv2.aruco.generateImageMarker(dct,10+k,80) if hasattr(cv2.aruco,'generateImageMarker') else cv2.aruco.drawMarker(dct,10+k,80)
            canvas.paste(Image.fromarray(a),(x,y))
        H=np.array([[1,0,margin],[0,1,margin],[0,0,1]])@H
        r=from_anchors(canvas,p,project(H,p.corners));self.assertTrue(r.valid);self.assertEqual(len(detect(canvas)),4);cal=learn(canvas,r);rr=register_markers(canvas,p,cal);self.assertTrue(rr.valid);self.assertTrue(rr.confirmed);self.assertLess(error(rr,H)[1],.35)
    def test_component_filter_unchanged(self):
        from board_map import build
        im=Image.open(Path(__file__).resolve().parents[1]/'research/v11_photos/board_03.jpg');m=build(im);prior=m.mask.copy();r=register(im,Profile(17),m.holes);r.export()
        np.testing.assert_array_equal(m.mask,prior);self.assertTrue(r.valid)
if __name__=='__main__':unittest.main()
