import json,sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
import numpy as np
from board_map import build,Reference
from autoscan import proposals
class TestV13(unittest.TestCase):
    @staticmethod
    def board():
        im=Image.new('RGB',(670,390),'#e7e3db');d=ImageDraw.Draw(im)
        for y in [55,75,130,150,170,190,210,250,270,290,310,330,365]:
            for x in range(35,640,20):
                d.rectangle((x-3,y-3,x+3,y+3),fill='#494541')
        d.line((20,34,650,34),fill='#b84343',width=2)
        d.line((20,94,650,94),fill='#315b9d',width=2)
        return im
    def test_observed_grid_and_body(self):
        base=self.board();m=build(base)
        self.assertTrue(m.valid);self.assertGreater(len(m.holes),250)
        self.assertTrue(m.board_only((29,124,42,137)))
        im=base.copy();d=ImageDraw.Draw(im);b=(218,160,297,193);d.rounded_rectangle(b,radius=7,fill='#171717');d.line((210,178,305,178),fill='#1f1f1f',width=4)
        m2=build(im,Reference(base,m))
        self.assertTrue(m2.valid);self.assertFalse(m2.board_only(b))
        self.assertLess(m2.mask_for(b).mean(),.08)
        self.assertTrue(m2.reference.startswith('Reference geometrically'),m2.reference)
        # No model input mutation or drawn traces on raw image.
        original=im.tobytes();m2.overlay(im);self.assertEqual(im.tobytes(),original)
        json.dumps(m2.export())
    def test_plain_background_fallback(self):
        self.assertFalse(build(Image.new('RGB',(300,250),'white')).valid)
    def test_reference_aspect_rejection(self):
        im=self.board();m=build(im);other=im.resize((820,390));mm=build(other,Reference(im,m))
        self.assertIn('Reference',mm.reference)
        self.assertFalse(mm.reference.startswith('Reference geometrically'))
    def test_head_shapes(self):
        f=np.load(Path(__file__).resolve().parents[1]/'models/ensemble_v13.npz')
        self.assertEqual(f['weights'].shape,(25,768));self.assertTrue(np.isfinite(f['weights']).all())
    def test_roi_mask_shape(self):
        m=build(self.board());self.assertEqual(m.mask_for((10,30,100,180)).shape,(150,90))
if __name__=='__main__':unittest.main()
