import unittest,json,tempfile
from pathlib import Path
from PIL import Image
from scene_rank_v162 import SceneRanker
from registered_scan import scan,RegisteredBoard
from context_memory import ContextMemory
from board_registration import Profile,corroborate
from scene import overlap
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
class V162(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.m=SceneRanker()
  cls.im=Image.open(ROOT/'research/v16_2/phone_development.jpeg').convert('RGB')
  cls.result,cls.board=scan(cls.im,cls.m)
 def test_phone_grid_alias(self):
  self.assertIsInstance(self.board,RegisteredBoard)
  self.assertEqual(self.board.reg.profile.columns,63)
  self.assertGreaterEqual(len(self.board.holes),550)
  self.assertEqual(len(self.board.rails),4)
  self.assertFalse(self.board.reg.confirmed)
  self.assertTrue(all(z['id'] is None for z in self.board.export()['holes']))
 def test_phone_body_replay(self):
  ds,_=self.result
  self.assertEqual(len(ds),7)
  ann=json.loads((ROOT/'research/v16_2/phone_development.json').read_text())
  for label,bb in ann:
   x=max(ds,key=lambda z:overlap(z.box,bb)[0])
   self.assertGreaterEqual(overlap(x.box,bb)[0],.30)
   self.assertEqual(x.prediction.label,None if label=='Unspecified dipped component' else label)
 def test_empty_board(self):
  im=Image.open(ROOT/'research/v11_photos/board_04.jpg').convert('RGB')
  result,b=scan(im,self.m)
  self.assertIsInstance(b,RegisteredBoard);self.assertEqual(result[0],[])
 def test_blue_board(self):
  im=Image.open(ROOT/'research/v11_photos/board_03.jpg').convert('RGB')
  result,b=scan(im,self.m)
  self.assertIsInstance(b,RegisteredBoard);self.assertEqual(len(result[0]),8)
  self.assertEqual(sum(d.prediction.label=='Resistor' for d in result[0]),5)
  self.assertEqual(sum(d.prediction.label=='Jumper wire' for d in result[0]),3)
 def test_memory_round_trip(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=Path(tmp)/'memory.npz';m=ContextMemory(p);crop=self.im.crop((367,314,411,355))
   m.add('LED',crop);m=ContextMemory(p);self.assertEqual(m.match(crop)[0],'LED');m.clear();self.assertFalse(p.exists())
if __name__=='__main__':unittest.main()
