import unittest,tempfile,sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from PIL import Image,ImageDraw
from detector import InferenceModel,ReferenceStarter,scan
from learner import Library,calibrate

def example(label,i):
    im=Image.new('RGB',(80,56),(228,224,210));d=ImageDraw.Draw(im)
    if label=='Resistor':
        d.rounded_rectangle((8,18,71,37),radius=6,fill=(183+i%9,145,86))
        for x,col in [(20,'brown'),(30,'black'),(40,'orange'),(58,'brown')]:
            d.rectangle((x,18,x+3,37),fill=col)
    elif label=='LED':
        d.ellipse((20,6,59,48),fill=(15,150+i%49,55),outline=(10,88,22),width=2)
    else:
        d.rectangle((16,5,63,51),fill=(30,30,30))
    d.point((i%12,0),fill=(i%255,0,0));return im

def library(path,cal=True):
    lib=Library(path)
    for label in ('Resistor','LED'):
        for i in range(5):lib.add(example(label,i),label,f'{label}-train-{i}','train')
        for i in range(10,23):lib.add(example(label,i),label,f'{label}-val-{i}','val')
    if cal:
        result=calibrate(lib)
        assert result['thresholds'],result
    return lib

class TestDetector(unittest.TestCase):
    def test_inference_matches_learner_and_read_only(self):
        with tempfile.TemporaryDirectory() as t:
            lib=library(t)
            snapshot={p.name:p.read_bytes() for p in Path(t).iterdir()}
            m=InferenceModel(t)
            self.assertEqual(len(m.train),10)
            self.assertEqual(m.counts,{'Resistor':5,'LED':5})
            for label in ('Resistor','LED'):
                test=example(label,67);p=m.predict(test);original=lib.propose(test)
                self.assertEqual(p.candidate,original['label'])
                self.assertEqual(p.label is not None,original['accepted'])
                self.assertAlmostEqual(p.distance,original['distance'])
                if p.label:self.assertEqual(p.label,label)
            self.assertEqual(snapshot,{p.name:p.read_bytes() for p in Path(t).iterdir()})
    def test_uncalibrated_and_stale(self):
        with tempfile.TemporaryDirectory() as t:
            lib=library(t,False);m=InferenceModel(t)
            self.assertEqual(m.predict(example('Resistor',67)).candidate,'Resistor')
            self.assertIsNone(m.predict(example('Resistor',67)).label)
            calibrate(lib)
            # Training edits invalidate the calibration; never accept stale predictions.
            lib.add(example('Resistor',71),'Resistor','new-train','train')
            m=InferenceModel(t);self.assertIn('out of date',m.calibration_status);self.assertIsNone(m.thresholds)
    def test_missing_file(self):
        with tempfile.TemporaryDirectory() as t:
            lib=library(t,False);(Path(t)/lib.records[0]['file']).unlink()
            with self.assertRaisesRegex(ValueError,'Missing training crop'):InferenceModel(t)
    def test_scene_regions_and_no_model(self):
        p=Path(__file__).resolve().parents[1]/'demo'
        with Image.open(p/'synthetic_empty_board.png') as im:a=im.convert('RGB')
        with Image.open(p/'synthetic_two_parts.png') as im:b=im.convert('RGB')
        found,info=scan(a,b)
        self.assertEqual(len(found),2,info)
        self.assertTrue(all(d.prediction.label is None for d in found))
        self.assertEqual(scan(a,a)[0],[])
        with self.assertRaises(ValueError):scan(a,b.resize((100,100)))
    def test_scene_classification_automatically_calls_model(self):
        # Fully automatic matched-board scan with independently varied synthetic samples.
        a=Image.new('RGB',(800,500),(228,224,210))
        b=a.copy();b.paste(example('Resistor',77),(100,100));b.paste(example('LED',78),(500,280))
        class Stub:
            def __init__(self):self.crops=[]
            def predict(self,crop):
                self.crops.append(crop)
                from detector import Prediction
                return Prediction('test class','test class','Threshold passed')
        model=Stub();found,info=scan(a,b,model)
        self.assertEqual(len(found),2,info);self.assertEqual(len(model.crops),2)
        self.assertTrue(all(d.prediction.label=='test class' for d in found))
    def test_end_to_end_calibrated_scene(self):
        # Synthetic integration only: calibrated crops produced by the same automatic
        # proposal pipeline, with separate physical-simulation groups and test scene.
        base=Image.new('RGB',(280,200),(228,224,210))
        def draw_component(im,label,i,x,y):
            d=ImageDraw.Draw(im)
            if label=='Resistor':
                d.rounded_rectangle((x,y,x+59,y+19),radius=6,fill=(170+i,146,85))
                for a,col in [(10,'brown'),(20,'black'),(30,'orange'),(45,'brown')]:
                    d.rectangle((x+a,y,x+a+3,y+19),fill=col)
            else:
                d.ellipse((x,y,x+35,y+35),fill=(15,130+i,55),outline=(10,85,22),width=2)
        with tempfile.TemporaryDirectory() as t:
            lib=Library(t)
            for label in ('Resistor','LED'):
                for i in range(20):
                    im=base.copy();draw_component(im,label,i,20+i%8*4,40+i%6*6)
                    proposed,_=scan(base,im)
                    self.assertEqual(len(proposed),1)
                    lib.add(im.crop(proposed[0].box),label,f'{label}-{i}','train' if i<7 else 'val')
            result=calibrate(lib)
            self.assertIsNotNone(result['thresholds'])
            im=base.copy()
            draw_component(im,'Resistor',20,30,25);draw_component(im,'LED',20,160,110)
            found,info=scan(base,im,InferenceModel(t))
            self.assertEqual(len(found),2,info)
            self.assertEqual({d.prediction.label for d in found},{'LED','Resistor'})
            self.assertTrue(all(d.prediction.state=='Threshold passed' for d in found))
    def test_reference_never_accepted(self):
        ref=ReferenceStarter()
        self.assertEqual(len(ref.rows),31)
        prediction=ref.predict(example('LED',67))
        self.assertIsNotNone(prediction.candidate)
        self.assertIsNone(prediction.label)
        self.assertEqual(prediction.state,'Reference only')

if __name__=='__main__':unittest.main(verbosity=2)
