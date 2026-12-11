import argparse,json
from learner import Library,evaluate,calibrate
p=argparse.ArgumentParser(description='Crop classifier calibration/evaluation. Never uses test for tuning.')
p.add_argument('--library',default='local_library');p.add_argument('mode',choices=['calibrate','test']);a=p.parse_args()
lib=Library(a.library)
if a.mode=='calibrate':print(json.dumps(calibrate(lib),indent=2))
else:
    if not lib.calfile.exists():raise SystemExit('Calibrate on validation crops first')
    c=json.loads(lib.calfile.read_text())
    if c['fingerprint']!=lib.fingerprint():raise SystemExit('Library changed; recalibrate on validation')
    rows=lib.predict_records('test')
    if not rows:raise SystemExit('No independent test crops')
    print(json.dumps(evaluate(rows,c['thresholds']),indent=2))
