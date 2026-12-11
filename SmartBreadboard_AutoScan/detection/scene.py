"""Snapshot inference on an empty-board baseline or an arbitrary still image.

Direct image mode uses a bundled proposal network and asks the separate trained
crop classification model to agree. No network access or automatic persistence.
"""
from dataclasses import replace
from detector import Detection,Prediction,scan

FAMILY={
'Resistor':'Resistor','LED-Light':'LED','Diode':'Diode','Zener-Diode':'Diode',
'Low-Voltage-Ceramic-Capacitor':'Ceramic capacitor','High-Voltage-Ceramic-Capacitor':'Ceramic capacitor',
'MLC-Capacitor':'Ceramic capacitor','Capacitor-10mf':'Electrolytic capacitor','Capacitor-470mf':'Electrolytic capacitor',
'Film-Capacitor':'Film capacitor','BJT-Transistor':'Transistor / TO-92',
'MOSFET':'TO-220 semiconductor','IGBT':'TO-220 semiconductor','IC-Chip':'DIP integrated circuit',
'Inductor':'Inductor','LDR-Sensor':'Photoresistor','NTC-Thermistor':'Thermistor','Tact-Switch':'Push button',
'Push-Switch':'Push button','Trimmer-Potentiometer':'Potentiometer','Taper-Potentiometer':'Potentiometer',
'Buzzer':'Buzzer','Pin-Header':'Pin header','IC-Base-14-Pin':'IC socket','IC-Base-28-Pin':'IC socket',
'Bridge-Rectifier':'Bridge rectifier','Fuse':'Fuse','7-Segment-Display':'7-segment display','Rocker-Switch':'Rocker switch'}
def area(b):return max(0,b[2]-b[0])*max(0,b[3]-b[1])
def overlap(a,b):
    n=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return n/max(1,area(a)+area(b)-n),n/max(1,min(area(a),area(b)))
def translate(b,x,y):return (b[0]+x,b[1]+y,b[2]+x,b[3]+y)
def direct_scan(im,model,locator,roi=None):
    from board_regions import proposals
    x,y,r,b=roi or (0,0,*im.size)
    if not (0<=x<r<=im.width and 0<=y<b<=im.height) or min(r-x,b-y)<40:raise ValueError('Invalid scan area')
    w,h=r-x,b-y
    frame=im.crop((x,y,r,b));first=locator.predict(frame,confidence=.22)
    # Native-scale overlapping tiles; no 640px full-board-only bottleneck.
    tile=max(300,min(520,round(max(w,h)*.45)))
    def starts(total):
        if total<=tile:return [0]
        count=min(5,max(2,1+int((total-tile)/(tile*.70)+.99)))
        return sorted(set(round(i*(total-tile)/(count-1)) for i in range(count)))
    tiles=[(x+xx,y+yy,min(r,x+xx+tile),min(b,y+yy+tile)) for yy in starts(h) for xx in starts(w)]
    full=(x,y,r,b);proposed=[];board_boxes=[]
    for k,(box,dets) in enumerate([(full,first)]+[(t,locator.predict(im.crop(t),confidence=.32)) for t in tiles if t!=full]):
        for d in dets:
            bb=translate(d.box,box[0],box[1]);family=FAMILY.get(d.raw_label)
            if d.raw_label=='Breadboard':
                if k==0 and area(bb)>.06*w*h:board_boxes.append(bb)
                continue
            if not family or min(bb[2]-bb[0],bb[3]-bb[1])<7 or area(bb)>.32*w*h:continue
            if k and ((bb[0]<=box[0]+2 and box[0]>x) or (bb[1]<=box[1]+2 and box[1]>y)
                      or (bb[2]>=box[2]-2 and box[2]<r) or (bb[3]>=box[3]-2 and box[3]<b)):continue
            proposed.append((1+d.confidence,bb,family))
    # Don't crop to just one strip of a multi-strip board. Search the selected full area,
    # then filter components outside a slightly expanded board ROI when available.
    if board_boxes and roi is None:
        l=min(t[0] for t in board_boxes);t=min(q[1] for q in board_boxes);rr=max(q[2] for q in board_boxes);bb=max(q[3] for q in board_boxes)
        # detector often only sees one strip; allow adjacent board rows.
        pad_x=round((rr-l)*.10);pad_y=round((bb-t)*1.02)
        search=(max(x,l-pad_x),max(y,t-pad_y),min(r,rr+pad_x),min(b,bb+pad_y))
    else:search=full
    raw,pitch=proposals(im.crop(search))
    for n,box in raw:
        bb=translate(box,search[0],search[1]);proposed.append((min(.99,n/max(1,6*pitch*pitch)),bb,None))
    selected=[]
    for score,box,family in sorted(proposed,key=lambda a:a[0],reverse=True):
        if any(i>.37 or j>.86 for i,j in (overlap(box,a[1]) for a in selected)):continue
        selected.append((score,box,family))
        if len(selected)>=125:break
    if not selected:return [],{'reason':'No component body proposals. Use a clear close-up or set the scan area.'}
    boxes=[q[1] for q in selected]
    classify=getattr(model,'classify_board_regions',model.classify_regions)
    predictions=classify(im,boxes);result=[]
    for (quality,box,loc_label),p in zip(selected,predictions):
        if p.candidate=='Other':continue
        if p.label:
            if loc_label and p.label!=loc_label:
                p=replace(p,state='Board model match (locator differs)')
            result.append(Detection(box,p))
        elif loc_label and quality>=1.65 and p.candidate==loc_label:
            result.append(Detection(box,replace(p,label=None,state='Needs review')))
    return result,{'reason':f'V9: {len(tiles)} local tiles, {len(boxes)} body proposals; {len(result)} shown (background rejected). Review matches.'}

def baseline_scan(before,after,model,roi=None):
    return scan(before,after,model,roi)

def single_part(im,model,roi=None):
    """Classifies a tightly framed part for diagnostic purposes, not a scene detector."""
    box=roi or (0,0,*im.size)
    x,y,r,b=box
    if not (0<=x<r<=im.width and 0<=y<b<=im.height) or min(r-x,b-y)<10:raise ValueError('Part region is too small')
    p=model.classify_regions(im,[box])[0]
    return [Detection(box,p)],{'reason':'Single-part classification; only use a tight image or a selected component region.'}
