"""Snapshot/annotation workbench. Preview is optional; analysis is manual.
User must explicitly save a labelled crop. No automatic uploads or frame storage."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import threading,queue
from pathlib import Path
from PIL import Image,ImageTk
from camera import Camera,list_ports,open_image
from camera_controls import CameraControls
from vision import detect_changes
from learner import Library,CLASSES,calibrate
from reference_match import corpus,search

ROOT=Path(__file__).resolve().parent
class App:
    def __init__(self,root):
        self.root=root;root.title('EPS Smart Breadboard | XIAO camera learning workbench');root.geometry('1240x790');root.minsize(930,620)
        self.camera=None;self.frame=None;self.base=None;self.roi=None;self.boxes=[];self.selection=None;self.mode='body';self.busy=False;self.preview=False
        self.controls_panel=None;self.drag=None;self.preview_job=None;self.atlas=None;self.q=queue.Queue();self.library=Library(ROOT/'local_library')
        self.status=tk.StringVar(value='Connect XIAO USB or open a local image. Capture an empty board first.')
        root.configure(bg='#e6eef5')
        bar=ttk.Frame(root,padding=10);bar.pack(fill='x')
        ttk.Label(bar,text='XIAO ESP32-S3 Sense',font=('Segoe UI',17,'bold')).pack(side='left',padx=(0,20))
        self.port=tk.StringVar();self.ports=ttk.Combobox(bar,textvariable=self.port,width=12,values=list_ports());self.ports.pack(side='left')
        ttk.Button(bar,text='Refresh COM',command=self.refresh).pack(side='left',padx=3)
        ttk.Button(bar,text='Connect USB',command=self.connect).pack(side='left',padx=3)
        ttk.Button(bar,text='Disconnect',command=self.disconnect).pack(side='left')
        ttk.Button(bar,text='Open image',command=self.open).pack(side='right')
        self.preview_btn=ttk.Button(bar,text='Start preview',command=self.toggle_preview);self.preview_btn.pack(side='right',padx=4)
        main=ttk.Panedwindow(root,orient='horizontal');main.pack(fill='both',expand=True,padx=10,pady=3)
        left=ttk.Frame(main);right=ttk.Frame(main,padding=10);main.add(left,weight=4);main.add(right,weight=1)
        tools=ttk.Frame(left);tools.pack(fill='x',pady=4)
        for i,(title,fn) in enumerate([('Capture photo',lambda:self.capture(False)),('Capture & analyse',lambda:self.capture(True)),('Set baseline',self.set_base),('Analyse loaded',self.analyse),('Scan area',self.set_roi_mode),('Clear area',self.clear_roi),('Camera controls',self.open_controls)]):
            ttk.Button(tools,text=title,command=fn).grid(row=i//3,column=i%3,sticky='ew',padx=2,pady=1)
        for i in range(3):tools.columnconfigure(i,weight=1)
        self.canvas=tk.Canvas(left,bg='#101c29',highlightthickness=0,cursor='crosshair');self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw());self.canvas.bind('<ButtonPress-1>',self.down);self.canvas.bind('<B1-Motion>',self.move);self.canvas.bind('<ButtonRelease-1>',self.up)
        ttk.Label(left,text='Drag a tight rectangle around a component body, or click a proposed change.',padding=5).pack(anchor='w')
        ttk.Label(right,text='Learning controls',font=('Segoe UI',14,'bold')).pack(anchor='w')
        self.detail=tk.StringVar(value='No selection');ttk.Label(right,textvariable=self.detail,wraplength=280,justify='left').pack(fill='x',pady=8)
        self.thumb=ttk.Label(right);self.thumb.pack(pady=4)
        ttk.Button(right,text='Suggest class from learned examples',command=self.suggest).pack(fill='x',pady=3)
        ttk.Label(right,text='Confirmed class').pack(anchor='w');self.label=tk.StringVar(value='');ttk.Combobox(right,textvariable=self.label,values=CLASSES,state='readonly',width=25).pack(fill='x')
        ttk.Label(right,text='Specimen / session group (e.g. R01-day1)').pack(anchor='w',pady=(8,0));self.group=tk.StringVar();ttk.Entry(right,textvariable=self.group).pack(fill='x')
        ttk.Label(right,text='Data split').pack(anchor='w',pady=(8,0));self.split=tk.StringVar(value='train');ttk.Combobox(right,textvariable=self.split,values=['train','val','test'],state='readonly').pack(fill='x')
        ttk.Label(right,text='Optional known value / part number').pack(anchor='w',pady=(8,0));self.note=tk.StringVar();ttk.Entry(right,textvariable=self.note).pack(fill='x')
        ttk.Button(right,text='Save confirmed crop & learn',command=self.save).pack(fill='x',pady=8)
        self.count=tk.StringVar();ttk.Label(right,textvariable=self.count,wraplength=280).pack(anchor='w');self.update_count()
        ttk.Button(right,text='Calibrate on validation crops',command=self.calibrate).pack(fill='x',pady=4)
        ttk.Button(right,text='Save current photo (optional)',command=self.save_photo).pack(fill='x',pady=4)
        ttk.Button(right,text='Compare selected body to reference photos',command=self.compare_reference).pack(fill='x',pady=4)
        ttk.Button(right,text='View reference photo atlas',command=self.gallery).pack(fill='x',pady=4)
        ttk.Label(right,text='No automatic labelling or schematic. Check every proposal; unconfirmed or hidden pins are not electrical evidence.',wraplength=285).pack(anchor='w',pady=8)
        ttk.Label(root,textvariable=self.status,padding=8,wraplength=1160).pack(fill='x');self.refresh()
        root.after(100,self.poll);root.protocol('WM_DELETE_WINDOW',self.close)
    def refresh(self):
        ports=list_ports();self.ports['values']=ports
        if ports and not self.port.get():self.port.set(ports[0])
        if not ports:self.status.set('No COM ports listed. Install pyserial in an approved Python environment or open local images.')
    def work(self,fn,done,on_error=None):
        if self.busy:return
        self.busy=True
        def run():
            try:self.q.put((done,fn(),None,on_error))
            except Exception as e:self.q.put((done,None,str(e),on_error))
        threading.Thread(target=run,daemon=True).start()
    def poll(self):
        try:
            done,result,err,on_error=self.q.get_nowait();self.busy=False
            if err:
                if on_error:on_error(err)
                else:
                    self.stop_preview();self.status.set(err)
                    messagebox.showerror('Camera / workbench',err)
            else:done(result)
        except queue.Empty:pass
        self.root.after(100,self.poll)
    def connect(self):
        if self.busy or self.camera:return
        if not self.port.get():messagebox.showinfo('USB','Choose a COM port.');return
        port=self.port.get();self.status.set('Connecting to XIAO. Close Arduino Serial Monitor.')
        self.work(lambda:Camera(port),self.connected)
    def connected(self,c):
        self.camera=c;self.status.set(c.info+' | Ready. Capture empty board.')
    def controls_pending(self):
        return self.controls_panel is not None and self.controls_panel.pending()
    def open_controls(self):
        if not self.camera:messagebox.showinfo('Camera controls','Connect USB first.');return
        if self.controls_panel:
            self.controls_panel.window.lift();return
        self.controls_panel=CameraControls(self)
    def invalidate_camera_baseline(self):
        self.base=None;self.boxes=[];self.selection=None;self.drag=None
        self.thumb.configure(image='');self.detail.set('Camera settings changed; waiting for a fresh image.');self.draw()
        self.status.set('Adjusting camera. Previous baseline invalidated.')
    def stop_preview(self):
        self.preview=False;self.preview_btn.configure(text='Start preview')
    def start_preview(self):
        self.preview=True;self.preview_btn.configure(text='Stop preview')
        if self.preview_job is None:self.preview_tick()
    def disconnect(self):
        if self.busy:self.status.set('Wait for current capture to finish.');return
        self.preview=False;self.preview_btn.configure(text='Start preview')
        if self.controls_panel:self.controls_panel.close()
        if self.camera:self.camera.close();self.camera=None
        self.base=None
        self.status.set('Disconnected.')
    def toggle_preview(self):
        if not self.camera:messagebox.showinfo('Preview','Connect XIAO first.');return
        self.preview=not self.preview;self.preview_btn.config(text='Stop preview' if self.preview else 'Start preview')
        if self.preview and self.preview_job is None:self.preview_tick()
    def preview_tick(self):
        self.preview_job=None
        if not self.preview:return
        if not self.busy and not self.controls_pending():self.work(self.camera.capture,self.loaded)
        self.preview_job=self.root.after(1600,self.preview_tick)
    def capture(self,analyse):
        if self.controls_pending():self.status.set('Wait for camera settings to finish applying.');return
        self.preview=False;self.preview_btn.config(text='Start preview')
        if not self.camera:
            if self.frame and analyse:self.analyse()
            else:messagebox.showinfo('Capture','Connect XIAO or open an image.')
            return
        if self.busy:self.status.set('Wait for current capture, then press capture again.');return
        self.status.set('Capturing full-resolution JPEG…')
        def done(im):
            self.loaded(im)
            if analyse:self.analyse()
        self.work(self.camera.capture,done)
    def open(self):
        if self.busy or self.controls_pending():return
        self.preview=False;self.preview_btn.config(text='Start preview')
        f=filedialog.askopenfilename(filetypes=[('Images','*.jpg *.jpeg *.png *.bmp *.webp'),('All files','*.*')])
        if f:
            try:self.loaded(open_image(f))
            except Exception as e:messagebox.showerror('Open image',str(e))
    def loaded(self,im):
        if self.frame and im.size!=self.frame.size:self.roi=None
        self.frame=im;self.boxes=[];self.selection=None;self.detail.set('Select a component body.');self.thumb.configure(image='');self.draw()
        self.status.set(f'{im.width} × {im.height} | Preview only' if self.preview else f'{im.width} × {im.height} | Photo ready. Set baseline or analyse.')
    def set_base(self):
        if not self.frame or self.busy or self.controls_pending():return
        self.preview=False;self.preview_btn.config(text='Start preview');self.base=self.frame.copy();self.boxes=[];self.selection=None;self.draw()
        self.status.set('Baseline saved in RAM. Add one unpowered component, then capture & analyse. Baseline can also be a previous populated layout.')
    def analyse(self):
        if self.controls_pending():self.status.set('Wait for camera settings to finish applying.');return
        if not self.frame or not self.base:self.status.set('Capture/open an empty or previous board and click Set baseline first.');return
        self.preview=False;self.preview_btn.config(text='Start preview')
        if self.busy:return
        before,after,roi=self.base,self.frame,self.roi
        self.status.set('Comparing with baseline…')
        def done(result):
            self.boxes,info=result;self.selection=None;self.draw();self.status.set(f"{len(self.boxes)} region(s). "+info['reason'])
            if len(self.boxes)==1:self.select(self.boxes[0])
        self.work(lambda:detect_changes(before,after,roi),done)
    def set_roi_mode(self):self.mode='roi';self.status.set('Drag around the entire breadboard area (exclude surroundings).')
    def clear_roi(self):self.roi=None;self.mode='body';self.draw()
    def draw(self):
        c=self.canvas;c.delete('all')
        if not self.frame:return
        W,H=max(1,c.winfo_width()),max(1,c.winfo_height());w,h=self.frame.size;self.scale=min(W/w,H/h)
        self.ox=(W-w*self.scale)/2;self.oy=(H-h*self.scale)/2
        im=self.frame.resize((max(1,int(w*self.scale)),max(1,int(h*self.scale))),Image.Resampling.BILINEAR)
        self.tkimage=ImageTk.PhotoImage(im);c.create_image(self.ox,self.oy,image=self.tkimage,anchor='nw')
        def rect(b,col,weight=2):
            l,t,r,b=b;c.create_rectangle(self.ox+l*self.scale,self.oy+t*self.scale,self.ox+r*self.scale,self.oy+b*self.scale,outline=col,width=weight)
        if self.roi:rect(self.roi,'#23A9F2')
        for i,b in enumerate(self.boxes):
            rect(b,'#FFBF45')
            c.create_text(self.ox+b[0]*self.scale,self.oy+b[1]*self.scale-2,text=str(i+1),fill='#FFBF45',anchor='sw')
        if self.selection:rect(self.selection,'#43f7a4',3)
    def coord(self,x,y):
        w,h=self.frame.size;return (max(0,min(w,round((x-self.ox)/self.scale))),max(0,min(h,round((y-self.oy)/self.scale))))
    def down(self,e):
        if self.frame and not self.preview and not self.busy:self.drag=(e.x,e.y)
    def move(self,e):
        if self.drag:
            self.canvas.delete('drag');self.canvas.create_rectangle(*self.drag,e.x,e.y,outline='#43f7a4',width=2,tags='drag')
    def up(self,e):
        if not self.drag:return
        x,y=self.drag;self.drag=None;self.canvas.delete('drag')
        a,b=self.coord(x,y),self.coord(e.x,e.y);box=(min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1]))
        if self.mode=='roi':
            if min(box[2]-box[0],box[3]-box[1])>=48:self.roi=box;self.mode='body';self.draw();self.status.set('Board scan area selected.')
            return
        if abs(x-e.x)<5 and abs(y-e.y)<5:
            found=[q for q in self.boxes if q[0]<=b[0]<=q[2] and q[1]<=b[1]<=q[3]]
            if found:self.select(min(found,key=lambda q:(q[2]-q[0])*(q[3]-q[1])))
        elif min(box[2]-box[0],box[3]-box[1])>=10:self.select(box)
    def select(self,box):
        self.selection=box;self.draw();crop=self.frame.crop(box)
        img=crop.copy();img.thumbnail((225,104));self.tkthumb=ImageTk.PhotoImage(img);self.thumb.configure(image=self.tkthumb)
        self.detail.set(f'Selected {crop.width} × {crop.height} px. Adjust to tight visible body if needed.')
    def suggest(self):
        if not self.selection or not self.frame or self.busy:return
        try:
            r=self.library.propose(self.frame.crop(self.selection));self.detail.set(r['status']+('\nClosest: '+r['label']+'\nDistance/margin: %.3f / %.3f'%(r['distance'],r['margin']) if r.get('label') else ''))
        except Exception as e:messagebox.showerror('Learn',str(e))
    def save(self):
        if not self.selection or not self.frame or self.busy:return
        try:
            self.library.add(self.frame.crop(self.selection),self.label.get(),self.group.get(),self.split.get(),self.note.get())
            self.label.set('');self.note.set('');self.update_count();self.status.set('Saved confirmed crop locally. Training examples immediately available for future suggestions.')
        except Exception as e:messagebox.showerror('Save crop',str(e))
    def update_count(self):
        self.count.set('Local examples: '+' / '.join(f'{x}: {sum(r["split"]==x for r in self.library.records)}' for x in ('train','val','test')))
    def calibrate(self):
        if self.busy:return
        self.status.set('Calibrating on held-out validation crops…')
        def done(data):
            e=data['validation'];self.status.set('Crop validation: %d accepted, precision %.1f%%, recall %.1f%%; %s'%(e['accepted'],100*e['precision'],100*e['recall'],'threshold saved' if data['thresholds'] else 'no acceptable threshold'))
        self.work(lambda:calibrate(self.library),done)
    def save_photo(self):
        if not self.frame or self.busy or self.controls_pending():return
        f=filedialog.asksaveasfilename(defaultextension='.png',filetypes=[('PNG','*.png')])
        if f:self.frame.save(f)
    def compare_reference(self):
        if not self.selection or not self.frame or self.busy:return
        try:
            if self.atlas is None:self.atlas=corpus()
            matches=search(self.frame.crop(self.selection),self.atlas)
            win=tk.Toplevel(self.root);win.title('Experimental visual matches — NOT automatic identification')
            ttk.Label(win,text='Closest pictures from 31 tiny, approximate reference crops. Not calibrated on XIAO.').pack(padx=10,pady=8)
            for dist,r,photo in matches:
                row=ttk.Frame(win,padding=8);row.pack(fill='x')
                copy=photo.copy();copy.thumbnail((120,100));copy=copy.resize((max(1,copy.width*2),max(1,copy.height*2)))
                pic=ImageTk.PhotoImage(copy);lab=ttk.Label(row,image=pic);lab.image=pic;lab.pack(side='left')
                ttk.Label(row,text=f"{r['cl']} — visual distance {dist:.3f} (not confidence)",wraplength=300).pack(side='left',padx=10)
        except Exception as e:messagebox.showerror('Reference match',str(e))
    def gallery(self):
        im=open_image(ROOT/'reference/photographic_crop_atlas.jpg');win=tk.Toplevel(self.root);win.title('Reference crops — ElectroCom61 (CC BY 4.0), not trained model')
        pic=ImageTk.PhotoImage(im);w=ttk.Label(win,image=pic);w.image=pic;w.pack()
        ttk.Label(win,text='Approximate cropped photo silhouettes; use for visual study only. Your camera examples train the learner.').pack(padx=8,pady=6)
    def close(self):
        self.preview=False
        if self.busy and not messagebox.askyesno('Exit','A capture or analysis is running. Exit anyway?'):return
        if self.camera and not self.busy:self.camera.close()
        self.root.destroy()
if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
