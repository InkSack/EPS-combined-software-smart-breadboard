"""EPS Smart Breadboard V13 standalone, pretrained detection app."""
import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import threading,queue,time,math,json
from board_map import build as map_board, Reference
from dataclasses import replace
from autoscan import scan as auto_scan, views
from camera_quality import best_frame, motion, metric
from memory import IGNORE
from context_memory import ContextMemory
from scene_rank_v162 import SceneRanker
from registered_scan import scan as registered_scan, register_board, RegisteredBoard
from detector import Detection,Prediction
from pathlib import Path
from collections import Counter
from PIL import Image,ImageTk
from camera import Camera,list_ports,open_image,ORIENTATIONS,DEFAULT_ORIENTATION,read_orientation,save_orientation
from camera_controls import CameraControls
from detector import InferenceModel,ReferenceStarter,scan
from neural import NeuralModel,MODELS
from locator import Locator
from scene import direct_scan,single_part

ROOT=Path(__file__).resolve().parent
class App:
    def __init__(self,root,parent=None,bridge=None):
        self.root=root;self.bridge=bridge
        if parent is None:
            root.title('EPS Smart Breadboard V16.2 | Registered component and pin recognition');root.geometry('1330x820');root.minsize(960,650)
            root.configure(bg='#ecf1f6')
        panel=parent if parent is not None else root
        self.board_map=None;self.board_reference=None;self.geometry_image=None
        self.numbered_window=None;self.numbered_workbench=None;self.auto_numbered=tk.BooleanVar(value=False)
        self.geometry_on=tk.BooleanVar(value=True);self.show_grid=tk.BooleanVar(value=True);self.grid_status=tk.StringVar(value="Grid map: auto on every board snapshot. No reference required.")
        self.orientation=read_orientation();self.orientation_var=tk.StringVar(value=self.orientation)
        self.camera=None;self.frame=None;self.base=None;self.roi=None;self.boxes=[];self.selection=None
        self.model=None;self.context=None;self.model_path=None;self.memory=None;self.memory_error=None
        try:self.memory=ContextMemory()
        except Exception as e:self.memory_error=str(e)
        self.cancel_event=threading.Event();self.focus_state=None;self.stable=0;self.focused_this_still=False;self.af_started=False;self.tag_mode=False;self.tag_box=None
        self.model_path=None;self.controls_panel=None;self.busy=False;self.busy_kind=None;self.preview_last=0.;self.preview_fps=0.;self.preview=False;self.preview_job=None;self.preview_source=None
        self.q=queue.Queue();self.roi_mode=False;self.drag=None;self.rectifying=False;self.corners=[]
        self.status=tk.StringVar(value='Loading included trained model. Connect the XIAO or open a photo.')
        self.model_status=tk.StringVar(value='LOADING INCLUDED TRAINED MODEL...')
        self.base_status=tk.StringVar(value='AUTO BASELINE | no empty board')
        self.progress=tk.DoubleVar(value=0);self.quality_status=tk.StringVar(value='Capture a well-lit, steady board.')
        self.summary=tk.StringVar(value='No scan yet')
        self.detail=tk.StringVar(value='Choose a detected region to inspect the result.')
        style=ttk.Style(root);style.configure('Head.TLabel',font=('Segoe UI',17,'bold'))
        style.configure('Title.TLabel',font=('Segoe UI',12,'bold'))
        header=ttk.Frame(panel,padding=(12,9));header.pack(fill='x')
        ttk.Label(header,text='EPS  /  Breadboard Vision V16.2',style='Head.TLabel').pack(side='left')
        ttk.Label(header,text='AUTO SCAN  |  OFFLINE  |  5 MP',foreground='#235a86').pack(side='right')
        bar=ttk.Frame(panel,padding=(12,4));bar.pack(fill='x')
        self.port=tk.StringVar();self.ports=ttk.Combobox(bar,textvariable=self.port,width=10,values=list_ports());self.ports.pack(side='left')
        ttk.Button(bar,text='Refresh COM',command=self.refresh).pack(side='left',padx=3)
        ttk.Button(bar,text='Connect USB',command=self.connect).pack(side='left',padx=3)
        ttk.Button(bar,text='Disconnect',command=self.disconnect).pack(side='left',padx=3)
        self.high_res=tk.BooleanVar(value=True);self.auto_focus=tk.BooleanVar(value=True);self.burst=tk.StringVar(value="3");self.detail_scan=tk.BooleanVar(value=True);self.score_floor=tk.StringVar(value='55%')
        self.preview_btn=ttk.Button(bar,text='Start preview',command=self.toggle_preview);self.preview_btn.pack(side='left',padx=3)
        ttk.Button(bar,text='Camera controls',command=self.open_controls).pack(side='left',padx=3)
        ttk.Button(bar,text='Focus now',command=self.autofocus).pack(side='left',padx=3)
        ttk.Checkbutton(bar,text='5 MP snapshot',variable=self.high_res,command=self.resolution_changed).pack(side='left',padx=3)
        ttk.Checkbutton(bar,text='Continuous AF',variable=self.auto_focus,command=self.toggle_af).pack(side='left',padx=3)
        orientation_bar=ttk.Frame(panel,padding=(12,2));orientation_bar.pack(fill='x')
        ttk.Label(orientation_bar,text='Camera orientation:').pack(side='left')
        self.orientation_combo=ttk.Combobox(orientation_bar,textvariable=self.orientation_var,values=list(ORIENTATIONS),state='readonly',width=29)
        self.orientation_combo.pack(side='left',padx=5)
        self.orientation_combo.bind('<<ComboboxSelected>>',self.orientation_changed)
        ttk.Label(orientation_bar,text='Applies to preview + scan; saved on this computer. Imported photos stay unchanged.',wraplength=750).pack(side='left',padx=5)
        indicators=ttk.Frame(panel,padding=(12,7));indicators.pack(fill='x')
        ttk.Label(indicators,textvariable=self.model_status,wraplength=780,justify='left').pack(side='left',fill='x',expand=True)
        ttk.Label(indicators,textvariable=self.base_status,foreground='#235a86').pack(side='right')
        modes=ttk.Frame(panel,padding=(12,4));modes.pack(fill='x')
        self.mode=tk.StringVar(value='Auto whole board');self.active_mode=self.mode.get()
        ttk.Label(modes,text='Scan:').pack(side='left')
        ttk.Combobox(modes,textvariable=self.mode,values=['Auto whole board','Single part (tight close-up)'],state='readonly',width=24).pack(side='left',padx=4)
        ttk.Checkbutton(modes,text='Deep fallback scan',variable=self.detail_scan).pack(side='left',padx=5)
        ttk.Label(modes,text='Match floor:').pack(side='left',padx=(6,0))
        ttk.Combobox(modes,textvariable=self.score_floor,values=['50%','55%','60%','65%','70%','75%','80%'],state='readonly',width=4).pack(side='left',padx=3)
        ttk.Label(modes,text='Burst:').pack(side='left')
        ttk.Combobox(modes,textvariable=self.burst,values=['1','2','3','4','5'],state='readonly',width=3).pack(side='left')
        ttk.Label(modes,textvariable=self.quality_status,wraplength=550).pack(side='left',padx=8)
        ttk.Button(modes,text='Reference atlas',command=self.open_atlas).pack(side='right')
        gr=ttk.Frame(panel,padding=(12,3));gr.pack(fill='x')
        ttk.Label(gr,text='Board geometry:').pack(side='left')
        ttk.Button(gr,text='Map board photo',command=self.map_photo).pack(side='left',padx=3)
        ttk.Button(gr,text='Use empty reference',command=self.reference_photo).pack(side='left',padx=3)
        ttk.Button(gr,text='Clear reference',command=self.clear_reference).pack(side='left',padx=3)
        ttk.Checkbutton(gr,text='Filter board features',variable=self.geometry_on).pack(side='left',padx=6)
        ttk.Checkbutton(gr,text='Show grid traces',variable=self.show_grid,command=self.draw).pack(side='left',padx=3)
        ttk.Button(gr,text='Export map',command=self.export_map).pack(side='left',padx=3)
        ttk.Button(gr,text='Grid & pins (V16.2)',command=self.open_numbered_grid).pack(side='left',padx=3)
        ttk.Checkbutton(panel,text='Automatically open numbered grid after board scan',variable=self.auto_numbered).pack(anchor='w',padx=12)
        ttk.Label(panel,textvariable=self.grid_status,padding=(12,1),foreground='#235a86',wraplength=1200).pack(fill='x')
        main=ttk.Panedwindow(panel,orient='horizontal');main.pack(fill='both',expand=True,padx=12,pady=5)
        left=ttk.Frame(main);right=ttk.Frame(main,padding=(10,4));main.add(left,weight=3);main.add(right,weight=1)
        tools=ttk.Frame(left);tools.pack(fill='x',pady=(0,5))
        commands=[('Capture & Scan',self.capture_detect),('Open photo & scan',self.open_photo),
                  ('Rescan snapshot',self.detect_current),('Cancel scan',self.cancel_scan),
                  ('Set scan area',self.set_roi),('Whole frame',self.clear_roi),
                  ('Tag missed part',self.start_tag),('Straighten board (4 corners)',self.rectify_start),('Save full photo',self.save_full_photo),('Scan sample board',lambda:self.open_photo(Path(__file__).parent/'research/v11_photos/board_03.jpg'))]
        for i,(title,fn) in enumerate(commands):
            ttk.Button(tools,text=title,command=fn).grid(row=i//4,column=i%4,sticky='ew',padx=2,pady=2)
        for i in range(4):tools.columnconfigure(i,weight=1)
        self.canvas=tk.Canvas(left,bg='#101c29',highlightthickness=0,cursor='crosshair');self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw());self.canvas.bind('<ButtonPress-1>',self.down);self.canvas.bind('<B1-Motion>',self.move);self.canvas.bind('<ButtonRelease-1>',self.up)
        ttk.Label(left,text='Green: match | Amber box: review | Cyan circles: observed terminal candidates | Blue squares: rail candidates',wraplength=800).pack(anchor='w',pady=5)
        ttk.Label(right,text='Detection results',style='Title.TLabel').pack(anchor='w')
        ttk.Label(right,textvariable=self.summary,wraplength=360,justify='left').pack(fill='x',pady=(5,8))
        table=ttk.Frame(right);table.pack(fill='both',expand=True)
        self.table=ttk.Treeview(table,columns=('result','state'),show='tree headings',height=10,selectmode='browse')
        self.table.heading('#0',text='#');self.table.column('#0',width=36,minwidth=36,stretch=False)
        self.table.heading('result',text='Label / candidate');self.table.column('result',width=150,minwidth=100)
        self.table.heading('state',text='Status');self.table.column('state',width=135,minwidth=100)
        scroll=ttk.Scrollbar(table,orient='vertical',command=self.table.yview);self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side='left',fill='both',expand=True);scroll.pack(side='right',fill='y')
        self.table.bind('<<TreeviewSelect>>',self.table_select)
        self.thumb=ttk.Label(right);self.thumb.pack(pady=6)
        ttk.Label(right,textvariable=self.detail,wraplength=360,justify='left').pack(fill='x',pady=4)
        ttk.Label(right,text='Correct or identify a part',style='Title.TLabel').pack(anchor='w',pady=(4,0))
        self.tag_label=tk.StringVar()
        self.tag_combo=ttk.Combobox(right,textvariable=self.tag_label,values=[IGNORE]);self.tag_combo.pack(fill='x',pady=3)
        ttk.Button(right,text='Remember label for future scans',command=self.remember).pack(fill='x',pady=2)
        memrow=ttk.Frame(right);memrow.pack(fill='x')
        self.mem_status=tk.StringVar(value='No optional tags yet' if not self.memory_error else 'Memory unavailable: '+self.memory_error)
        ttk.Label(memrow,textvariable=self.mem_status,wraplength=220).pack(side='left')
        ttk.Button(memrow,text='Clear memory',command=self.clear_memory).pack(side='right')
        ttk.Label(right,text='Labels are visual inferences, not measured values or verified electrical connections. Review every result.',wraplength=360,foreground='#6a532b').pack(fill='x',pady=5)
        ttk.Progressbar(panel,variable=self.progress,maximum=100).pack(fill='x',padx=12,pady=(2,0))
        ttk.Label(panel,textvariable=self.status,padding=(12,8),wraplength=1200).pack(fill='x')
        self.refresh();root.after(15,self.poll);root.protocol('WM_DELETE_WINDOW',self.close)
        root.after(150,self.load_builtin)
    def open_atlas(self):
        if not self.available():return
        win=tk.Toplevel(self.root);win.title('Research reference atlas - V14')
        from tkinter import filedialog
        files=sorted((ROOT/'research').glob('V14_atlas*.jpg'))+sorted((ROOT/'research').glob('V13_atlas*.jpg'))+sorted((ROOT/'research').glob('V12_atlas*.jpg'))+sorted((ROOT/'research').glob('0*.jpg'))+sorted((ROOT/'research').glob('V11_atlas*.jpg'))
        if not files:return
        page=tk.IntVar(value=0);lbl=ttk.Label(win);lbl.pack(fill='both',expand=True)
        title=ttk.Label(win);title.pack()
        def show():
            with Image.open(files[page.get()]) as im:
                im=im.copy();im.thumbnail((1050,690))
            photo=ImageTk.PhotoImage(im);lbl.configure(image=photo);lbl.image=photo
            title.configure(text=files[page.get()].name+' | '+str(page.get()+1)+' / '+str(len(files)))
        row=ttk.Frame(win);row.pack(pady=7)
        def step(n):
            page.set((page.get()+n)%len(files));show()
        ttk.Button(row,text='Previous sheet',command=lambda:step(-1)).pack(side='left',padx=5)
        ttk.Button(row,text='Next sheet',command=lambda:step(1)).pack(side='left',padx=5)
        show()
    def load_builtin(self):
        if self.finish_preview(self.load_builtin):return
        if not self.available():return
        self.stop_preview();self.status.set('Loading bundled trained appearance and scene models...')
        def done(model):
            self.context=model;self.model=model.model;self.model_path=None;self.clear_results()
            self.model_status.set('V16.2 PRETRAINED | '+str(len(model.model.classes))+' appearance families | shared registration + scene correction')
            self.tag_combo.configure(values=sorted(set(model.model.classes)-{'Other'}|{IGNORE}))
            self.update_memory_label()
            self.status.set('Pretrained model ready. Connect the XIAO or open a photo - no training required.')
        def error(msg):
            self.status.set(msg)
            if self.model is None:self.model_status.set('MODEL NOT LOADED - check Python dependencies')
            messagebox.showerror('Model setup',msg)
        self.work(SceneRanker,done,error)
    def refresh(self):
        ports=list_ports();self.ports['values']=ports
        if ports and not self.port.get():self.port.set(ports[0])
    def work(self,fn,done,on_error=None,kind=None):
        if self.busy:return
        self.busy=True;self.busy_kind=kind
        def run():
            try:self.q.put((done,fn(),None,on_error))
            except Exception as e:self.q.put((done,None,str(e),on_error))
        threading.Thread(target=run,daemon=True).start()
    def poll(self):
        try:
            item=self.q.get_nowait()
            if item[0]=='progress':
                _,msg,p=item;self.status.set(msg);self.progress.set(100*p)
                self.root.after(15,self.poll);return
            done,result,err,on_error=item;self.busy=False;self.busy_kind=None
            if err:
                if on_error:on_error(err)
                else:self.stop_preview();self.status.set(err);messagebox.showerror('Detection workbench',err)
            else:done(result)
        except queue.Empty:pass
        self.root.after(15,self.poll)
    def controls_pending(self):return self.controls_panel is not None and self.controls_panel.pending()
    def available(self):
        if self.busy or self.controls_pending():
            self.status.set('Wait for USB capture or camera settings to finish.');return False
        return True
    def connect(self):
        if not self.available() or self.camera:return
        if not self.port.get():messagebox.showinfo('USB','Select your XIAO COM port.');return
        self.status.set('Connecting. Close Arduino Serial Monitor.')
        port=self.port.get();orientation=self.orientation;self.work(lambda:Camera(port,orientation=orientation),self.connected)
    def orientation_changed(self,event=None):
        desired=self.orientation_var.get()
        if desired not in ORIENTATIONS or desired==self.orientation:return
        # Wait for an in-flight preview frame but never alter a running scan.
        if (self.busy and self.busy_kind!='preview') or self.controls_pending():
            self.orientation_var.set(self.orientation)
            self.status.set('Wait for capture/scan or sensor settings to finish before changing orientation.')
            return
        resume=self.preview
        self.stop_preview()
        self.orientation_combo.configure(state='disabled')
        self._finish_orientation(desired,resume)
    def _finish_orientation(self,desired,resume):
        if self.busy:
            self.root.after(25,lambda:self._finish_orientation(desired,resume));return
        self.orientation=desired
        if self.camera:self.camera.set_orientation(desired)
        warning=''
        try:save_orientation(desired)
        except OSError:warning=' (could not save setting; valid for this session)'
        self.board_reference=None
        if self.camera:
            # Previous pixel coordinates cannot be used in a mirrored/rotated image.
            self.frame=None;self.roi=None;self.corners=[];self.rectifying=False;self.roi_mode=False;self.drag=None
            self.focus_state=None;self.stable=0;self.focused_this_still=False;self.clear_baseline()
        self.orientation_var.set(desired);self.orientation_combo.configure(state='readonly')
        self.status.set('Camera orientation: '+desired+' | Reference cleared. Capture a fresh snapshot.'+warning)
        if resume and self.camera:self.start_preview()
    def connected(self,c):
        self.camera=c;self.focused_this_still=False;self.af_started=False;self.clear_baseline();self.status.set(c.info+(' | Continuous autofocus supported.' if c.continuous else ' | Protocol-4 camera firmware needed for continuous AF and extra settings.'));self.start_preview()
    def disconnect(self):
        if self.finish_preview(self.disconnect):return
        if not self.available():return
        self.stop_preview()
        if self.controls_panel:self.controls_panel.close()
        if self.camera:
            camera=self.camera;self.camera=None
            def stop():
                try:
                    if camera.continuous:camera.focus_off()
                finally:camera.close()
            self.work(stop,lambda _:self.status.set('Disconnected.'),lambda msg:self.status.set('Disconnected: '+msg))
        self.clear_baseline();self.status.set('Disconnected.')
        if self.bridge:self.bridge.camera_disconnected()
    def resolution_changed(self):
        self.clear_baseline();self.status.set("Snapshot resolution changed. Capture & Scan.")
    def finish_preview(self,callback):
        self.stop_preview()
        if self.busy and self.busy_kind=='preview':
            self.root.after(25,callback);return True
        return False
    def toggle_af(self):
        if not self.camera:return
        if self.auto_focus.get():
            self.focused_this_still=False
            if not self.preview:self.autofocus()
        else:
            if self.busy:
                self.root.after(100,self.toggle_af);return
            if self.camera.continuous:self.work(self.camera.focus_off,lambda x:self.status.set(x));self.af_started=False
    def autofocus(self):
        if not self.camera:return
        if self.finish_preview(self.autofocus):return
        if not self.available():return
        self.status.set('Focusing at full resolution. Hold still...')
        def done(info):
            self.focused_this_still=True;self.af_started=('continuous=1' in info);self.start_preview();self.status.set(info)
        self.work(self.camera.focus,done)
    def open_controls(self):
        if not self.camera:messagebox.showinfo('Camera controls','Connect USB first.');return
        if self.controls_panel:self.controls_panel.window.lift();return
        self.controls_panel=CameraControls(self)
    def invalidate_camera_baseline(self):
        self.roi=None;self.focused_this_still=False;self.status.set('Adjusting sensor; next snapshot calibrates automatically.')
    def clear_baseline(self):
        self.base=None;self.base_status.set('AUTO BASELINE | no empty board');self.clear_results()
    def stop_preview(self):
        self.preview=False;self.preview_btn.configure(text='Start preview')
    def start_preview(self):
        if not self.camera:return
        self.preview=True;self.focus_state=None;self.stable=0;self.preview_last=0.;self.preview_fps=0.;self.preview_btn.configure(text='Stop preview')
        if self.preview_job is None:self.preview_tick()
    def toggle_preview(self):
        if not self.camera:messagebox.showinfo('Preview','Connect XIAO first.');return
        if self.preview:self.stop_preview()
        else:self.start_preview()
    def preview_tick(self):
        self.preview_job=None
        if not self.preview or not self.camera:return
        if not self.busy and not self.controls_pending():self.work(self.camera.preview_frame,self.preview_loaded,kind='preview')
        self.preview_job=self.root.after(20,self.preview_tick)
    def preview_loaded(self,im):
        if not self.preview:return
        now=time.monotonic()
        if self.preview_last:
            fps=1/max(.001,now-self.preview_last);self.preview_fps=.7*self.preview_fps+.3*fps if self.preview_fps else fps
        self.preview_last=now
        # Preview only: avoid rebuilding the results table for every delivered JPEG.
        if self.boxes or self.tag_box or self.selection is not None or self.board_map is not None:self.loaded(im)
        else:
            if self.frame and im.size!=self.frame.size:self.roi=None
            self.frame=im;self.draw()
        self.focus_state,shift=motion(im,self.focus_state)
        if shift<2.5:self.stable+=1
        else:
            self.stable=0
            if shift>5 and not self.camera.fast_focus:self.focused_this_still=False
        self.status.set(f'{im.width} x {im.height} | {self.preview_fps:.1f} delivered fps | '+('Steady' if self.stable>=3 else 'Hold still')+' | Capture & Scan for full resolution.')
        if self.auto_focus.get() and self.camera.continuous and self.stable>=3 and not self.focused_this_still:
            self.focused_this_still=True;self.status.set('Steady scene - running continuous autofocus...')
            def focused(info):
                self.af_started=('continuous=1' in info);self.status.set(info)
            def fail(msg):
                self.af_started=False;self.status.set('Autofocus: '+msg)
                # Do not rapidly retry unsupported sensor commands; user may Focus now.
            if not self.camera.fast_focus or not self.af_started:
                self.work(self.camera.focus_start,focused,fail,kind='preview')
    def loaded(self,im):
        self.rectifying=False;self.corners=[]
        if self.frame and im.size!=self.frame.size:self.roi=None
        self.frame=im;self.clear_results()
        self.status.set(f'{im.width} x {im.height} | Camera preview; detection runs only when requested.')
    def clear_results(self):
        self.board_map=None;self.geometry_image=None;self.grid_status.set('Grid map: ready for next snapshot.')
        self.boxes=[];self.selection=None;self.tag_box=None;self.tag_mode=False
        for row in self.table.get_children():self.table.delete(row)
        self.summary.set('No scan yet');self.detail.set('Capture & DETECT to locate and classify regions.');self.thumb.configure(image='');self.draw()
    def check_mode(self,mode):
        if self.model is None:
            messagebox.showinfo('Model','Wait for the built-in model to load, or repair Python dependencies.');return False
        if mode.startswith('Fixed') and self.base is None:
            messagebox.showinfo('Baseline','Capture the empty board first, or choose Direct photo mode.');return False
        return True
    def report(self,msg,p):
        if self.cancel_event.is_set():raise RuntimeError('Scan cancelled')
        self.q.put(('progress',msg,p))
    def cancel_scan(self):
        if self.busy:self.cancel_event.set();self.status.set('Cancelling after the current operation...')
    def scan_image(self,im,roi,mode,detailed,floor=.55,geometry=True,ref=None):
        if mode.startswith('Single'):
            box=roi or (0,0,*im.size)
            if self.memory:
                hit=self.memory.match(im.crop(box))
                if hit:
                    name,score=hit
                    return ([] if name==IGNORE else [Detection(box,Prediction(name,name,'Remembered tag',None,0,0,score))]),{'reason':'Single-part visual memory match'}
            # Preserve prior neural close-up mode. Load only on request.
            if not hasattr(self,'legacy'):self.legacy=NeuralModel()
            from refine import single
            pred=single(self.legacy,im,box,floor,detailed,self.report)
            return [Detection(box,pred)],{'reason':'Single component: adaptive verification; match floor '+str(round(floor*100))+'%'}
        m=None
        if geometry:
            result,m=registered_scan(im,self.context,roi,floor,self.report,self.memory)
            if result is not None:return result
            if ref is not None:m=map_board(im,ref)
            # An unresolved grid must not produce an apparently numbered map.
            self.report('Board layout not verified - using unregistered visual fallback',.25)
        if not hasattr(self,'legacy'):self.legacy=NeuralModel()
        if not hasattr(self.legacy,'locator'):self.legacy.locator=Locator(MODELS/'circuitcoach-yolo26n.onnx')
        ds,info=auto_scan(im,self.legacy,self.legacy.locator,roi,None,detailed,self.report,confidence_floor=floor,board_map=m,geometry_enabled=geometry)
        if self.memory:
            corrected=[]
            for d in ds:
                hit=self.memory.match(im.crop(d.box))
                if not hit:corrected.append(d)
                elif hit[0]!=IGNORE:corrected.append(Detection(d.box,Prediction(hit[0],hit[0],'Remembered tag',None,0,0,hit[1])))
            ds=corrected
        info['reason']='Unregistered visual fallback (no numbered grid) | '+info['reason']
        info['_geometry']=m;info['_overlay']=None
        return ds,info
    def scan_error(self,msg,automatic=False,circuit_scan=True):
        if self.bridge and circuit_scan:self.bridge.scan_failed(msg)
        self.status.set(msg);self.progress.set(0)
        if msg!='Scan cancelled' and not automatic:messagebox.showerror('Scan',msg)
    def capture_detect(self,automatic=False):
        if self.finish_preview(lambda:self.capture_detect(automatic)):return
        if not self.available() or not self.check_mode(self.mode.get()):return
        if not self.camera:messagebox.showinfo('USB','Connect your camera, or open a photo.');return
        self.stop_preview();roi=self.roi;old_size=self.frame.size if self.frame else None
        high=self.high_res.get();burst=int(self.burst.get());af=self.auto_focus.get();mode=self.mode.get();detail=self.detail_scan.get();floor=float(self.score_floor.get().rstrip('%'))/100;geom=self.geometry_on.get();ref=self.board_reference
        if self.bridge:self.bridge.scan_started(self.camera,high,mode,roi)
        self.clear_results();self.cancel_event.clear();self.progress.set(0);self.status.set('Focusing and capturing; hold steady...')
        def run():
            focus=''
            if af:
                try:
                    if self.camera.fast_focus:
                        focus=self.camera.focus_status() if self.af_started else self.camera.focus_start()
                        if 'continuous=1' not in focus:focus=self.camera.focus_start()
                    else:focus=self.camera.focus()
                except RuntimeError as e:focus='Focus warning: '+str(e)
            frames=[]
            for i in range(burst):
                self.report(f'Capturing full-resolution frame {i+1}/{burst}',.01)
                frames.append(self.camera.capture(high=high))
                if i+1<burst:time.sleep(.18)
            mapped=tuple(round(v*frames[0].size[i%2]/old_size[i%2]) for i,v in enumerate(roi)) if roi and old_size else roi
            im,q=best_frame(frames,mapped)
            self.report('Best frame selected from nine detail regions - beginning detection passes',.03)
            return im,self.scan_image(im,mapped,mode,detail,floor,geom,ref),q,focus,mapped,burst
        self.work(run,lambda result:self.scan_complete(result,automatic),lambda msg:self.scan_error(msg,automatic))
    def scan_complete(self,result,automatic=False):
        im,found,q,focus,roi,burst=result
        # Set frame first so scanned() does not rescale a mapped ROI.
        self.frame=im;self.roi=roi;self.scanned((im,found));self.progress.set(100)
        self.base_status.set('AUTO BASELINE | snapshot calibrated')
        warning=' | check glare/exposure' if q['clip']>.25 else ''
        self.quality_status.set(f'{im.width}x{im.height} | detail metric {q["sharpness"]:.0f} | best of {burst}'+warning)
        if focus:
            self.af_started=('continuous=1' in focus);self.status.set(self.status.get()+' | '+focus)
        if 0<found[1].get('pitch',0)<8:self.status.set(self.status.get()+' | Grid detail is small; bring the camera closer if possible.')
        if found[1].get('capped'):self.status.set(self.status.get()+' | Busy scene: proposal limit reached; select a smaller scan area for a second pass.')
        if self.auto_numbered.get() and not automatic and self.mode.get()=='Auto whole board':self.root.after(30,self.open_numbered_grid)
        if self.bridge:self.bridge.scan_finished(im,self.boxes,self.board_map)
    def image_path(self,title):
        return filedialog.askopenfilename(title=title,filetypes=[('Images','*.jpg *.jpeg *.png *.bmp *.webp'),('All files','*.*')])
    def update_grid_status(self,rejected=0):
        m=self.board_map
        if m is None:
            self.grid_status.set('Grid map: off or single-part mode.');return
        if isinstance(m,RegisteredBoard):
            self.grid_status.set(f'Shared grid: {m.reference} | {len(m.rails)} rail rows | {rejected} rejected proposals');return
        if not m.valid:
            self.grid_status.set('No reliable lattice found - normal detection fallback. '+m.reference);return
        self.grid_status.set(f'Unregistered lattice: {len(m.holes)} candidates. Numbered layout needs verification in Grid & pins.')
    def save_full_photo(self):
        if self.finish_preview(self.save_full_photo):return
        if not self.available() or self.frame is None:return
        path=filedialog.asksaveasfilename(parent=self.root,defaultextension='.png',filetypes=[('PNG image (lossless)','*.png'),('JPEG','*.jpg')])
        if not path:return
        try:
            self.frame.save(path)
            self.status.set(f'Saved original oriented snapshot ({self.frame.width} x {self.frame.height}). You can use it as an earlier pin image.')
        except Exception as e:messagebox.showerror('Save photo',str(e),parent=self.root)
    def open_numbered_grid(self):
        if self.finish_preview(self.open_numbered_grid):return
        if not self.available():return
        from grid_workbench import GridWorkbench
        from pin_mapping import Region
        regions=[Region(f'C{i+1}',d.prediction.label or 'Unknown',tuple(d.box),'Detector' if d.prediction.label else 'Uncertain detector region',wire_tips=d.wire_tips) for i,d in enumerate(self.boxes)]
        im=self.frame.copy() if self.frame is not None else None
        obs=self.board_map.holes.copy() if self.board_map is not None else None
        reg=self.board_map.reg if isinstance(self.board_map,RegisteredBoard) else None
        grid=None
        if self.numbered_window is not None and self.numbered_window.winfo_exists():
            w=self.numbered_workbench;self.numbered_window.lift()
            if w.busy:return
            if im is not None:
                try:
                    w.set_image(im,obs,regions,registration=reg)
                    if w.marker:w.fit_tags()
                    elif w.result is None:w.suggest()
                    grid=w
                except Exception as e:messagebox.showerror('Grid calibration',str(e))
        else:
            self.numbered_window=tk.Toplevel(self.root)
            self.numbered_workbench=GridWorkbench(self.numbered_window,im,obs,regions,registration=reg)
            grid=self.numbered_workbench
        if self.bridge and grid:self.bridge.grid_opened(grid,self.frame)
    def map_photo(self):
        self.load_map_photo(False)
    def reference_photo(self):
        self.load_map_photo(True)
    def load_map_photo(self,as_reference):
        if self.finish_preview(lambda:self.load_map_photo(as_reference)):return
        if not self.available():return
        path=self.image_path('Select a clear empty breadboard (same camera view for reference)' if as_reference else 'Select any breadboard photo to trace')
        if not path:return
        self.stop_preview();self.status.set('Tracing visible hole lattice...')
        def run():
            im=open_image(path);m=map_board(im) if as_reference else register_board(im)
            return im,m,m.overlay(im) if m.valid else None
        def done(result):
            im,m,overlay=result
            self.frame=im;self.roi=None;self.clear_results()
            self.board_map=m;self.geometry_image=overlay
            if as_reference and m.valid:self.board_reference=Reference(im.copy(),m);m.reference='Reference loaded for this session'
            elif as_reference:self.status.set('No usable lattice - reference not changed.')
            self.update_grid_status();self.draw()
            self.status.set('Grid mapping finished. Rescan snapshot to detect parts.' if m.valid else 'No reliable lattice found; try a clearer overhead view.')
        self.work(run,done,lambda msg:self.scan_error(msg,circuit_scan=False))
    def clear_reference(self):
        if not self.available():return
        self.board_reference=None
        self.grid_status.set('Reference cleared. Automatic geometry remains active.')
    def export_map(self):
        if not self.available() or self.board_map is None or not self.board_map.valid:
            messagebox.showinfo('Grid map','Map a breadboard or scan a board first.');return
        path=filedialog.asksaveasfilename(title='Export grid overlay',defaultextension='.png',filetypes=[('PNG','*.png')])
        if not path:return
        try:
            self.board_map.overlay(self.frame).save(path)
            Path(path).with_suffix('.json').write_text(json.dumps(self.board_map.export(),indent=2))
            self.status.set('Exported PNG traces and JSON geometry (visual only).')
        except Exception as e:messagebox.showerror('Export map',str(e))
    def open_photo(self,path=None):
        if self.finish_preview(lambda:self.open_photo(path)):return
        if not self.available() or not self.check_mode(self.mode.get()):return
        path=path or self.image_path('Open populated board photo')
        if not path:return
        self.roi=None;self.clear_results();self.cancel_event.clear();self.progress.set(0);mode=self.mode.get();detail=self.detail_scan.get();floor=float(self.score_floor.get().rstrip('%'))/100;geom=self.geometry_on.get();ref=self.board_reference
        if self.bridge:self.bridge.scan_started(None,None,mode,None)
        def run():
            im=open_image(path)
            return im,self.scan_image(im,None,mode,detail,floor,geom,ref),metric(im),'',None,1
        self.work(run,self.scan_complete,self.scan_error)
    def detect_current(self):
        if self.finish_preview(self.detect_current):return
        if not self.available() or not self.check_mode(self.mode.get()) or self.frame is None:return
        im=self.frame;roi=self.roi;mode=self.mode.get();detail=self.detail_scan.get();floor=float(self.score_floor.get().rstrip('%'))/100;geom=self.geometry_on.get();ref=self.board_reference
        self.clear_results();self.cancel_event.clear();self.progress.set(0)
        if self.bridge:self.bridge.scan_started(None,None,mode,roi)
        self.work(lambda:(im,self.scan_image(im,roi,mode,detail,floor,geom,ref),metric(im,roi),'',roi,1),self.scan_complete,self.scan_error)
    def scanned(self,result):
        self.rectifying=False;self.corners=[];self.tag_box=None
        new_frame,(self.boxes,info)=result
        if self.frame and self.roi and self.frame.size!=new_frame.size:
            self.roi=tuple(round(v*new_frame.size[i%2]/self.frame.size[i%2]) for i,v in enumerate(self.roi))
        self.frame=new_frame
        self.board_map=info.get('_geometry');self.geometry_image=info.get('_overlay');self.update_grid_status(info.get('structural_rejected',0))
        passed=sum(d.prediction.label is not None for d in self.boxes)
        counts=Counter(d.prediction.label for d in self.boxes if d.prediction.label)
        self.summary.set(f'{len(self.boxes)} region(s)  |  {passed} model match(es)\n'+
                         (' | '.join(f'{k}: {v}' for k,v in sorted(counts.items())) or 'No class labels passed.'))
        for item in self.table.get_children():self.table.delete(item)
        for i,d in enumerate(self.boxes):
            p=d.prediction
            self.table.insert('','end',iid=str(i),text=str(i+1),values=(p.label or ('Unknown - '+p.candidate if p.candidate else 'Unknown'),p.state))
        self.selection=None;self.thumb.configure(image='');self.detail.set('Click a row or box to inspect the visual match and uncertainty, or tag a missed component.')
        self.status.set(info['reason'].replace('•','|')+' | '+('Model loaded' if self.model else 'No learned model: regions only.'))
        self.draw()
    def rectify_start(self):
        if self.finish_preview(self.rectify_start):return
        if not self.available() or self.frame is None:return
        self.rectifying=True;self.corners=[];self.roi_mode=False;self.roi=None;self.clear_results()
        self.status.set('Click four corners of a single board: TOP LEFT, TOP RIGHT, BOTTOM RIGHT, BOTTOM LEFT.')
    def rectify_finish(self):
        a,b,c,d=self.corners
        self.rectifying=False;self.corners=[]
        # Preserve actual pixel detail; the transform does not create extra detail.
        w=round(max(math.dist(a,b),math.dist(d,c)));h=round(max(math.dist(a,d),math.dist(b,c)))
        if min(w,h)<48:self.status.set('Invalid corners. Select four corners around a whole board.');self.draw();return
        k=min(1,3000/max(w,h));w,h=max(48,round(w*k)),max(48,round(h*k))
        # PIL QUAD order is upper-left, lower-left, lower-right, upper-right.
        quad=tuple(v for pt in (a,d,c,b) for v in pt)
        self.frame=self.frame.transform((w,h),Image.Transform.QUAD,quad,Image.Resampling.BICUBIC)
        self.base=None;self.roi=None;self.mode.set('Auto whole board')
        self.base_status.set('RECTIFIED PHOTO - no baseline');self.status.set('Board straightened. Click Detect current photo.')
        self.clear_results()
    def set_roi(self):
        if self.finish_preview(self.set_roi):return
        if not self.available():return
        if self.frame is None:return
        self.stop_preview();self.rectifying=False;self.corners=[];self.roi_mode=True;self.tag_mode=False;self.status.set('Drag around the board on the image.')
    def clear_roi(self):
        if not self.available():return
        self.roi=None;self.roi_mode=False;self.clear_results()
    def draw(self):
        c=self.canvas;c.delete('all')
        if not self.frame:return
        w,h=self.frame.size;W,H=max(1,c.winfo_width()),max(1,c.winfo_height());self.scale=min(W/w,H/h)
        self.ox=(W-w*self.scale)/2;self.oy=(H-h*self.scale)/2
        source=self.geometry_image if self.show_grid.get() and self.geometry_image is not None else self.frame
        im=source.resize((max(1,int(w*self.scale)),max(1,int(h*self.scale))),Image.Resampling.BILINEAR)
        self.tkimage=ImageTk.PhotoImage(im);c.create_image(self.ox,self.oy,image=self.tkimage,anchor='nw')
        def bounds(b):return tuple((self.ox if i%2==0 else self.oy)+v*self.scale for i,v in enumerate(b))
        if self.roi:c.create_rectangle(*bounds(self.roi),outline='#23a9f2',width=2)
        for i,(x,y) in enumerate(self.corners):
            xx=self.ox+x*self.scale;yy=self.oy+y*self.scale
            c.create_oval(xx-5,yy-5,xx+5,yy+5,fill='#23a9f2');c.create_text(xx+8,yy,text=str(i+1),fill='white',anchor='w')
        if self.tag_box:c.create_rectangle(*bounds(self.tag_box),outline='#ffbf45',width=3)
        for i,d in enumerate(self.boxes):
            p=d.prediction;b=bounds(d.box);color='#4ae2a1' if p.label else '#ffbf45'
            c.create_rectangle(*b,outline=color,width=3 if self.selection==i else 2)
            label=f'{i+1}  {p.label or "Review"}' if self.selection==i else str(i+1)
            tag=c.create_text(b[0]+3,b[1]-3,text=label,fill='#101c29',font=('Segoe UI',10,'bold'),anchor='sw')
            bb=c.bbox(tag)
            if bb:
                bg=c.create_rectangle(*bb,fill=color,outline=color);c.tag_lower(bg,tag)
    def coord(self,x,y):
        w,h=self.frame.size;return max(0,min(w,round((x-self.ox)/self.scale))),max(0,min(h,round((y-self.oy)/self.scale)))
    def down(self,e):
        if self.frame and self.available() and not self.preview:self.drag=(e.x,e.y)
    def move(self,e):
        if self.drag and (self.roi_mode or self.tag_mode):
            self.canvas.delete('drag');self.canvas.create_rectangle(*self.drag,e.x,e.y,outline='#23a9f2',width=2,tags='drag')
    def up(self,e):
        if self.drag is None or self.frame is None:return
        x,y=self.drag;self.drag=None;self.canvas.delete('drag')
        a,b=self.coord(x,y),self.coord(e.x,e.y)
        if self.rectifying:
            self.corners.append(b)
            if len(self.corners)==4:self.rectify_finish()
            else:self.draw();self.status.set('Select corner '+str(len(self.corners)+1)+' of 4.')
            return
        if self.roi_mode or self.tag_mode:
            box=(min(a[0],b[0]),min(a[1],b[1]),max(a[0],b[0]),max(a[1],b[1]))
            if self.tag_mode:
                if min(box[2]-box[0],box[3]-box[1])>=6:
                    self.tag_box=box;self.tag_mode=False;self.selection=None
                    self.tag_label.set('');self.detail.set('Missed part selected. Enter its name, then Remember label.');self.draw()
                    thumb=self.frame.crop(box);thumb.thumbnail((245,110));self.tkthumb=ImageTk.PhotoImage(thumb);self.thumb.configure(image=self.tkthumb)
                return
            if min(box[2]-box[0],box[3]-box[1])>=48:
                self.roi=box;self.roi_mode=False;self.clear_results();self.status.set('Scan area set. Detect again.')
            return
        if abs(x-e.x)<6 and abs(y-e.y)<6:
            for i,d in enumerate(self.boxes):
                l,t,r,bottom=d.box
                if l<=b[0]<=r and t<=b[1]<=bottom:
                    self.table.selection_set(str(i));self.table.see(str(i));self.inspect(i);break
    def table_select(self,event=None):
        s=self.table.selection()
        if s and int(s[0])<len(self.boxes):self.inspect(int(s[0]))
    def inspect(self,i):
        self.selection=i;self.tag_box=None;d=self.boxes[i];p=d.prediction;self.tag_label.set(p.label or p.candidate or '')
        crop=self.frame.crop(d.box);crop.thumbnail((245,110));self.tkthumb=ImageTk.PhotoImage(crop);self.thumb.configure(image=self.tkthumb)
        msg=f'Region {i+1}  |  {p.state}\n'
        if p.candidate:
            msg+=f'Closest class: {p.candidate}'
            if p.score is not None:
                msg+=f'\nModel score: {100*p.score:.1f}% | margin {100*p.margin:.1f} points\nScore is not a calibrated probability of correctness.'
            elif p.distance is not None:
                msg+=f'\nDistance {p.distance:.3f} / margin {p.margin:.3f}\nDistinct source groups: {p.groups}.'
        else:msg+='No class inferred.'
        if not p.label:msg+='\nNot accepted as an identification.'
        self.detail.set(msg);self.draw()
    def start_tag(self):
        if self.finish_preview(self.start_tag):return
        if not self.available() or self.frame is None:return
        self.tag_mode=True;self.roi_mode=False;self.rectifying=False;self.tag_box=None;self.selection=None
        self.status.set('Drag tightly around the missed component body, then enter a label.')
    def update_memory_label(self):
        if self.memory is not None:self.mem_status.set(f'{len(self.memory.labels)//3} remembered tags')
    def remember(self):
        if not self.available() or self.preview or self.frame is None or self.model is None:return
        if self.memory is None:messagebox.showerror('Memory',self.memory_error or 'Unavailable');return
        box=self.tag_box or (self.boxes[self.selection].box if self.selection is not None else None)
        if box is None:messagebox.showinfo('Memory','Select a result or use Tag missed part.');return
        label=self.tag_label.get().strip()
        if not label or len(label)>80:return
        im=self.frame;idx=self.selection
        def run():
            self.memory.add(label,im.crop(box))
        def done(_):
            ds=list(self.boxes)
            if idx is not None:ds.pop(idx)
            if label!=IGNORE:ds.append(Detection(box,Prediction(label,label,'User confirmed',None,0,0,None)))
            self.scanned((im,(ds,{'reason':'Label remembered locally. Similar visual crops can match on future scans.','_geometry':self.board_map,'_overlay':self.geometry_image})))
            self.tag_box=None;self.update_memory_label();self.draw()
            if self.bridge:self.bridge.labels_changed(im,ds)
        self.work(run,done)
    def clear_memory(self):
        if not self.available() or not self.memory:return
        if messagebox.askyesno('Delete tags','Delete all saved correction embeddings and labels?'):
            try:self.memory.clear();self.update_memory_label()
            except OSError as e:messagebox.showerror('Memory',str(e))
    def close(self):
        self.stop_preview()
        if self.busy and not messagebox.askyesno('Exit','Operation running. Exit anyway?'):return
        if self.camera and not self.busy:self.camera.close()
        self.root.destroy()
if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
