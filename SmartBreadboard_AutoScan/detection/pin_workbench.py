"""Tk review workbench. Always operates on a frozen image and confirmed board map."""
import tkinter as tk
from tkinter import ttk, messagebox, filedialog, simpledialog
from pathlib import Path
from PIL import ImageTk, Image
import numpy as np
import threading,queue,json
from pin_mapping import Region,PinMapper,sites_from_registration,overlay,export_map,package

class PinWorkbench:
    def __init__(self,root,image,registration,regions):
        self.on_results=None
        self.root=root;self.root.title('EPS V16.1 | Adaptive lead & pin mapping');root.geometry('1300x850');root.minsize(870,620)
        self.image=image.copy().convert('RGB');self.reg=registration;self.sites=sites_from_registration(registration)
        self.regions=list(regions);self.results=[];self.reference=None;self.current=None;self.mode=None;self.start=None;self.clicks=[];self.busy=False;self.q=queue.Queue();self.zoom=1.;self.pan=np.array([0.,0.]);self.drag=None
        self.status=tk.StringVar(value='Frozen image; select a component row. Automatically detected regions are imported when available.')
        self.detail=tk.StringVar(value='Strong proposals are visual hypotheses, not verified connections.')
        self.show_all=tk.BooleanVar(value=False);self.pkg=tk.StringVar(value='Auto')
        top=ttk.Frame(root,padding=9);top.pack(fill='x')
        ttk.Label(top,text='V16.1  •  Adaptive lead & pin mapping',font=('Segoe UI',16,'bold')).pack(side='left')
        ttk.Button(top,text='Analyse all components',command=self.analyse).pack(side='right')
        commands=ttk.Frame(root,padding=5);commands.pack(fill='x')
        for i,(title,fn) in enumerate([('Add body region',self.add),('Edit selected body',self.edit),('Remove region',self.remove),('Set package',self.override),('Select holes manually',self.manual),('Use proposal for review',self.accept),('Clear review',self.clear),('Export JSON & PNG',self.export)]):
            ttk.Button(commands,text=title,command=fn).grid(row=i//4,column=i%4,sticky='ew',padx=2,pady=2)
        for i in range(4):commands.columnconfigure(i,weight=1)
        opts=ttk.Frame(root,padding=(8,2));opts.pack(fill='x')
        ttk.Label(opts,text='Package override:').pack(side='left');ttk.Combobox(opts,textvariable=self.pkg,values=['Auto','Axial 2','Radial 2','Radial 3','DIP','Manual'],state='readonly',width=13).pack(side='left',padx=3)
        ttk.Checkbutton(opts,text='Show all proposals',variable=self.show_all,command=self.draw).pack(side='left',padx=8)
        ttk.Button(opts,text='Fit image',command=self.fit).pack(side='left')
        ttk.Button(opts,text='Load earlier photo',command=self.load_reference).pack(side='left',padx=2)
        ttk.Button(opts,text='Clear earlier',command=self.clear_reference).pack(side='left',padx=2)
        ttk.Label(root,text='Mouse wheel: zoom • right drag: pan • click / drag as requested',padding=(6,2)).pack(fill='x')
        ttk.Label(root,textvariable=self.status,wraplength=1170,padding=6,foreground='#205a80').pack(fill='x')
        panes=ttk.Panedwindow(root,orient='horizontal');panes.pack(fill='both',expand=True,padx=8,pady=4)
        left=ttk.Frame(panes);right=ttk.Frame(panes,width=340);panes.add(left,weight=4);panes.add(right,weight=1)
        self.canvas=tk.Canvas(left,bg='#16222c',highlightthickness=0,cursor='crosshair');self.canvas.pack(fill='both',expand=True)
        self.canvas.bind('<Configure>',lambda e:self.draw());self.canvas.bind('<ButtonPress-1>',self.down);self.canvas.bind('<B1-Motion>',self.move);self.canvas.bind('<ButtonRelease-1>',self.up)
        self.canvas.bind('<MouseWheel>',self.wheel);self.canvas.bind('<Button-4>',lambda e:self.wheel(e,1));self.canvas.bind('<Button-5>',lambda e:self.wheel(e,-1))
        self.canvas.bind('<ButtonPress-3>',lambda e:setattr(self,'drag',np.array([e.x,e.y])));self.canvas.bind('<B3-Motion>',self.pan_move)
        self.canvas.bind('<ButtonRelease-3>',lambda e:setattr(self,'drag',None))
        self.table=ttk.Treeview(right,columns=('part','state'),show='headings',height=9,selectmode='browse');self.table.heading('part',text='Component');self.table.heading('state',text='Pin status');self.table.column('part',width=175);self.table.column('state',width=150);self.table.pack(fill='x')
        self.table.bind('<<TreeviewSelect>>',self.select)
        self.info=tk.Text(right,height=18,wrap='word',font=('Segoe UI',10));self.info.pack(fill='both',expand=True);self.info.configure(state='disabled')
        ttk.Label(root,text='Green: strong visual proposal | Amber: review candidate | Blue: user-reviewed selection | Red: unresolved. No electrical continuity inferred.',padding=6,wraplength=1180).pack(fill='x')
        self.root.after(70,self.poll);self.fill()
        if self.regions:self.root.after(150,self.analyse)
    def idle(self):
        if self.busy: self.status.set('Analysis is running. Please wait.');return False
        return True
    def fill(self):
        for row in self.table.get_children():self.table.delete(row)
        d={r['id']:r for r in self.results}
        for r in self.regions:
            t=d.get(r.id);state=t['status'] if t else 'Not analysed'
            self.table.insert('', 'end',iid=r.id,values=(r.id+' · '+r.label,state))
        if self.current not in [r.id for r in self.regions]:self.current=self.regions[0].id if self.regions else None
        if self.current:self.table.selection_set(self.current)
        self.inspect();self.draw()
        if self.on_results:self.on_results(self.results)
    def select(self,e=None):
        if self.mode=='holes':
            if self.current and self.table.selection()!=(self.current,):self.table.selection_set(self.current)
            return
        s=self.table.selection();self.current=s[0] if s else None
        if self.current:
            r=next(x for x in self.regions if x.id==self.current);self.pkg.set(r.package)
        self.inspect();self.draw()
    def inspect(self):
        r=next((x for x in self.results if x['id']==self.current),None)
        text='Select or add a component region. Tight boxes should contain only the component body, not its leads.'
        if r:
            text=f"{r['id']} — {r['label']}\nPackage: {r['package']}\nStatus: {r['status']}\n{r['reason']}\n\n"
            if r['manual_sites']:text+='Reviewed locations: '+', '.join(r['manual_sites'])+'\n'
            if r['proposed_sites']:text+='Best hypothesis: '+', '.join(r['proposed_sites'])+'\n'
            if 'rank_score' in r:text+=f"Rank score {r['rank_score']:.3f}; separation {r['rank_margin']:.3f}\nNot a probability.\n"
            for i,opt in enumerate(r['options'],1):text+=f"\nOption {i}: {', '.join(opt['sites'])} ({opt['score']:.3f})"
            for pin in r.get('pin_evidence',[]):text+=f"\n{pin['site']}: {pin['basis']}"
            for opt in r.get('geometry_options',[]):text+='\nGeometry only (not a connection): '+', '.join(opt['sites'])
            if r.get('partial_sites') and not r['proposed_sites']:text+='\nPartial visible candidates (not a full assignment): '+', '.join(e['site'] for e in r['partial_sites'])
            if r.get('local_pixels_per_pitch'):text+=f"\nLocal resolution: {r['local_pixels_per_pitch']:.1f} px/pitch; nominal 0.5 mm lead: {r['nominal_half_mm_lead_pixels']:.1f} px."
            if r.get('ranker_warning'):text+='\n'+r['ranker_warning']
            if r.get('resolution_warning'):text+='\n'+r['resolution_warning']
            if r.get('projection_ambiguity'):text+='\n'+r['projection_ambiguity']
            if r.get('earlier_snapshot'):text+='\nEarlier-frame evidence used; inspect actual holes.'
            if r['evidence_sites']:text+='\n\nLead candidates (site, evidence score):\n'+ '\n'.join(f"{e['site']}: {e['score']:.2f} | lead {e['support']:.2f} | hole novelty {e.get('hole_novelty',0):.2f} | {e.get('basis','traced')}" for e in r['evidence_sites'])
        self.info.configure(state='normal');self.info.delete('1.0','end');self.info.insert('end',text);self.info.configure(state='disabled')
    def load_reference(self):
        if not self.idle():return
        p=filedialog.askopenfilename(parent=self.root,filetypes=[('Images','*.jpg *.jpeg *.png *.bmp *.webp')])
        if not p:return
        try:
            from PIL import ImageOps
            im=ImageOps.exif_transpose(Image.open(p)).convert('RGB')
            if im.size!=self.image.size:raise ValueError('Earlier image must have same dimensions and orientation.')
            self.reference=im
            self.results=[x for x in self.results if x['status']=='Manual review'];self.fill()
            self.status.set('Earlier photo loaded. Run Analyse all components to check alignment and compare changed apertures.')
        except Exception as e:messagebox.showerror('Earlier image',str(e),parent=self.root)
    def clear_reference(self):
        if not self.idle():return
        self.reference=None;self.results=[x for x in self.results if x['status']=='Manual review'];self.fill();self.status.set('Earlier photo cleared. Reanalyse.')
    def analyse(self):
        if not self.idle():return
        if not self.regions:self.status.set('No body boxes. Add body regions or return to the detector to run component recognition.');return
        self.mode=None;self.busy=True;self.status.set('Tracing lead centrelines and ranking candidate insertion holes…')
        regions=self.regions.copy();reviewed={r['id']:r for r in self.results if r['status']=='Manual review'}
        def run():
            try:
                m=PinMapper(self.image,self.reg,regions,self.reference);out=m.run()
                for k,r in enumerate(out):
                    if r['id'] in reviewed and r['box']==reviewed[r['id']]['box'] and r['package']==reviewed[r['id']]['package']:out[k]=reviewed[r['id']]
                occupied={i for x in out if x['status']=='Manual review' for i in x['manual_sites']}
                for x in out:
                    if x['status']=='Strong proposal' and set(x['proposed_sites'])&occupied:x['status']='Review candidate';x['reason']='Conflicts with user-reviewed site.'
                self.q.put(('done',out))
            except Exception as e:self.q.put(('error',str(e)))
        threading.Thread(target=run,daemon=True).start()
    def poll(self):
        try:
            kind,x=self.q.get_nowait();self.busy=False
            if kind=='done':
                self.results=x;self.fill();self.status.set(f"Mapped {len(x)} regions: {sum(r['status']=='Strong proposal' for r in x)} strong, {sum(r['status']=='Review candidate' for r in x)} review, {sum(r['status']=='Unresolved' for r in x)} unresolved, {sum(r['status']=='Manual review' for r in x)} reviewed.")
            else:self.status.set('Analysis failed: '+x)
        except queue.Empty:pass
        if self.root.winfo_exists():self.root.after(70,self.poll)
    def fit(self):self.zoom=1.;self.pan=np.array([0.,0.]);self.draw()
    def wheel(self,e,d=None):
        if self.mode in ('add','edit') and self.start is not None:return
        self.zoom=float(np.clip(self.zoom*(1.2 if (d if d is not None else e.delta)>0 else 1/1.2),1,6));self.draw()
    def pan_move(self,e):
        if self.drag is None:return
        p=np.array([e.x,e.y]);self.pan+=p-self.drag;self.drag=p;self.draw()
    def draw(self):
        self.canvas.delete('all');w=self.canvas.winfo_width();h=self.canvas.winfo_height()
        if w<5 or h<5:return
        im=overlay(self.image,self.sites,self.results,self.current,self.show_all.get())
        sc=min(w/im.width,h/im.height)*self.zoom;self.scale=sc
        ww,hh=int(im.width*sc),int(im.height*sc);self.offset=np.array([(w-ww)/2,(h-hh)/2])+self.pan
        # Crop before resize when zoomed to keep memory bounded.
        x0=max(0,int(-self.offset[0]/sc));y0=max(0,int(-self.offset[1]/sc));x1=min(im.width,int((w-self.offset[0])/sc)+1);y1=min(im.height,int((h-self.offset[1])/sc)+1)
        if x1>x0 and y1>y0:
            crop=im.crop((x0,y0,x1,y1));self.tk=ImageTk.PhotoImage(crop.resize((max(1,int(crop.width*sc)),max(1,int(crop.height*sc))),Image.Resampling.BILINEAR));p=self.offset+[x0*sc,y0*sc];self.canvas.create_image(*p,anchor='nw',image=self.tk)
        for r in self.regions:
            if r.id==self.current and not any(x['id']==r.id for x in self.results):
                a=np.array(r.box[:2])*sc+self.offset;b=np.array(r.box[2:])*sc+self.offset;self.canvas.create_rectangle(*a,*b,outline='#ffbd45',width=2)
        if self.mode=='holes':
            for s in self.sites:
                p=np.array(s.xy)*sc+self.offset;rad=4 if s.id in self.clicks else 2
                if 0<=p[0]<w and 0<=p[1]<h:self.canvas.create_oval(p[0]-rad,p[1]-rad,p[0]+rad,p[1]+rad,outline='#5cd4ff' if s.id in self.clicks else '#ffbf55')
    def point(self,e):return np.clip((np.array([e.x,e.y])-self.offset)/self.scale,[0,0],self.image.size)
    def add(self):
        if not self.idle():return
        self.mode='add';self.start=None;self.status.set('Drag a tight rectangle around the component BODY. Exclude leads and wires.')
    def edit(self):
        if not self.idle() or not self.current:return
        self.mode='edit';self.start=None;self.status.set('Drag a corrected tight body rectangle.')
    def down(self,e):
        if not self.idle() or not hasattr(self,'scale'):return
        if self.mode in ('add','edit'):self.start=self.point(e);return
        if self.mode=='holes':
            p=self.point(e);dist=np.linalg.norm(np.array([s.xy for s in self.sites])-p,axis=1);k=int(np.argmin(dist))
            # Require a nearby site; never silently snap a remote click.
            if dist[k]>max(4,self.image.width/350):self.status.set('Click closer to a grid hole, or zoom in.');return
            id=self.sites[k].id
            if id in self.clicks:self.clicks.remove(id)
            else:self.clicks.append(id)
            self.status.set('Selected: '+', '.join(self.clicks)+' — click Select holes manually again to finish.');self.draw()
    def move(self,e):
        if self.start is None:return
        self.canvas.delete('drag');p=self.start*self.scale+self.offset;self.canvas.create_rectangle(*p,e.x,e.y,outline='#5cd4ff',width=2,tags='drag')
    def up(self,e):
        if self.start is None:return
        p=self.point(e);a=np.minimum(p,self.start);b=np.maximum(p,self.start);self.start=None;self.canvas.delete('drag')
        if min(b-a)<7:return
        box=tuple(np.r_[a,b].astype(int));mode=self.mode;self.mode=None
        if mode=='add':
            label=simpledialog.askstring('Component label','Enter component class (e.g. Resistor, LED, DIP integrated circuit or Unknown):',parent=self.root)
            if not label:return
            k=1
            while f'C{k}' in {r.id for r in self.regions}:k+=1
            self.current=f'C{k}';self.regions.append(Region(self.current,label.strip(),box,'User body region'))
        else:
            self.regions=[Region(r.id,r.label,box,r.source,r.package) if r.id==self.current else r for r in self.regions]
        self.results=[r for r in self.results if r['id']!=self.current and r['status']=='Manual review'];self.fill();self.status.set('Region updated. Analyse all components again.')
    def remove(self):
        if not self.idle() or not self.current:return
        self.regions=[r for r in self.regions if r.id!=self.current];self.results=[r for r in self.results if r['id']!=self.current and r['status']=='Manual review'];self.current=None;self.fill();self.status.set('Region removed. Reanalyse remaining regions.')
    def override(self):
        if not self.idle() or not self.current:return
        self.regions=[Region(r.id,r.label,r.box,r.source,self.pkg.get()) if r.id==self.current else r for r in self.regions]
        self.results=[r for r in self.results if r['id']!=self.current and r['status']=='Manual review'];self.fill();self.status.set('Package changed. Reanalyse.')
    def manual_record(self,ids):
        reg=next(r for r in self.regions if r.id==self.current)
        other={i for x in self.results if x['id']!=self.current and x['status']=='Manual review' for i in x['manual_sites']}
        if other.intersection(ids):
            messagebox.showwarning('Conflicting selection','Another reviewed component already claims '+', '.join(sorted(other.intersection(ids)))+'. Resolve the other review first.',parent=self.root);return
        old=next((x for x in self.results if x['id']==self.current),None)
        r=dict(old) if old else {'id':reg.id,'label':reg.label,'source':reg.source,'box':list(reg.box),'package':package(reg.label,reg.package),'proposed_sites':[],'options':[],'evidence_sites':[]}
        expected={'Axial 2':2,'Radial 2':2,'Radial 3':3}.get(r['package'])
        if expected and len(ids)!=expected and not messagebox.askyesno('Partial selection',f'Expected {expected} pins but selected {len(ids)}. Record a partial user review?',parent=self.root):return
        r['manual_sites']=list(ids);r['status']='Manual review';r['reason']='User selected/reviewed locations; not verified electrically. Rail IDs remain provisional.'
        if old:self.results=[r if x['id']==r['id'] else x for x in self.results]
        else:self.results.append(r)
        for x in self.results:
            if x['id']!=r['id'] and x['status']=='Strong proposal' and set(x['proposed_sites'])&set(ids):x['status']='Review candidate';x['reason']='Conflicts with a user-reviewed physical site.'
        self.mode=None;self.fill();self.status.set('Manual review saved in session; export explicitly if needed.')
    def manual(self):
        if not self.idle() or not self.current:return
        if self.mode=='holes':
            if not self.clicks:return
            if messagebox.askyesno('Review selection','Record these user-selected locations?\n'+', '.join(self.clicks)+'\nThis does not verify electrical contact.',parent=self.root):self.manual_record(self.clicks)
            return
        self.mode='holes';self.clicks=[];self.status.set('Click actual insertion holes in the frozen image (zoom in). Click this button again to finish.');self.draw()
    def accept(self):
        if not self.idle():return
        r=next((x for x in self.results if x['id']==self.current),None)
        if not r or not r['proposed_sites']:return
        if messagebox.askyesno('Review visual proposal','Have you visually checked each proposed insertion site?\n'+', '.join(r['proposed_sites'])+'\nNo electrical verification is performed.',parent=self.root):self.manual_record(r['proposed_sites'])
    def clear(self):
        if not self.idle():return
        self.results=[r for r in self.results if r['id']!=self.current];self.fill();self.status.set('Review cleared. Reanalyse to generate proposals.')
    def export(self):
        if not self.idle():return
        f=filedialog.asksaveasfilename(parent=self.root,defaultextension='.json',filetypes=[('Pin evidence JSON','*.json')])
        if not f:return
        try:
            # Preserve unanalysed regions, rather than silently disappearing.
            seen={r['id'] for r in self.results}
            records=self.results+[{'id':r.id,'label':r.label,'source':r.source,'box':list(r.box),'package':package(r.label,r.package),'status':'Not analysed','reason':'No pin analysis yet','proposed_sites':[],'manual_sites':[],'options':[],'evidence_sites':[]} for r in self.regions if r.id not in seen]
            p=Path(f);p.write_text(json.dumps(export_map(self.reg,records),indent=2));overlay(self.image,self.sites,records,show_all=True).save(p.with_suffix('.png'));self.status.set('Exported proposals and overlay. No schematic generated.')
        except Exception as e:messagebox.showerror('Export',str(e),parent=self.root)
