"""跑步机视觉接触标注。只读视频、质量清单与显示时间戳，不读算法预测。"""
import csv
import hashlib
import json
import os
import threading
import time
import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import ttk, messagebox

import cv2

from PIL import Image, ImageTk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
OUT = DATA / 'annotations' / 'treadmill'
LABEL = {'L':'左脚', 'R':'右脚', 'X':'侧别不明', 'U':'接触存疑'}
VIEW = {'front':'正面', 'back':'后面', 'side':'侧面'}
NAVY, INK, TEAL, BG = '#142c42', '#20394d', '#00776c', '#edf2f5'


def read_csv(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def clips():
    items = read_csv(DATA/'treadmill_quality.csv')
    times = read_csv(DATA/'treadmill_timestamps.csv')
    for item in items:
        rows = [r for r in times if r['number']==item['number']]
        if [int(r['frame_index']) for r in rows] != list(range(int(item['decoded']))):
            raise ValueError('帧编号不连续')
        item['times'] = [float(r['time_ms']) for r in rows]
    return items


def load_frames(meta, frames, stop):
    """顺序解码避免 HEVC 按关键帧跳转时错位。只缓存当前片段的高质量预览。"""
    path = DATA/'raw/treadmill'/(meta['video']+'.mp4')
    if hashlib.sha256(path.read_bytes()).hexdigest()!=meta['sha256']:
        raise ValueError('视频已改变，请重新核对数据清单')
    cap = cv2.VideoCapture(str(path))
    try:
        while not stop.is_set():
            ok, frame = cap.read()
            if not ok:
                break
            ok, encoded = cv2.imencode('.jpg',frame,[cv2.IMWRITE_JPEG_QUALITY,96])
            if not ok:
                raise ValueError('预览生成失败')
            frames.append(encoded)
        if not stop.is_set() and len(frames)!=len(meta['times']):
            raise ValueError('视频帧数与时间戳不一致')
    finally:
        cap.release()


def compare(a,b,tol=2):
    """按时间顺序一对一配对。同侧偏差超过容差、未知或存疑事件进入复核。"""
    pairs, pending = [], []
    for code in ('L','R'):
        x,y = [sorted(i for i,c in d.items() if c==code) for d in (a,b)]
        while x and y:
            if abs(x[0]-y[0])<=tol:
                pairs.append((x.pop(0),y.pop(0),code))
            elif x[0]<y[0]:
                x.pop(0)
            else:
                y.pop(0)
    for j,d in enumerate((a,b)):
        used = {p[j] for p in pairs}
        for i,c in d.items():
            if i not in used:
                pending.append((i,j+1,c))
    return sorted(pairs), sorted(pending)


class Record:
    """JSON 是恢复依据。每次修改先写临时文件，再替换原文件。"""
    def __init__(self,meta,folder,stage):
        self.meta, self.stage = meta, stage
        self.base = folder / ('clip_'+meta['number']) / stage
        self.events, self.index, self.sealed = {}, 0, False
        self.history = []
        file = self.base.with_suffix('.json')
        if file.exists():
            obj = json.loads(file.read_text(encoding='utf8'))
            if obj['sha256'] != meta['sha256']:
                raise ValueError('标注与视频不匹配')
            self.events = {int(k):v for k,v in obj['events'].items()}
            self.index,self.sealed = obj['index'],obj['sealed']

    def save(self):
        self.base.parent.mkdir(parents=True,exist_ok=True)
        obj = dict(sha256=self.meta['sha256'],stage=self.stage,index=self.index,
                   events=self.events,sealed=self.sealed,updated=datetime.now().astimezone().isoformat())
        tmp = self.base.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,indent=2),encoding='utf8')
        tmp.replace(self.base.with_suffix('.json'))

    def change(self,code=None,undo=False):
        if self.sealed:
            return
        if undo:
            if not self.history:
                return
            self.events,self.index = self.history.pop()
        else:
            self.history.append((self.events.copy(), self.index))
            if code:
                self.events[self.index]=code
            else:
                self.events.pop(self.index,None)
        self.save()

    def export(self):
        self.base.parent.mkdir(parents=True,exist_ok=True)
        path = self.base.with_suffix('.csv')
        with self.base.with_suffix('.part').open('w',encoding='utf-8-sig',newline='') as f:
            w = csv.writer(f)
            w.writerow(['clip','stage','frame_index','time_ms','foot','confirmed'])
            for i,c in sorted(self.events.items()):
                w.writerow([self.meta['number'],self.stage,i,self.meta['times'][i],c,int(c!='U')])
        self.base.with_suffix('.part').replace(path)


class App:
    def __init__(self,root,folder=OUT):
        self.root,self.folder,self.items=root,folder,clips()
        self.stop=threading.Event()
        self.rec=None
        self.playing=False
        self.clock=None
        self.cy=.72
        root.title('步态研究  |  视觉接触标注')
        root.geometry(f'{min(1240,root.winfo_screenwidth()-50)}x{min(760,root.winfo_screenheight()-85)}')
        root.minsize(900,600)
        root.configure(bg=BG)
        root.option_add('*Font','{Microsoft YaHei UI} 10')
        root.report_callback_exception=lambda t,e,tb: messagebox.showerror('操作未完成',str(e))
        def panel(parent,color='white'):
            return tk.Frame(parent,bg=color)
        def label(p,txt,size=10,fg=INK):
            return tk.Label(p,text=txt,font=('Microsoft YaHei UI',size),bg=p['bg'],fg=fg,anchor='w')
        def btn(p,txt,cmd,color='#e2ebf0',fg=INK):
            return tk.Button(p,text=txt,command=cmd,bg=color,fg=fg,relief='flat',bd=0,
                             cursor='hand2',padx=9,pady=6,takefocus=False)
        head=panel(root,NAVY);head.pack(fill='x')
        label(head,'  步态事件标注    /    跑步机',14,'white').pack(side='left',padx=8,pady=11)
        self.pick=ttk.Combobox(head,state='readonly',width=30,values=[
            f"{m['number']}    {m['subject']}    {VIEW[m['view']]}    {m['speed_kmh']} km/h    {float(m['seconds']):.1f} s" for m in self.items])
        self.pick.pack(side='left',padx=8);self.pick.current(0)
        self.pick.bind('<<ComboboxSelected>>',lambda e:self.open())
        btn(head,'操作说明',self.help).pack(side='right',padx=10)
        self.phase=label(head,'',11,'#8ce1d5');self.phase.pack(side='right',padx=12)
        foot=panel(root);foot.pack(side='bottom',fill='x')
        self.note=label(foot,'',10,TEAL);self.note.pack(side='left',padx=12,pady=6)
        btn(foot,'标注目录',self.directory).pack(side='right',padx=6)
        self.finish=btn(foot,'完成本轮',self.seal,TEAL,'white');self.finish.pack(side='right',padx=6)
        btn(foot,'保存草稿',self.save).pack(side='right')
        bar=panel(root,BG);bar.pack(side='bottom',fill='x',padx=12,pady=7)
        for name,cmd in [('◀ 上一帧',lambda:self.move(-1)),('播放 / 暂停',self.toggle),('下一帧 ▶',lambda:self.move(1))]:
            btn(bar,name,cmd).pack(side='left',padx=2)
        self.speed=tk.DoubleVar(value=.25)
        for val in (.1,.25,.5,1):
            tk.Radiobutton(bar,text=f'{val}×',variable=self.speed,value=val,bg=BG,indicatoron=False,
                           selectcolor='#95ddd2',relief='flat',padx=6,pady=5).pack(side='left',padx=2)
        self.pos=label(bar,'',11);self.pos.pack(side='right')
        self.line=tk.Canvas(root,height=30,bg='white',highlightthickness=0)
        self.line.pack(side='bottom',fill='x',padx=14)
        for seq in ('<Button-1>','<B1-Motion>'):
            self.line.bind(seq,lambda e:self.jump(round(e.x/max(1,self.line.winfo_width())*(len(self.times)-1))))
        body=panel(root,BG);body.pack(fill='both',expand=True,padx=12,pady=9)
        side=panel(body);side.pack(side='right',fill='y',padx=(10,0))
        label(side,'  当前轮次记录',12).pack(fill='x',pady=7)
        self.summary=label(side,'');self.summary.pack(fill='x',padx=8)
        eventbox=panel(side)
        eventbox.pack(fill="both",expand=True,padx=7,pady=7)
        eventscroll=ttk.Scrollbar(eventbox)
        eventscroll.pack(side="right",fill="y")
        self.list=tk.Listbox(eventbox,yscrollcommand=eventscroll.set,width=29,height=5,bd=0,highlightthickness=0,selectbackground=TEAL)
        self.list.pack(fill='both',expand=True)
        eventscroll.config(command=self.list.yview)
        self.list.bind('<<ListboxSelect>>',self.choose)
        btn(side,'删除当前帧   Del',lambda:self.mark(None)).pack(fill='x',padx=7)
        btn(side,'撤销上次操作   Z',self.undo).pack(fill='x',padx=7,pady=6)
        self.full=tk.Canvas(body,bg='#0c1a26',width=315,highlightthickness=0)
        self.full.pack(side='left',fill='both',expand=True)
        self.full.bind('<Button-1>',self.center)
        mid=panel(body);mid.pack(fill='both',expand=True,padx=(10,0))
        label(mid,'  局部放大    ·    点击左图调整高度',11).pack(fill='x',pady=5)
        self.zoom=tk.Canvas(mid,bg=NAVY,width=385,height=120,highlightthickness=0)
        self.zoom.pack(fill='both',expand=True)
        self.current=label(mid,'',11,TEAL);self.current.pack(fill='x',pady=4)
        keys=panel(mid);keys.pack(fill='x')
        for j,(c,key,col) in enumerate([('L','A','#17649e'),('R','D',TEAL),('X','X','#485976'),('U','U','#93531d')]):
            keys.columnconfigure(j%2,weight=1)
            btn(keys,LABEL[c]+'   '+key,lambda c=c:self.mark(c),col,'white').grid(row=j//2,column=j%2,sticky='ew',padx=2,pady=2)
        self.diffbox=panel(mid)
        scroll=ttk.Scrollbar(self.diffbox)
        scroll.pack(side="right",fill="y")
        self.diff=tk.Listbox(self.diffbox,yscrollcommand=scroll.set,height=4,bd=0,fg='#8e4c18',highlightthickness=0)
        scroll.config(command=self.diff.yview)
        self.diff.pack(fill='x',expand=True)
        self.diff.bind('<<ListboxSelect>>',self.choose)
        root.bind('<KeyPress>',self.key)
        root.protocol('WM_DELETE_WINDOW',self.close)
        root.bind('<Configure>',self.resize)
        self.resize_id=None
        self.open()

    def directory(self):
        self.folder.mkdir(parents=True,exist_ok=True)
        os.startfile(self.folder)

    def help(self):
        self.pause()
        messagebox.showinfo('标注规则',
            '标记鞋底由离开跑带转为首次可见接触的那一帧。画面开始时已经落地的脚不补记。左右以运动者自身为准。\n\n'
            '空格播放，左右键逐帧，点击进度条跳转。点击左图调整放大区域。标记时暂停。\n'
            'A 左脚，D 右脚，X 确认接触但侧别不明，U 接触存疑（不计入确认数）。每帧一个标记，重新选择会替换。Z 撤销，Del 删除。\n\n'
            '各视频独立保存。两轮盲标分别封存，建议隔一段时间再做第二轮。复核时同侧相差不超过两帧的事件暂取第一轮位置，其他事件需逐项回看、补标。')

    def resize(self,e):
        if e.widget==self.root:
            if self.resize_id:
                self.root.after_cancel(self.resize_id)
            self.resize_id=self.root.after(120,self.draw)

    def key(self,e):
        if e.widget==self.pick and e.keysym in ('Up','Down','Return'):
            return
        k=e.keysym.lower()
        ops={'space':self.toggle,'left':lambda:self.move(-1),'right':lambda:self.move(1),
             'delete':lambda:self.mark(None),'z':self.undo,'s':self.save}
        if k in ops:
            ops[k]()
            return 'break'
        if k in ('a','d','x','u'):
            self.mark(dict(a='L',d='R',x='X',u='U')[k])
            return 'break'

    def open(self):
        self.pause()
        if self.rec and not self.rec.sealed and (self.rec.events or self.rec.index):
            self.rec.save()
        self.stop.set()
        self.stop=threading.Event()
        self.frames=[]
        self.errors=[]
        self.cy=.72
        self.meta=self.items[self.pick.current()]
        self.times=self.meta['times']
        self.full.delete('all');self.zoom.delete('all')
        self.full.create_text(130,100,text='正在读取原片…',fill='white')
        self.stage()
        def worker(m,frames,stop,errors):
            try:
                load_frames(m,frames,stop)
            except Exception as exc:
                errors.append(str(exc))
        args=(self.meta,self.frames,self.stop,self.errors)
        threading.Thread(target=worker,args=args,daemon=True).start()
        self.watch(self.stop)
        self.root.focus_set()

    def watch(self,flag):
        if flag.is_set():
            return
        if self.errors:
            self.note.config(text=self.errors[0]);self.pause();return
        self.note.config(text=f'已加载 {len(self.frames)} / {len(self.times)} 帧    ·    标记自动保存')
        if not self.playing:
            self.draw()
        if len(self.frames)<len(self.times):
            self.root.after(180,lambda:self.watch(flag))

    def stage(self):
        self.pause()
        self.full.delete('all')
        self.zoom.delete('all')
        self.line.delete('all')
        self.current.config(text='正在载入…')
        self.pos.config(text='')
        self.diffbox.pack_forget()
        self.diff.delete(0,'end')
        self.pending=[]
        for name,title in [('round1','第一轮独立标注'),('round2','第二轮独立标注'),('review','分歧复核')]:
            self.rec=Record(self.meta,self.folder,name)
            if not self.rec.sealed:
                break
        if name=='review':
            a,b=[Record(self.meta,self.folder,n).events for n in ('round1','round2')]
            matched,self.pending=compare(a,b)
            if not self.rec.base.with_suffix('.json').exists():
                self.rec.events={i:c for i,j,c in matched}
                self.rec.save()
            title+=f'  ·  同侧匹配 {len(matched)} 对'
            if not self.rec.sealed:
                self.diffbox.pack(fill='x',pady=4)
                for i,j,c in self.pending:
                    self.diff.insert('end',f'复核  第{j}轮   帧 {i}   {LABEL[c]}   · 点击回看')
                if not self.pending:
                    self.diff.insert('end','没有未匹配事件，请检查后确认。')
        if self.rec.sealed:
            self.diffbox.pack_forget()
        self.phase.config(text='已完成  ·  只读' if self.rec.sealed else title)
        self.finish.config(text='确认复核' if name=='review' else '封存本轮',
                           state='disabled' if self.rec.sealed else 'normal')
        self.refresh()
        self.draw()

    def refresh(self):
        self.indices=sorted(self.rec.events)
        self.list.delete(0,'end')
        for i in self.indices:
            self.list.insert('end',f'  {i:04d}    {self.times[i]/1000:6.3f} s    {LABEL[self.rec.events[i]]}')
        values=list(self.rec.events.values())
        self.summary.config(text=f"确认 {len(values)-values.count('U')}  ·  左 {values.count('L')}  右 {values.count('R')}  存疑 {values.count('U')}")
        if self.rec.index in self.indices:
            self.list.see(self.indices.index(self.rec.index))

    def choose(self,e):
        sel=e.widget.curselection()
        if not sel:return
        n=sel[0]
        if e.widget==self.diff:
            if self.pending:self.jump(self.pending[n][0])
        else:self.jump(self.indices[n])

    def draw(self):
        i=self.rec.index
        if i>=len(self.frames):
            return
        img=Image.fromarray(cv2.imdecode(self.frames[i],cv2.IMREAD_COLOR)[:,:,::-1].copy())
        w,h=img.size
        y=int(self.cy*h)
        def paint(canvas,source):
            cw,ch=canvas.winfo_width(),canvas.winfo_height()
            scale=min(cw/source.width,ch/source.height)
            size=(max(1,round(source.width*scale)),max(1,round(source.height*scale)))
            canvas.photo=ImageTk.PhotoImage(source.resize(size,Image.Resampling.BILINEAR))
            canvas.delete('all')
            canvas.create_image(cw/2,ch/2,image=canvas.photo)
            return scale,(ch-size[1])/2
        scale,off=paint(self.full,img)
        self.mapping=(scale,off,h)
        half=int(.145*h)
        paint(self.zoom,img.crop((0,y-half,w,y+half)))
        x=self.full.winfo_width()/2
        self.full.create_rectangle(x-w*scale/2,off+(y-half)*scale,x+w*scale/2,off+(y+half)*scale,outline='#53dfc4',width=2)
        self.pos.config(text=f'帧 {i} / {len(self.times)-1}     {self.times[i]/1000:.3f} s    ')
        self.current.config(text='  '+LABEL.get(self.rec.events.get(i),'当前帧未标记')+'    ·    左右以跑者为准')
        width=self.line.winfo_width()-1
        self.line.delete('all')
        self.line.create_rectangle(0,11,width,19,fill='#d6e0e7',outline='')
        for j,c in self.rec.events.items():
            p=j*width/(len(self.times)-1)
            self.line.create_line(p,5,p,25,width=3,fill={'L':'#17649e','R':TEAL,'X':INK,'U':'#bf631d'}[c])
        p=i*width/(len(self.times)-1)
        self.line.create_line(p,0,p,30,fill='#db3a40',width=3)

    def center(self,e):
        if self.rec.index>=len(self.frames):return
        scale,off,h=self.mapping
        self.cy=min(.855,max(.145,(e.y-off)/scale/h))
        self.draw()

    def pause(self):
        self.playing=False
        if self.clock is not None:
            self.root.after_cancel(self.clock)
            self.clock=None

    def jump(self,i):
        self.pause()
        if not self.frames or self.rec.index>=len(self.frames):return
        self.rec.index=max(0,min(i,len(self.frames)-1))
        self.draw()

    def move(self,n):
        self.jump(self.rec.index+n)

    def toggle(self):
        if self.playing:
            self.pause()
        elif self.rec.index<len(self.frames):
            if self.rec.index==len(self.times)-1:self.rec.index=0
            self.playing=True
            self.tick()

    def tick(self):
        start=time.perf_counter()
        self.clock=None
        i=self.rec.index
        self.draw()
        if i==len(self.times)-1:
            self.pause()
            return
        delay=(self.times[i+1]-self.times[i])/self.speed.get()
        self.clock=self.root.after(max(1,round(delay-1000*(time.perf_counter()-start))),self.advance)

    def advance(self):
        if self.rec.index+1<len(self.frames):
            self.rec.index+=1
        self.tick()

    def mark(self,code):
        self.pause()
        if self.rec.index>=len(self.frames) or self.rec.sealed:return
        self.rec.change(code)
        self.refresh();self.draw()
        self.note.config(text='已自动保存  ·  Z 撤销   Del 删除   S 导出草稿')

    def undo(self):
        self.pause()
        self.rec.change(undo=True)
        self.refresh();self.draw()

    def save(self):
        self.pause()
        if not self.rec.sealed:self.rec.save()
        self.rec.export()
        self.note.config(text=f'已保存到 {self.rec.base.parent.name}/{self.rec.stage}.csv')

    def seal(self):
        self.pause()
        if len(self.frames)!=len(self.times) or self.errors:
            return messagebox.showwarning('尚未就绪','请等待视频完整加载并检查异常。')
        if not self.rec.events:
            return messagebox.showwarning('空记录','请先标记接触事件。')
        review=self.rec.stage=='review'
        prompt=('请确认未配对事件均已回看并按需补标，存疑项不计入确认数。' if review
                else '本轮将锁定，切换到下一阶段。建议两轮间隔一段时间独立完成。')
        if not messagebox.askyesno('确认封存',prompt+'\n本轮封存后仅可读取，确认继续？'):return
        self.rec.export()
        self.rec.sealed=True
        try:
            self.rec.save()
        except OSError:
            self.rec.sealed=False
            raise
        self.stage()
        self.note.config(text='已封存并导出 CSV，原记录保留。')

    def close(self):
        self.pause()
        if self.rec and not self.rec.sealed and (self.rec.events or self.rec.index):
            self.rec.save()
        self.stop.set()
        self.root.destroy()


if __name__=='__main__':
    import ctypes
    import traceback
    if os.name=='nt':
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.CreateMutexW.restype=ctypes.c_void_p
        lock=kernel.CreateMutexW(None,False,'Local\\RunningGaitRSIAnnotations')
        if ctypes.get_last_error()==183:
            messagebox.showinfo('标注工具','已有标注窗口，请切换至该窗口。')
            raise SystemExit(0)
    try:
        window=tk.Tk()
        app=App(window)
        window.mainloop()
    except Exception:
        messagebox.showerror('启动失败',traceback.format_exc())

