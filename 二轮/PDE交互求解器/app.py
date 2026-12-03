"""Local desktop interface; run python app.py."""
import json, threading, queue
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import numpy as np
from solver import DEFAULT, PRESETS, solve, export, refinement, window_check
from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib import rcParams
rcParams['font.sans-serif']=['Microsoft YaHei','SimHei','DejaVu Sans']
rcParams['axes.unicode_minus']=False

class App:
    def __init__(self,root):
        self.root=root;root.title('宽带光学 PDE · 六面处方研究工作台');root.geometry('1450x940')
        self.result=None;self.queue=queue.Queue();self.vars={}
        style=ttk.Style();style.theme_use('clam');style.configure('TButton',padding=7)
        controls=ttk.Frame(root);controls.pack(side='left',fill='y')
        scroll=tk.Canvas(controls,width=465,highlightthickness=0)
        bar=ttk.Scrollbar(controls,orient='vertical',command=scroll.yview)
        bar.pack(side='right',fill='y');scroll.pack(side='left',fill='y')
        scroll.configure(yscrollcommand=bar.set)
        left=ttk.Frame(scroll,padding=15);scroll.create_window((0,0),window=left,anchor='nw')
        left.bind('<Configure>',lambda e:scroll.configure(scrollregion=scroll.bbox('all')))
        right=ttk.Frame(root,padding=10);right.pack(side='right',fill='both',expand=True)
        ttk.Label(left,text='光学 Cauchy 求解器',font=('Microsoft YaHei',17,'bold')).pack(anchor='w')
        ttk.Label(left,text='固定六面处方 · 可编程演化算子',foreground='#486578').pack(anchor='w',pady=(2,14))
        def row(key,label,values=None):
            frame=ttk.Frame(left);frame.pack(fill='x',pady=3)
            ttk.Label(frame,text=label,width=19).pack(side='left')
            var=tk.StringVar(value=str(DEFAULT[key]));self.vars[key]=var
            w=ttk.Combobox(frame,textvariable=var,values=values,state='readonly',width=22) if values else ttk.Entry(frame,textvariable=var,width=25)
            w.pack(side='right');return w
        row('kind','方程',list(PRESETS)).bind('<<ComboboxSelected>>',self.preset)
        row('dim','空间维度',[1,2]);row('backend','传播模型',['ABCD','ASM'])
        row('n','PDE每轴网格',[64,128,256,512,1024])
        row('length','PDE窗口长度');row('scale_mm','1单位对应 mm')
        row('nm','波长 nm');row('t','演化时间 t')
        for key,label in [('exponent','e 指数（含 t）'),('initial','初值 f(x,y)'),('velocity','波动初速度 g(x,y)')]:
            ttk.Label(left,text=label).pack(anchor='w',pady=(8,2))
            v=tk.StringVar(value=DEFAULT[key]);self.vars[key]=v
            ttk.Entry(left,textvariable=v,width=47).pack(fill='x')
        ttk.Label(left,text='语法：** 为乘方；1j 为虚数；pi\n指数：kx, ky, k2；初值：x, y\n函数：exp sin cos sqrt abs tanh cosh sinh',foreground='#486578').pack(anchor='w',pady=8)
        param=ttk.Frame(left);param.pack(fill='x')
        for idx,key in enumerate(['D','vx','vy','hbar','m','r','c']):
            ttk.Label(param,text=key).grid(row=idx//3,column=(idx%3)*2,padx=3)
            v=tk.StringVar(value=str(DEFAULT[key]));self.vars[key]=v
            ttk.Entry(param,textvariable=v,width=7).grid(row=idx//3,column=(idx%3)*2+1,pady=3)
        row('asm_n','ASM一维点数',[16384,32768,65536,131072])
        row('asm_n2','ASM二维每轴点数',[512,1024,2048,4096])
        row('asm_span_mm','ASM窗口 mm')
        self.comp=tk.BooleanVar(value=True)
        ttk.Checkbutton(left,text='增加理想输出相位补偿（按波长）',variable=self.comp).pack(anchor='w',pady=7)
        self.button=ttk.Button(left,text='计算并核对误差',command=self.run);self.button.pack(fill='x',pady=5)
        ttk.Button(left,text='导出复场 NPZ + 参数/误差 JSON',command=self.save).pack(fill='x')
        self.refine_button=ttk.Button(left,text='当前结果：网格加密核对',command=self.refine)
        self.refine_button.pack(fill='x',pady=3)
        self.window_button=ttk.Button(left,text='当前结果：ASM等间距扩窗',command=lambda:self.refine(True))
        self.window_button.pack(fill='x',pady=3)
        ttk.Button(left,text='恢复默认参数',command=self.reset).pack(fill='x',pady=4)
        self.status=tk.StringVar(value='就绪 · ABCD / ASM 均支持1D和2D；二维4096网格需较多内存')
        ttk.Label(right,textvariable=self.status,font=('Microsoft YaHei',12,'bold'),wraplength=900).pack(anchor='w')
        ttk.Label(right,text='六面传播 → 理想复振幅调制 → 理想逆变换；波动方程计算两通道复场相干和。',foreground='#486578').pack(anchor='w',pady=7)
        self.fig=Figure(figsize=(10,6),dpi=100);self.canvas=FigureCanvasTkAgg(self.fig,master=right)
        self.canvas.get_tk_widget().pack(fill='both',expand=True)
        self.info=tk.Text(right,height=11,wrap='word',font=('Microsoft YaHei',10));self.info.pack(fill='x')
        self.root.after(100,self.poll)
    def reset(self):
        for k,v in self.vars.items():v.set(str(DEFAULT[k]))
        self.comp.set(True)
    def preset(self,event=None):
        self.vars['exponent'].set(PRESETS[self.vars['kind'].get()])
    def run(self):
        try:
            config={k:(int(v.get()) if type(DEFAULT[k]) is int else float(v.get()) if type(DEFAULT[k]) is float else v.get()) for k,v in self.vars.items()}
            config['compensate']=self.comp.get()
        except ValueError:
            messagebox.showerror('参数错误','请检查数值输入');return
        self.button.configure(state='disabled');self.status.set('正在计算六面传播与独立谱参考…')
        self.refine_button.configure(state='disabled')
        self.window_button.configure(state='disabled')
        def work():
            try:self.queue.put(('ok',solve(config)))
            except Exception as e:self.queue.put(('error',str(e)))
        threading.Thread(target=work,daemon=True).start()
    def poll(self):
        try:
            kind,data=self.queue.get_nowait();self.button.configure(state='normal');self.refine_button.configure(state='normal')
            self.window_button.configure(state='normal')
            if kind=='error':self.status.set('计算未完成');messagebox.showerror('计算错误',data)
            elif kind=='refinement':self.result['refinement']=data;self.draw()
            elif kind=='window_check':self.result['window_check']=data;self.draw()
            else:self.result=data;self.draw()
        except queue.Empty:pass
        self.root.after(100,self.poll)
    def draw(self):
        r=self.result;p=r['config'];m=r['metrics'];self.fig.clear()
        self.status.set(f"{p['backend']} · {p['dim']}D · {p['nm']:g} nm · t={p['t']:g} · {'理想相位补偿' if p['compensate'] else '原始复场'}")
        arrays=[r['initial'].real,r['reference'].real,r['output'].real,abs(r['output']-r['reference']),abs(r['H']),np.angle(r['H'])]
        titles=['初值 Re f','谱参考 Re u','光学模型 Re u','复场绝对误差 |Δu|','调制幅值 |H|','调制相位 arg H']
        axes=self.fig.subplots(2,3).ravel();vmax=max(np.max(abs(a)) for a in arrays[:3]) or 1
        for i,(ax,a,title) in enumerate(zip(axes,arrays,titles)):
            ax.set_title(title,fontsize=10)
            if p['dim']==2:
                coord=r['x'] if i<4 else r['k'];step=coord[1]-coord[0]
                im=ax.imshow(a,origin='lower',extent=[coord[0]-step/2,coord[-1]+step/2]*2,
                    cmap='RdBu_r' if i<3 or i==5 else 'viridis',vmin=-vmax if i<3 else None,vmax=vmax if i<3 else None)
                self.fig.colorbar(im,ax=ax,fraction=.045)
            else:
                ax.plot(r['x'] if i<4 else r['k'],a,lw=1.2)
                if i in (0,1,2):ax.plot(r['x'],[r['initial'],r['reference'],r['output']][i].imag,ls='--',label='Im');ax.legend(fontsize=8)
            ax.set_xlabel('x' if i<4 else 'kx')
            if p['dim']==2:ax.set_ylabel('y' if i<4 else 'ky')
        self.fig.tight_layout();self.canvas.draw()
        fmt=lambda v:'未定义（参考场为零）' if v is None else f'{100*v:.6g}%'
        lines=[f"复场相对 L2：{fmt(m['complex_relative'])}    强度相对 L2：{fmt(m['intensity_relative'])}",
               f"原始复场：{fmt(m['raw_complex_relative'])}    理想补偿后：{fmt(m['compensated_complex_relative'])}",
               f"绝对 RMS：{m['absolute_rms']:.6g}    最大绝对误差：{m['max_absolute']:.6g}",
               f"max |H|={m['modulator_max']:.5g}；波动初速度通道 max |G|={m['velocity_modulator_max']:.5g}"]
        if 'scale_ratio' in m:lines.append(f"λB/K={m['scale_ratio']:.8g}；A={m['A']:.5g}；D={m['D']:.5g}")
        if 'tail' in m:lines.append(f"ASM 高频尾部={m['tail']:.3g}；边缘={m['edge']:.3g}；透过功率比={m['power_ratio']:.6g}")
        if 'asm_points_per_axis' in m:lines.append(f"ASM每轴 {m['asm_points_per_axis']} 点，间距 {m['asm_pitch_um']:.4g} μm，输出频率覆盖 {100*m['frequency_coverage']:.3g}%")
        if 'refinement' in r:lines.append('固定窗口加密差：'+fmt(r['refinement']['relative_change']))
        if 'window_check' in r:lines.append('等间距扩窗差：'+fmt(r['window_check']['relative_change']))
        lines+=r['warnings'];self.info.delete('1.0','end');self.info.insert('end','\n'.join(lines))
    def refine(self,window=False):
        if self.result is None:messagebox.showinfo('加密核对','请先计算');return
        self.button.configure(state='disabled');self.refine_button.configure(state='disabled')
        self.window_button.configure(state='disabled')
        self.status.set('正在对已计算结果'+('扩窗' if window else '加密')+'（编辑框尚未计算的改动不参与）…')
        result=self.result
        def work():
            try:self.queue.put(('window_check' if window else 'refinement',window_check(result) if window else refinement(result)))
            except Exception as e:self.queue.put(('error',str(e)))
        threading.Thread(target=work,daemon=True).start()
    def save(self):
        if self.result is None:messagebox.showinfo('导出','请先计算');return
        path=filedialog.asksaveasfilename(defaultextension='.npz',filetypes=[('复场数据','*.npz')])
        if path:
            try:export(self.result,path);messagebox.showinfo('已导出','已保存 NPZ 复场与同名 JSON 参数、误差和模型说明。')
            except Exception as e:messagebox.showerror('导出失败',str(e))

if __name__=='__main__':
    root=tk.Tk();App(root);root.mainloop()
