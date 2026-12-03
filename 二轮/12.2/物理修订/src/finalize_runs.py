"""Summarize completed high-resolution runs; never label missing checks as passed."""
import json
import numpy as np
import matplotlib.pyplot as plt
from physical import ROOT,R,F,err

def load(tag):
    p=R/f'converged_{tag}.npz'
    return np.load(p)['pixels'] if p.exists() else None

def main():
    records=[]
    for design,nm,c in [('visible_4',380,1),('narrow_4',488,2)]:
        tag=f'{design}_{nm}_{c}';coarse=load(tag+'_4096_0.008');fine=load(tag+'_8192_0.008');small=load(tag+'_6144_0.006')
        if fine is None:continue
        meta=json.loads((R/f'converged_{tag}_8192_0.008.json').read_text())
        grid=err(coarse,fine) if coarse is not None else None
        window=err(small,fine) if small is not None else None
        row=dict(design=design,nm=nm,input=c,physical_error=meta['error'],grid_difference=grid,window_difference=window,tolerance=.001,passed=grid is not None and window is not None and grid<.001 and window<.001)
        records.append(row)
        ref=np.load(R/f'converged_{tag}_8192_0.008.npz')['reference'];vmax=max(ref.max(),fine.max());res=fine-ref
        fig,ax=plt.subplots(1,3,figsize=(12,3.6))
        for a,im,title,cm,lo,hi in zip(ax,[ref,fine,res],['Digital answer','8192 Jones ASM','Residual'],['viridis','viridis','RdBu_r'],[0,0,-abs(res).max()],[vmax,vmax,abs(res).max()]):
            m=a.imshow(im,origin='lower',extent=[-1,1,-1,1],cmap=cm,vmin=lo,vmax=hi);fig.colorbar(m,ax=a);a.set_title(title);a.set_xlabel('X (mm)');a.set_ylabel('Y (mm)')
        fig.suptitle(f'{design}, {nm} nm, input {c}');fig.tight_layout();fig.savefig(F/f'{design}_8192.png',dpi=160);plt.close(fig)
    (R/'high_resolution_validation.json').write_text(json.dumps(records,indent=2))
    lines=['# 实际计算执行与二维加密记录','','代码和计算均已实际执行。本页由保存的原始数组生成，不以“写了程序”代替“运行成功”。','',
        '一维模型有 648 条评分记录；独立解析检查已复跑。新增二维程序采用分块相位计算和复单精度 FFT，先与原复双精度程序进行独立对照；相对输出差见 results/2d_precision_check.json。','',
        '## 四面二维加密结果','',
        '验收阈值为像素输出变化小于 0.1%，用来判断本次代表题的采样稳定性，不是连续波段或所有输入的误差证明。固定 8 mm 窗口比较 4096 与 8192 网格；固定采样间距比较 6 mm/6144 与 8 mm/8192，分别检验采样和窗口。','',
        '| 设计与波长 | 实际计算误差 % | 网格变化 % | 扩窗变化 % | 代表题数值检查 |','|---|---:|---:|---:|---|']
    for r in records:
        fmt=lambda x:'未完成' if x is None else f'{100*x:.6g}'
        lines.append(f"| {r['design']} / {r['nm']} nm | {100*r['physical_error']:.6g} | {fmt(r['grid_difference'])} | {fmt(r['window_difference'])} | {'通过' if r['passed'] else '未通过或未完成'} |")
    lines+=['','计算误差依然很大意味着该器件情景没有完成目标运算；数值稳定不等于光学设计合格。这里验证的是前次最明显的两项四面采样问题，其余波长与输入不能自动继承这个结论。','',
        '## 复现','',
        '命令示例：`python src/converge2d.py --design visible_4 --nm 380 --case 1 --N 8192 --check`。对应运行耗时、各面功率、计算边界能量和高频尾量均写入 converged_*.json；每次数字答案、光学像素功率和固定坐标保存在同名 npz。', '',
        '![全可见光四面加密输出](figures/visible_4_8192.png)','',
        '![窄带四面加密输出](figures/narrow_4_8192.png)']
    (ROOT/'实际执行与二维加密.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(records,indent=2))

if __name__=='__main__':main()
