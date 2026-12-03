"""Build the numerical report only from saved machine-readable results."""
import json,csv
from pathlib import Path
import numpy as np
from study import ROOT,R,F,X,K,W,analytic

def readcsv(name):
    rows=list(csv.DictReader((R/name).open()))
    for row in rows:
        for k in row:
            if k not in ('band','input'): row[k]=float(row[k])
    return rows

def main():
    rows=readcsv('summary.csv'); wave=readcsv('wave.csv')
    conv=json.loads((R/'convergence.json').read_text()); cert=json.loads((R/'certificates.json').read_text())
    s=['# 无中继 PB 光学计算数值结果','',
       '本表由 src/summarize.py 从保存的数据生成。百分比均为绝对功率密度与固定数字答案的相对二范数误差，没有重新归一化输出。ABCD 为 801 个波长、角谱为 17 个波长，每波长三种输入；采样最大值不是连续波段最大值的严格上界。','',
       '| 波段 nm | H 面数 | ABCD 最大误差 % | 角谱最大误差 % | Fresnel 与 ABCD 最大差 % | 角谱与 Fresnel 最大差 % |',
       '|---|---:|---:|---:|---:|---:|']
    for row in rows:
        rr=[r for r in wave if r['band']==row['band'] and r['N']==row['N']]
        vals=[row['calc_max']]+[max(r[k] for r in rr) for k in ('ASM','Fresnel_ABCD','ASM_Fresnel')]
        s.append('| '+('488–633' if row['band']=='narrow' else '380–780')+f" | {int(row['N'])} | "+' | '.join(f'{v*100:.6g}' for v in vals)+' |')
    s+=['','在本次固定总长、等间距、焦度受限候选中，窄带双面达到 5% 的采样筛选线。全可见光 1 至 6 面均未达到 5%；这不证明所有六面设计都不可能。增加面数改善了近轴误差，但改善幅度远慢于放宽多项式下界的下降。更大的面数不是当前结果直接支持的下一步，应先优化正间距及可达矩阵结构。','',
        '## 尺度下界与计算下界','',
        '全平面计算下界仅针对倾斜高斯见证输入，是对任意处方的必要约束。最后一列为当前处方该输入的全平面 ABCD 误差最大值与该下界的比值；它不是距真实全局最优的比值。有限探测窗的主评分见上表。','',
        '| 设计 | 尺度下界 % | 实际连续尺度残差 % | 全平面计算下界 % | 倾斜高斯全平面误差 % | 实际与下界比 |','|---|---:|---:|---:|---:|---:|']
    from study import matrix,L0,B0
    designs=json.loads((R/'designs.json').read_text())
    for c in cert:
        band=(488,633) if c['design'].startswith('narrow') else (380,780)
        t=np.linspace(*band,801)*1e-9/L0; A,B,_,_=matrix(designs[c['design']]['parameters'],t)
        scale=t*B; sig0=K/(2*np.pi*W); sig=np.sqrt((A*W/2)**2+(scale*sig0)**2)
        shift=K*6000*(scale-1)
        squared=sig0/sig+1-2*np.sqrt(2)*sig0/np.sqrt(sig**2+sig0**2)*np.exp(-shift**2/(2*(sig**2+sig0**2)))
        e=float(np.sqrt(np.maximum(0,squared)).max()); lb=c['full_line_gaussian_L2_lower_bound']
        s.append(f"| {c['design']} | {100*c['scale_lower_bound']:.6g} | {100*c['continuous_scale_max']:.6g} | {100*lb:.6g} | {100*e:.6g} | {e/lb:.5g} |")
    s+=['','## 角谱可靠性检查','',
        f"解析检查：{json.loads((R/'analytic_checks.json').read_text())}",'',
        f"12 个层数及波段组合各自最坏题的网格加密差最大为 {max(c['grid'] for c in conv):.3g}，扩窗差最大为 {max(c['window'] for c in conv):.3g}。这些是离散坐标上的收敛证据，不是机器精度量级的真实器件误差声明。",'',
        f"所有主角谱记录中，最大中间边缘功率比例 {max(r['edge_fraction'] for r in wave):.3g}，最大 Nyquist 尾比例 {max(r['nyquist_tail'] for r in wave):.3g}，总功率守恒偏差最大 {max(abs(r['power_ratio']-1) for r in wave):.3g}。",'',
        'Fresnel 对 ABCD 的一致性验证了相位符号、尺度和传播顺序。角谱相对 Fresnel 的剩余偏差包含高阶传播效应；主表中的差值范数不应彼此相减来估算误差贡献。','',
        '## 数字答案与残差图','',
        '![窄带层数比较](figures/narrow_layers.png)','',
        '![全可见光层数比较](figures/visible_layers.png)','',
        '![780 nm 六面系统三种输入的固定坐标输出及残差](figures/answers_residuals.png)','',
        '图中的 780 nm 六面处方是本受限族的示例，不是经过全局证明的最优设计。数字答案由解析积分产生，ABCD 与 ASM 均在同一组物理坐标输出。', '',
        '## 交付边界','',
        '已给出两波段、1 至 6 面、一维三输入的可复现基准和严格的模型内不可能性证明。全局最优计算误差、连续全带角谱上界、达到任意指定容差的充分最少面数、一般二维输入和真实器件设计仍未闭合。因此这是一份有明确边界的理论与数值研究结果，不能作为上述未解决问题的完成证明。']
    (ROOT/'数值结果.md').write_text('\n'.join(s),encoding='utf-8')
    print('\n'.join(s[:20]))

if __name__=='__main__':main()
