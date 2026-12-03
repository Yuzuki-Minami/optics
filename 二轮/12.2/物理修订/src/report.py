"""Generate review tables from actual saved runs."""
import csv,json
import numpy as np
from physical import ROOT,R,F,REF,W,CASES,glass

def read(name):return list(csv.DictReader((R/name).open()))
def input_power(c):
    q=2/W**2;out=0j
    for a,d,f in CASES[c]:
        for b,e,g in CASES[c]:
            h=2*(d+e)/W**2+2j*np.pi*(f-g)
            out+=a*np.conj(b)*np.sqrt(np.pi/q)*np.exp(-(d*d+e*e)/W**2+h*h/(4*q))
    return float(out.real)

def main():
    wave=read('wave.csv');abc=read('ABCD.csv');surfaces=read('surfaces.csv')
    lines=['# 物理修订的数值结果','',
        '追加的四面二维高分辨率验证见 [实际执行与二维加密](实际执行与二维加密.md)。下文二维部分是初始采样诊断，最终代表题判断以追加记录为准。','',
        '所有误差为固定像素功率的相对二范数，未作波长相关归一化。此页对应明确假设的非理想情景，不是实物预测保证。ABCD 401 波长；角谱每设计 9 波长、3 输入。','',
        '| 设计 | 总长 mm | 材料 ABCD % | 无材料色散但同处方 ASM % | 材料色散且理想半波 ASM % | 单层延迟与未镀膜 Jones ASM % | 有限像素损耗下界 % |',
        '|---|---:|---:|---:|---:|---:|---:|']
    losses=[]
    for row in abc:
        key=row['design'];n=int(key.rsplit('_',1)[1]);band=(488,633) if key.startswith('narrow') else (380,780)
        vals=[max(float(r['error']) for r in wave if r['design']==key and r['model']==mode)*100 for mode in ['affine','glass','jones']]
        lower=0
        for nm in np.linspace(*band,401):
            rho=((glass(nm)-1)/(glass(nm)+1))**2;T=(1-rho)**(2*n)
            for c in range(3):
                lower=max(lower,max(0,REF[c].sum()-T*input_power(c))/(np.sqrt(128)*np.linalg.norm(REF[c])))
        losses.append(dict(design=key,pixel_loss_lower_bound=lower))
        lines.append(f"| {key} | {float(row['length'])*1000:.5g} | {float(row['ABCD'])*100:.5g} | "+' | '.join(f'{v:.5g}' for v in vals)+f' | {lower*100:.5g} |')
    (R/'loss_bounds.json').write_text(json.dumps(losses,indent=2))
    lines+=['','窄带理想材料模型的双面候选已低于 5%，但加入所声明的非理想情景后仍显著失败；全可见光的理想候选本身也未达到 5%。因此当前结果否决了“凭理想 p 拟合就可宣布器件达标”的判断。下界只用了被动损耗，因此不紧；它也不适用于镀膜透射率未知的其他器件。','',
        '对于本次未镀膜、每 H 两界面的指定模型，N≥2 时，仅损耗下界已经超过 5%，且随 N 增加。因此这个模型中增加 H 不能获得 5% 的固定像素精度。这是对指定损耗结构的排除结论，不是对带增透膜或其他实现技术的排除。','',
        '## 逐面几何与焦度','',
        '| 设计 | H | a m⁻¹ | b m⁻¹ | 后间距 mm | 矢高 μm | 斜率 | PB 边缘周期 μm | p 范围 m⁻¹ |','|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for r in surfaces:
        lines.append(f"| {r['design']} | {r['surface']} | "+' | '.join(f'{float(r[k]):.5g}' for k in ['a','b','gap_mm','sag_um','slope','PB_edge_period_um'])+f" | {float(r['p_min']):.4g} 至 {float(r['p_max']):.4g} |")
    lines+=['','这些是二次面形与图案的必要几何核算。a 或 b 接近 ±50 的面已触及人为声明的工程筛选边界，不是被证明的最优制造参数。','',
        '## 器件情景和公差','',
        '| 设计 | 情景 | 最大像素误差 % |','|---|---|---:|']
    for r in read('engineering.csv'):
        lines.append(f"| {r['design']} | {r['scenario']} | {100*float(r['max_error']):.5g} |")
    lines+=['','ideal_AR 仅移除界面反射，仍保留延迟失配与偏振漏光。substrate_0_5mm 在每个 H 后增加玻璃传播，未重新拟合光路。高误差下移除损耗有时使相对误差增加，这是错误位置收到更多光的结果，不能据此建议增加吸收。','',
        '| 设计 | 单项扰动 | 最大误差 % |','|---|---|---:|']
    for r in read('sensitivity.csv'):
        lines.append(f"| {r['design']} | {r['perturbation']} | {100*float(r['max_error']):.5g} |")
    conv=json.loads((R/'convergence.json').read_text());checks=json.loads((R/'verification.json').read_text())
    lines+=['','## 一维数值可靠性','',
        f"Jones 酉性误差 {checks['jones_unitarity']:.3g}；直接 Fourier 对照最大相对差 {max(checks['direct_Fourier']):.3g}；固定像素积分阶数差 {max(checks['pixel_quadrature']):.3g}；代表处方 Fresnel 对 ABCD 的像素误差 {checks['Fresnel_ABCD_pixels']:.3g}。",'',
        f"各候选最坏题加密差最大 {max(r['grid'] for r in conv):.3g}，扩窗差最大 {max(r['window'] for r in conv):.3g}。这些差异远小于本情景数十个百分点的器件误差，但不构成任意输入的误差证明。",'',
        f"在 36 项完全相同 Jones 光路的配对检查中，角谱与 Fresnel 输出的相对差最大为 {100*max(float(r['paired_difference']) for r in read('nonparaxial.csv')):.5g}%。因此本情景主要失败来源不能归咎于近轴近似；偏振与损耗必须单独处理。",'',
        '## 二维采样检查','',
        '径向 H、圆孔径、64×64 固定像素。初始二维数据中四面候选未收敛，不能作为精确性能数据。下表给出各设计粗细差最大的测试点进一步加密的结果；其他点的三网格收敛尚未穷尽。','',
        '| 设计 | 波长 nm | 输入 | 4096 网格误差 % | 2048 到 4096 的变化 % |','|---|---:|---:|---:|---:|']
    if (R/'2d_refinement.json').exists():
        for r in json.loads((R/'2d_refinement.json').read_text()):
            lines.append(f"| {r['design']} | {r['nm']:g} | {r['input']} | {r['error']*100:.5g} | {r['refinement']*100:.5g} |")
    lines+=['','二维残差图来自初始 2048 网格，只作数值审查展示；四面未收敛图不能拿来宣称最终计算精度。','',
        '![一维物理模型比较](figures/physical_errors.png)','',
        '![二维初始网格诊断图](figures/2d_residual.png)','',
        '完整原始像素功率、全部采样评分、正间距处方与诊断在 results；数学和物理解释见同目录《物理审查与修订报告》。']
    (ROOT/'修订数值结果.md').write_text('\n'.join(lines),encoding='utf-8')

if __name__=='__main__':main()
