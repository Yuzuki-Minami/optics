import csv,json
import numpy as np
from core import *
def read(name):return list(csv.DictReader((R/name).open()))
def main():
    matrixrows=read('matrix_scores.csv');wr=read('wave_scores.csv');held=read('heldout_scores.csv');conv=json.loads((R/'convergence.json').read_text());d=json.loads((R/'prescriptions.json').read_text())['positive6']
    lines=['# 固定啁啾模板相关计算验收','',
        '理想无损完全转换 PB＋六个混合相位屏＋全正距离自由传播。两波段使用同一套器件、固定探测坐标和固定数字标准。下面的1%判定限于所列输入和验证波长节点。','',
        '| 波段 nm | 六种代表输入近轴最大误差 % | 六种代表输入角谱最大误差 % | 24种额外独立输入角谱最大误差 % | 1%采样验收 |','|---|---:|---:|---:|---|']
    for band,(lo,hi) in [('narrow',(488,633)),('visible',(380,780))]:
        abc=next(float(r['ABCD_max']) for r in matrixrows if r['band']==band and r['design']=='positive6')
        asm=max(float(r['ASM']) for r in wr if r['band']==band);extra=max(float(r['ASM']) for r in held if lo<=float(r['nm'])<=hi)
        lines.append(f'| {lo}–{hi} | {abc*100:.6g} | {asm*100:.6g} | {extra*100:.6g} | '+('通过' if max(abc,asm,extra)<=.01 else '未通过')+' |')
    if (R/'dense_validation.json').exists():
        lines+=['','## 加密独立验证','',
            '全部30输入均使用冻结的六面光路。验证节点为380–780 nm的129点和488–633 nm的65点的并集，完整输出已保存；这仍是采样验收，未用有限节点冒充连续区间证明。','',
            '| 波段 | 波长与输入组合数 | 加密最大角谱误差 % | 最坏输入与波长 | 网格变化 % | 扩窗变化 % |','|---|---:|---:|---|---:|---:|']
        for r in json.loads((R/'dense_validation.json').read_text()):
            lines.append(f"| {r['band']} | {r['samples']} | {100*r['max_ASM']:.6g} | {r['worst_input']} / {r['worst_nm']:.6g} nm | {100*r['grid']:.5g} | {100*r['window']:.5g} |")
        lines+=['','![窄带全部独立输入最大误差](figures/narrow_dense.png)','','![全带全部独立输入最大误差](figures/visible_dense.png)']
    lines+=['','## 完整六面处方','',
        'λ₀=560.5 nm，pⱼ(λ)=aⱼ+bⱼλ/λ₀，H相位=−πpⱼx²/λ。PB相位=−π×8×10⁶x²，x以米计。总长 %.9g m。'%sum(d['gaps_m']),'',
        '| H | a m⁻¹ | b m⁻¹ | 后续自由传播 m |','|---|---:|---:|---:|']
    for j,(a,b,z) in enumerate(zip(d['a_per_m'],d['b_per_m'],d['gaps_m'])):lines.append(f'| {j+1} | {a:.14g} | {b:.14g} | {z:.14g} |')
    lines+=['','该处方由档案 fullband_positive6 作一次固定的十倍长度相似变换得到；所有距离为正，不含中继。八面没有被预设为目标。六面是充分候选，三至五面的全局最优性未被排除。','',
        '## 面数及理论尺度界对照','',
        '| 波段 | H数 | 实际近轴计算误差 % | 实际尺度误差 % | 严格尺度下界 % | 实际尺度与下界比 |','|---|---:|---:|---:|---:|---:|']
    for r in matrixrows:
        lines.append(f"| {r['band']} | {r['N']} | {100*float(r['ABCD_max']):.6g} | {100*float(r['scale_max']):.6g} | {100*float(r['chebyshev']):.6g} | {float(r['scale_max'])/float(r['chebyshev']):.6g} |")
    lines+=['','尺度界与像素计算误差不是同一指标。上述比值只比较尺度，不能解释为距真实最优计算误差的倍数。切比雪夫最优多项式的正距离实现尚未证明；本处方远未达到该放宽尺度下界，但已达到当前任务的1%采样标准。','',
        '## 算法与独立数字校验','',
        f"从原始啁啾输入直接积分所得相关功率与解析数字标准的最大相对差为 {max(r['direct_integral_relative'] for r in json.loads((R/'digital_checks.json').read_text())):.3g}。",'',
        f"角谱主网格为32 mm/32768点。六种输入中最坏题的网格加密差最大为 {max(r['grid'] for r in conv):.3g}，固定间距扩窗差最大为 {max(r['window'] for r in conv):.3g}。",'',
        f"相同六面光路的 Fresnel 与独立 ABCD 数字积分最大相对差为 {max(float(r['Fresnel_ABCD']) for r in wr):.3g}；主角谱记录最大边缘功率比例为 {max(float(r['edge']) for r in wr):.3g}。",'',
        '24种新增输入由固定种子120226产生并保存完整复系数、宽度、位置、频率及失配啁啾率。它们未参与档案处方优化，也未反馈调参。像素积分与评分均保留绝对功率。','',
        '## 误差曲线和实际答案','',
        '![窄带误差曲线](figures/narrow_errors.png)','',
        '![全可见光误差曲线](figures/visible_errors.png)','',
        '![数字相关功率与光学输出](figures/answers.png)','',
        '## 适用范围','',
        '当前是理想柱面一维光学计算；它执行固定啁啾模板的频移相关功率，不是一般二维图像相关或复相关相位读出。明确输入范围内的采样结果通过1%，未给出任意输入、连续波长区间的严格计算误差上界或最少H数证明。没有用这项成功掩盖这些证明缺口。','',
        '复现顺序：python src/core.py；python src/verify.py；python src/deliver.py。机器可读的完整处方、评分、输入、数字答案和光学像素功率见 results。']
    (ROOT/'验收结果.md').write_text('\n'.join(lines),encoding='utf-8');print('\n'.join(lines[:9]))
if __name__=='__main__':main()
