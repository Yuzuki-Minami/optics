# 宽波段 PB 光学计算研究文件

**最新一轮入口：**[核心重设验收结果](核心重设/验收结果.md)及[固定啁啾模板相关计算设计](核心重设/设计说明.md)。本轮恢复理想模型，以无中继固定六面处方计算相关功率，先按两个波段1%目标验收。下方物理修订为前轮归档。

**当前入口：**[物理审查与修订报告](物理修订/物理审查与修订报告.md)及[修订数值结果](物理修订/修订数值结果.md)。以下初版仅作为理想模型历史基准，不代表器件已达标；其中切比雪夫下界不能直接迁移到含材料色散的修订模型。

先读 [研究报告](研究报告.md)，再读 [数值结果](数值结果.md)。当前交付为一维柱面、理想相位屏的无中继研究基准，包含两波段与 1 至 6 个 H 面。报告明确列出已证明结论、数值采样结论和未解决的全局最优问题。

## 复现

在本目录打开 PowerShell，安装 requirements.txt 中依赖后依次运行：

```powershell
python src/study.py
python src/audit.py
python src/summarize.py
```

study.py 同时生成处方、全部采样误差、端点输出、收敛检查与图。audit.py 做独立解析检查并生成连续尺度多项式极值记录。summarize.py 从结果文件生成数值报告。所有距离为米、波长参数 nm 明确标注、焦度为 m⁻¹。

## 结果文件

- `results/designs.json`：冻结的元件处方和正传播距离。
- `results/outputs.npz`：固定探测坐标、数字答案、端点光学输出。
- `results/wave.csv`：612 条角谱计算评分及诊断，每条配有 Fresnel 对照。
- `results/summary.csv`：12 个设计的近轴汇总。
- `results/paraxial_traces.npz`：801 波长的三输入误差曲线。
- `results/convergence.json`：各设计最坏采样题的加密与扩窗比较。
- `results/certificates.json`：尺度多项式、极值和理论下界。
- `results/rejected_unconverged`：被扩窗检查否决的探索记录，不属于最终性能结果。

原项目档案保持原样；新版本没有引用中继光路、旧八面处方或逐波长重映射代码。没有任何实验数据。
