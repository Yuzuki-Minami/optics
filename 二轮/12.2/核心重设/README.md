# 本轮核心计算结果入口

先读 [验收结果](验收结果.md)，再读 [设计说明](设计说明.md)。

固定啁啾模板的频移相关功率，由 PB 模板共轭相位和无中继六 H 系统计算。两波段共用一套固定处方，全部正间距。阶段性1%目标在明确的输入与波长采样集合上通过。

运行 `python src/core.py`、`python src/verify.py`、`python src/deliver.py`。依赖 NumPy、SciPy、Matplotlib。core.py 读取一轮档案的正间距处方并作固定尺度变换；不执行旧仿真、没有中继展开。完整来源路径保存在 results/prescriptions.json。

追加加密验证运行 `python src/dense_validation.py`，之后重新执行 `python src/deliver.py`。dense_outputs.npz 保存按波长、输入顺序排列的全部像素输出及独立数字标准，dense_scores.csv 保存逐题评分，dense_validation.json 保存两波段最坏题和网格检查。

results/outputs.npz 包含固定探测边界、六题数字标准及光学像素功率；paraxial_curves.npz 包含401波长误差曲线；wave_scores.csv 包含角谱与 Fresnel 检查；independent_inputs.json 和 heldout_scores.csv 包含24题新增输入与验证；digital_checks.json 为独立直接积分检查；convergence.json 为最坏题网格与扩窗检查。

理想无损模型，未加入材料、偏振泄漏和制造误差。本目录取代此前以这些器件情景为中心的工作入口。
