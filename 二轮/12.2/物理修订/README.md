# 物理修订入口

最新实际运行核查与四面二维加密结果见 [实际执行与二维加密](实际执行与二维加密.md)，其结论仅覆盖明确列出的代表题。运行清单和源码哈希保存在 results/execution_inventory.json。

阅读 [物理审查与修订报告](物理审查与修订报告.md) 与 [修订数值结果](修订数值结果.md)。上一层目录是历史理想基准，本目录是物理修订。

## 复现命令

在本目录执行，依赖见上一级 requirements.txt：

```powershell
python src/physical.py
python src/verify.py
python src/engineering.py
python src/model_difference.py
python src/two_dimensional.py
python src/refine2d.py
python src/report.py
```

追加的高分辨率复现（对 visible_4 / 380 nm / input 1 和 narrow_4 / 488 nm / input 2 分别运行）：

```powershell
python src/converge2d.py --design visible_4 --nm 380 --case 1 --N 4096
python src/converge2d.py --design visible_4 --nm 380 --case 1 --N 8192 --check
python src/converge2d.py --design visible_4 --nm 380 --case 1 --N 6144 --span 0.006
python src/converge2d.py --design narrow_4 --nm 488 --case 2 --N 4096
python src/converge2d.py --design narrow_4 --nm 488 --case 2 --N 8192
python src/converge2d.py --design narrow_4 --nm 488 --case 2 --N 6144 --span 0.006
python src/finalize_runs.py
python src/execution_audit.py
```

二维加密需要数 GB 内存，运行时间明显长于一维。所有结果为浮点数值仿真。

## 数据对应

- designs.json：新独立设计的八组处方，包含正距离及优化初值记录。
- surfaces.csv：新处方每个 H 的物理映射；previous_p_audit.csv：旧版每个 H 的独立审查。
- wave.csv：648 条一维模型输出评分；outputs.npz 保存每条记录的 128 像素绝对功率。
- verification.json、convergence.json：解析一致性和一维采样检查。
- engineering.csv、sensitivity.csv：镀膜、基片、偏心、取向像素化等明确情景。
- nonparaxial.csv：完全相同 Jones 光路下 ASM 与 Fresnel 的成对差异。
- 2d.csv、2d_outputs.npz、2d_refinement.json：二维原始输出与加密检查，未收敛项不得当作性能定论。
- loss_bounds.json：未镀膜情景下固定像素任务的损耗下界。
- sufficient_tolerance_budgets.csv：分配 1% 像素误差时的保守充分公差条件。

材料型号只有动态相位玻璃明确为 N-BK7；PB 延迟是常双折射单层情景，未指定实际液晶材料。不要把这组情景数据解释为已验证的实物设计。
