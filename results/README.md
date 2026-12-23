# 实验结果与核验

| 轮次 | 每个模型、每种方法的题数 | 数据表 | 详细记录 |
|---|---:|---|---|
| [D1 报告](wc_only_v2/reports/d1/report.md) | 80 | [汇总](wc_only_v2/reports/d1/summary.csv) · [八类统计](wc_only_v2/reports/d1/category.csv) · [逐题](wc_only_v2/reports/d1/per_request.csv) | [配置与指标](wc_only_v2/d1/) · [交互图表](wc_only_v2/reports/d1/comparison.html) |
| [D2 报告](wc_only_v1/reports/d2/report.md) | 400 | [汇总](wc_only_v1/reports/d2/summary.csv) · [八类统计](wc_only_v1/reports/d2/category.csv) · [逐题](wc_only_v1/reports/d2/per_request.csv) | [配置与指标](wc_only_v1/d2/) |

每轮均包含两个模型和五种方法，共计 4,800 次请求。D1 采用较新的 v2 实现，D2 保留先前 v1 的结果。两轮使用不同的运行配置，题目也有重叠。请在同一轮、同一模型内比较。D1 的 HTML 文件可下载到本地后用浏览器打开。

## 离线核验

在仓库根目录运行以下命令。只依赖 Python 3.11 及以上版本的标准库。脚本会把二进制文件当作字节流计算 SHA-256，无需加载模型或运行推理。

```bash
python3 -B results/verify_results.py
```

脚本检查 28 份本轮实验及资产记录和 1 份历史核查记录引用的 1,852 个文件，另校验 D1 的 5 个报告文件。随后从逐题指标重算 TTFT、TPOT、E2E、线性插值分位数、加权 TPOT 和输出长度等，并与 20 行汇总、160 行分类统计逐项比对。生成一个 token 就结束的请求没有解码步数，其 TPOT 留空。

- 逐题表中的 `index` 从 0 开始。通过[请求顺序表](../dataset/order.csv)中的 `d1_index` 或 `d2_index` 定位同一道题。图表的单题序号从 1 开始。
- 每个方法目录保留 `config.json` 和 `measurement.json`。相应的 `attempts` 子目录包含运行设置、显存采样和逐题指标。显存峰值是定期采样观测到的最大值。
- 公开版本省去原始请求标识、逐题输入输出指纹、生成序列和服务器管理信息，将运行路径转为相对路径。`measurement.json` 的 `files` 和 D1 报告回执的 `hashes` 对应公开文件。原始 `binding` 和配置中的版本指纹用于追踪历史运行。公开文件经过处理，不能直接用来恢复当时的队列状态。

## 预测器、校准与专家库

[D1 资产](wc_only_v2/assets/) 和 [D2 资产](wc_only_v1/assets/) 按模型分别归档。每轮保留 DeepSeek 的 26 个和 Qwen 的 40 个 ProMoE 预测器，以及各模型的 DALI 校准残差。校准清单中的 `train_indices` 和 `validation_indices` 对应校准集内从 0 开始的序号，分别包含 45 和 5 条记录。两轮共 132 个 TorchScript 文件及 4 个 BF16 残差文件。

FineMoE 的原始 `maps.npz` 存储逐 token 词嵌入，可通过模型词表反查文本。各个 `maps` 子目录仅发布 `routing_means.json` 与历史清单。矩阵第 i 行第 j 列是库中 1,000 条记录在第 i 个路由层对第 j 个专家的平均概率。DeepSeek 的矩阵为 26 × 64，Qwen 为 40 × 256。统计矩阵只能用来分析总体路由偏好，推理时仍需在本地建立逐 token 检索库。

本地建库步骤如下。

1. 使用[数据集工具](../dataset/)在受控目录中恢复 64 条独立的历史请求，并准备对应模型、原生缓存算子和运行环境。按模型使用其原生分词器。
2. 当前实现的建库入口为 `moe_am.wc_run` 的 `maps` 任务。按模型分别选择 `deepseek` 和 `qwen`，以 D1 为例，完成依赖与路径配置后可用 `python3 -B -m moe_am.wc_run check --family deepseek --task maps --tier d1` 检查配置。将 `check` 换成 `run` 才会执行建库。应使用新的输出目录，避免覆盖归档结果。
3. `wc_finemoe.py` 对每条历史请求取前 16 个输入 token，固定生成 16 个 token。最后生成的 token 没有后续前向计算，故共收集 64 × (16 + 16 − 1) = 1,984 次观测。作者的 ExpertMapStore 按容量保留 1,000 条记录，冻结后清空专家缓存再开始测量。检查本地清单中的观测条数、库容量和丢失更新数。历史 D2 的部分源码版本没有对应快照，不能保证重建出完全相同的文件。

## 历史核查

[旧版 DALI 配置](deepseek_qwen36_dali_release1600_v4/)与[早期 Qwen 的专家预测统计](deepseek_qwen36_wildchat1600_v2/qwen/accuracy/)用于追踪历史实验。后者保留 1,600 条独立编号的覆盖率和召回率等指标，未提供输出序列。它们不计入上表的 4,800 次请求，也不能作为本轮五种方法的 D3 速度结果。
