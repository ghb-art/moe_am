# 复核与重建

## 先核对结果

建议使用 Python 3.12。在仓库根目录执行以下命令，可以直接检查数据划分、公开文件和逐题统计。核查工具只使用 Python 标准库，读取二进制文件时只计算校验值。报告将批量输出 token 数除以所有请求的端到端时间之和得到输出速率，因此不能直接对表中的 TPOT 取倒数来复算该列。

```bash
python3 -B dataset/restore.py
python3 -B results/verify_results.py
```

[运行资源表](verification/runtime.csv)汇总 28 次验收，包括 20 次实测和 8 次建库或校准。CPU 配额取自内核的 cpu.max，显存取自整卡采样，主机内存列是对应容器的限制。原始运行环境和资源管理日志未公开。

## 核对输入

从[指定版本的 WildChat](dataset/README.md)取得所需的 Parquet 文件。下列命令假定数据位于仓库旁的 WildChat-4.8M 目录，私有输入输出放在仓库外。重建使用 pyarrow 22.0.0 与 tokenizers 0.23.2，无需下载任何模型权重。

```bash
python3 -B restore_metadata.py --root ./models --tokenizer-only
python3 -B dataset/restore.py --source ../WildChat-4.8M \
  --tokenizer ./models/DeepSeek-V2-Lite-604d5664/tokenizer.json \
  --output ../private/wc_only_v1/inputs
python3 -B dataset/restore.py --verify ../private/wc_only_v1/inputs
PYTHONPATH=project python3 -B -m moe_am.wc_qwen_reference \
  --inputs ../private/wc_only_v1/inputs \
  --tokenizer ./models/Qwen3.6-35B-A3B-995ad96e/tokenizer.json
```

实验采用 Qwen2Tokenizer 的预分词规则。直接读取 Qwen 文件内置的正则表达式时，D3 有一条输入因 Unicode 组合标记的划分产生差异，该条不属于 D1 或 D2。[校验器](project/moe_am/wc_qwen_reference.py)应用实验分词规则后核对 1,600 题的有序摘要，无需逐条公开输入指纹。

## 取得模型和依赖

```bash
python3 -B restore_metadata.py --root ./models
python3 -B restore_metadata.py --root ./models --verify-only
python3 -B restore_models.py models.json --root ./models --dry-run
python3 -B dependencies/restore_sources.py --root ./third-party --fetch
python3 -B dependencies/restore_sources.py --root ./third-party --verify
```

上述模型命令下载 13 个配置和分词相关文件并预览权重下载计划。两套模型的 30 个权重分片合计 103,317,403,352 字节。需要时在有足够空间的机器上移除 `--dry-run`，或使用 `--verify-only` 核查已有分片。可用 `--repo deepseek-ai/DeepSeek-V2-Lite` 或 `--repo Qwen/Qwen3.6-35B-A3B` 单独选择模型。下载的文件不会自动执行。

推理使用的 CUDA 工具链、容器与原生库需要自行配置。见[第三方依赖](dependencies/README.md)、[运行库版本](runtime_deps/moe_am_runtime_versions.json)和[补充 Python 依赖](project/requirements.txt)。历史 DALI 的 CPUInfer 和 GGML 组件依赖旧版源码包，与公开上游提交有差异。

## 源码与历史版本

- [D1 的 79 项源码记录](verification/d1.json)在导出前均匹配当时的源码快照。[D2 的 52 项记录](verification/d2.json)中有 34 项匹配，其余 [18 个历史版本](verification/d2-source-versions.json)涉及 17 个文件。历史结果可核对，现有源码未必能完整复现实验时的 D2 实现。
- 清单中的 original_sha256 来自实验配置，snapshot_matches 指未经发布处理的快照是否与该记录相符，public_sha256 用于核对本仓库内的具体文件。路径替换等修改会改变文件的摘要。运行目录下保留历史配置和实验记录，另选空目录启动新的实验。
- 公开版用 `/opt/moe/project` 和 `/opt/moe/data` 表示代码与数据的挂载位置。基础模型应位于代码挂载点的 models 子目录，输入目录为数据挂载点下的 results/wc_only_v1/inputs。上游源码按 dependencies 中的路径映射到 project 或数据目录的 execution 子目录。
- GPU 控制器的原始服务名称、GPU 标识、运行租约、主机监控接口和机器专用恢复条件已去除。启动推理需要对接本地只读资源观察器、设备和 cgroup 限制。默认资源观察器会阻止未配置的任务。原调度器依赖的历史命令模板已独立保留。旧研究脚本的部分样本 ID 已替换为本地示例名，历史实验的全部中间产物不在本轮发布范围内。
- 五种方法均含本项目的模型适配，参考[各方法入口](README.md)。[本地建库](results/README.md)使用 64 条历史输入。校准集独立包含 50 条请求。保留了 ProMoE 的 132 份预测器和 4 份 DALI 校准残差。加载 TorchScript 前请确认文件来源和校验值。

以下命令运行不依赖 GPU 的调度、报告和计时测试。缺少可选依赖或本地冻结输入时，相关测试会跳过。

```bash
cd project
python3 -B -m unittest tests.test_wc_timing tests.test_wc_queue_d1 tests.test_wc_report tests.test_wc_dashboard tests.test_wc_d1_finish
```
