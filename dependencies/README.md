# 五种基线的第三方依赖

[sources.json](sources.json) 记录 7 个上游仓库的提交、91 个文件的相对路径和 SHA-256。对照所用的训练脚本与推理代码有时分属不同仓库。清单以本次归档的适配器为准，D2 早期代码的版本差异仍按实验记录处理。

| 基线 | 固定版本 | 文件数 | 用途 |
|---|---|---:|---|
| FineMoE | [IntelliSys-Lab/FineMoE-EuroSys26 · 80717e96](https://github.com/IntelliSys-Lab/FineMoE-EuroSys26/tree/80717e96e6f52aaad6032b8844d6973a2daccca6) | 31 | Python 包、缓存派发器、构建配置和依赖锁 |
| ProMoE | [promoe-opensource/promoe · 022f8b22](https://github.com/promoe-opensource/promoe/tree/022f8b22dc11c5fdfbbcee831f6628c14bccf6dd) | 8 | C++ 调度器、LRU 和预测器 |
| ProMoE 训练 | [promoe-opensource/sparse-llm-cache-scripts · a3643fc8](https://github.com/promoe-opensource/sparse-llm-cache-scripts/tree/a3643fc81fc321289f71bff22023cb76dc83654e) | 1 | 分头训练脚本 |
| DALI | [weihai-98/DALI · 67a0c916](https://github.com/weihai-98/DALI/tree/67a0c9163339e7c994c455c9907b29a4bd3b0714) | 20 | 调度、校准、注意力和 CUDA 扩展源码 |
| FATE | [FFFzy/Fate_open · f7c0eebc](https://github.com/FFFzy/Fate_open/tree/f7c0eebc9648b0335c2f18a85acf88a438096480) | 20 | 量化、ARC、预取和模型实现 |
| Mixtral Offloading | [dvmazur/mixtral-offloading · ce545188](https://github.com/dvmazur/mixtral-offloading/tree/ce545188b804238f0b23a59fc45e6a8f8b390c40) | 7 | 缓存、专家调度、打包和 Triton 内核 |
| HQQ | [mobiusml/hqq · 37502bea](https://github.com/mobiusml/hqq/tree/37502bea31f2969c6680c0c4a88ca74b3bb234a5) | 4 | Mixtral Offloading 固定的量化实现 |

## 从公开上游恢复源码

在仓库根目录执行下列命令。脚本只用 Python 标准库，建议 Python 3.11 及以上。第一行按清单下载缺失文件并校验，第二行仅做离线复核。如果目标文件已存在且内容不同，脚本会报错并保留原件。

```bash
python3 dependencies/restore_sources.py --root ./third-party --fetch
python3 dependencies/restore_sources.py --root ./third-party --verify
```

单独恢复 ProMoE 时，同时指定推理和训练两个来源。

```bash
python3 dependencies/restore_sources.py --root ./third-party --fetch --project ProMoE --project ProMoE-trainer
```

恢复后的 `execution/` 和 `project/vendor/` 均位于指定目录下，按清单对应的相对路径供适配器读取。运行时还需根据本机目录设置挂载或路径映射。恢复脚本只处理所列文本文件，既不加载下载的代码，也不安装 Python 包或编译扩展。使用各上游的文件时请遵循相应许可。

## 编译和版本差异

[builds.json](builds.json) 保存历史构建的部分包版本、源码与二进制摘要。编译器、ABI 和链接方式均会影响二进制摘要。公开版未附预编译动态库、第三方 Python 安装目录、CUDA 工具链、历史运行包或模型权重。

- **FineMoE** 的 Qwen 路径保留原始两字节路由系数。DeepSeek 路径采用 FP32 系数。[单行补丁](finemoe-fp32.patch) 记录了缓存派发器如何调整复制字节数，原文件适用 [Apache 2.0](FineMoE-LICENSE)。`wc_finemoe_assets.py` 已对单独的编译副本做同样转换。保留未修改的上游目录用于散列核验，避免对原件重复应用补丁。
- **DALI** 的公开版调度和 CUDA 扩展源码由清单恢复。历史 CPUInfer 和 GGML 组件来自单独的旧版源码包 `DALI-1.zip`。其 CPUInfer 实现与上述公开提交有差异。仅下载清单不能重建这部分历史二进制。已有对应原包的使用者可核对 [摘要](builds.json)，在独立工作副本中使用 [旧版兼容性脚本](dali_tools/prepare-source.py)。该脚本会就地修改旧版副本，不能应用于公开调度代码。
- [DALI 工具](dali_tools/) 保留 [许可](dali_tools/LICENSE)、CUDA 构建脚本及旧版 Q4_0 转换和 CPU 检查脚本。工具使用原构建容器内的 `/prep` 和 `/dali` 挂载点。Q4_0 用于历史兼容流程。两轮实验的实际量化配置以相应运行记录为准。
- **ProMoE** 的适配器从已核验的源码中抽取 C++ 定义并加入线程和模型接口。恢复的上游训练文件仍需项目提供的数据集、归一化和网络适配。**FATE** 与 **Mixtral Offloading** 同样依赖项目中的模型接口与调度适配。

发布前已从上述固定提交重新下载清单中的 91 个文件并离线复核。另在副本上核对了 FineMoE 补丁输出和 DALI 旧版兼容脚本处理的 8 个源码或配置文件。检查范围限于文件和源码转换，未在新环境中重建 CUDA 扩展或重新测量推理速度。
