# 导出和核验 Qwen2.5-Coder-3B-Instruct LoRA

本目录脚本针对 `training.model.Adapt` 的 36 层 q/v 适配器。每层包含两个投影，每个投影包含 A 和 B 两个 FP32 矩阵，合计 3,686,400 个参数。秩为 16，alpha 为 32。基础模型需按授权另行取得。

## 离线导出

从仓库根目录运行，假定脚本位于 `export/`。输出目录必须是新目录。可通过 `--sha256` 指定已知的原始检查点摘要。

```bash
python3 -B export/test_export.py
python3 -IB export/export_adapter.py runs/first.safetensors my_adapter --include-native --scale 1
(cd my_adapter && shasum -a 256 -c SHA256SUMS)
```

默认仅生成 PEFT 文件、转换记录和校验清单。使用 `--include-native` 可同时得到可由 `training.model.restore` 加载的 `native.safetensors`。若开发集选择的缩放系数为 0.5，则导出时使用 `--scale 0.5`，导出后加载任一格式都不要再次缩放。转换时用 FP32 系数缩放 B，保持 A 不动。转换程序只需要 Python 标准库。

## 核验推理结果

在可用 CUDA、PyTorch 2.10、Transformers 4.57.6、Accelerate 1.12、safetensors 和 PEFT 0.18.1 的环境中运行。使用原始未缩放的检查点和一个全新输出目录。离线解压的 PEFT 可通过 `--peft-lib` 指定包含 `peft/` 的目录。

```bash
PYTHONPATH=. python3 -B export/verify_alignment.py runs/first.safetensors checked_adapter \
    --base /path/to/Qwen2.5-Coder-3B-Instruct --scale 1 --report check.json
```

脚本只比较三个自拟输入的输出分数，不运行生成程序。读取报告中的 `peft_vs_native` 和 `aligned_vs_native`。前者检查标准 PEFT 加载，后者使用 `peft_precision.evaluation_precision(model)` 对齐 BF16 舍入。原生实现先把增量转为 BF16 再加到主分支，标准 PEFT 的运算顺序可能导致差异。启用对齐时应使用单个未合并的 default 适配器，并配合 `model.eval()`、`torch.inference_mode()`，关闭自动混合精度。单个推理检查无法保证所有批次和硬件生成完全一致。

## Apple Silicon 本地推理

在独立的 Python 3.12 环境中安装 Mac 依赖。使用自有原生适配器和已获许可的未修改基础模型。请从仓库根目录运行。

```bash
python3 -m pip install -r export/requirements-mac.txt
python3 mac_cli.py --base "$MODEL_DIR" --adapter runs/first.safetensors
python3 mac_cli.py --base "$MODEL_DIR" --adapter runs/first.safetensors --problem problem.txt --sample --seed 95171
```

默认演示两数求和。使用自己的 UTF-8 题面时可通过 `--problem` 传入。再加上 `--feedback report.txt` 可根据公开错误重写，额外指定 `--code failed.py` 则会同时提供旧程序。脚本只打印生成文本。Mac 使用 MPS，正式评测使用 CUDA，生成结果可能有差异。此版本在 M5、16 GB 内存、macOS 26.6 上验证过加载和生成。
