# 训练代码

这是从实验脚本整理出的主实验训练路径，保留了原始模型分支、损失函数、生成停止条件和在线更新方式。公开版改用本地 JSONL 和独立的判题接口，去除了私有语料、任务调度脚本和逐条训练记录。自备数据上的训练结果会随样本、软件版本与设备变化。

## 环境与检查

从仓库根目录运行。训练需要支持 BF16 的 CUDA 设备和已获许可的 [Qwen2.5-Coder-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-Coder-3B-Instruct) 本地权重。原实验使用 PyTorch 2.10.0 和 Transformers 4.57.6。每个独立训练进程使用一张卡，多组随机种子或评测分片可分配到不同卡。输出仅包含自定义 LoRA 权重，使用本目录的 model.restore 加载。

```bash
python -m pip install -r training/requirements.txt
python -m unittest training.test_objectives -v
python -m training.train --help
```

单测使用 CPU 和合成词元，检查编辑对齐、梯度累积、奖励约束和两次策略更新。训练代码不会下载模型或执行提交的程序。

## 监督微调

每行提供一组授权的训练样本。下面用自造的加一题说明格式。

```json
{"id":"example-1","problem":"Read one integer and print its successor.","code":"print(int(input()))","feedback":"Input 2. Expected 3. Got 2.","target":"print(int(input()) + 1)"}
```

```bash
python -m training.train sft --model "$MODEL_DIR" --data train.jsonl --out runs/sft.safetensors --seed 17
```

冻结 BF16 底座，在每层查询和值投影添加 FP32、秩 16、缩放系数 2 的 LoRA 分支。对齐旧程序和目标词元，只在答案及结束标记上计算损失。纯删除时标记下一个目标位置。每个完整批次使用全批权重和归一化交叉熵，另在首个分歧位置加入旧词元的负对数补概率惩罚。目标含结束标记最多 769 个词元，提示与目标合计最多 3,650 个词元。

| 消融 | 参数 |
|---|---|
| 普通交叉熵 | `--gain 1 --ul 0` |
| 改动位置加权 | `--gain 4 --ul 0` |
| 加权和首次分歧惩罚 | `--gain 4 --ul 0.02` |

主实验使用 8,192 组样本，一个训练轮次，批量 32，AdamW 峰值学习率 0.0001。四个种子为 17、43、71 和 101。可调低 `--tokens` 减小微批，单个样本仍需能装入显存。

## 在线 GRPO

每行提供一个训练状态，字段为唯一字符串 id、problem、code 和 feedback。顺序固定，原实验使用 384 个训练状态。奖励仅来自训练分区。每步取 6 个状态，每个状态采样 6 个候选，温度 0.8，最多生成 768 个词元。

请自备可信的判题客户端模块，例如 `judge_client.py`。其 `score(candidates)` 接收字典列表，每个字典包含 id、state_id、code、tokens_in、tokens_out、closed 和 truncated。用 state_id 关联训练用例，通过独立隔离服务判定全部训练检查是否通过。客户端须返回以候选 id 为键的布尔值字典，判题失败应抛出异常。请勿在训练主机上执行候选程序。

```bash
python -m training.train grpo --model "$MODEL_DIR" --data states.jsonl \
    --parent runs/sft.safetensors --judge judge_client \
    --out runs/grpo.safetensors --seed 17
```

仅非空、未截断且通过检查的候选获得 1 分。跳过同奖组，按组内总体标准差归一化优势。两次更新共用采样时的词元对数概率和固定优势，先按候选长度归一化，再对有效组求平均。裁剪阈值 0.2，无参考策略惩罚，AdamW 学习率 0.000005。若全程没有有效组，程序退出并提示没有发生更新。

## 首答偏好训练

在已有的修复模型上继续训练。每对样本来源于同一道题的两次独立首答。输入只给题面，正确程序作为偏好答案，错误程序作为拒绝答案。请提供经过独立执行验证的 JSONL 或 gzip JSONL，每行包含以下字段。

```json
{"id":"toy","problem":"Read an integer n and print twice its value.","target":"print(2 * int(input()))","rejected":"print(3 * int(input()))"}
```

```bash
python -m training.preference --base "$MODEL_DIR" --parent runs/grpo.safetensors \
  --train private/pairs.gz --output runs/first.safetensors \
  --seed 43 --lr 4e-5 --beta 0.1 --batch 16 --anchor 0
```

父权重使用本仓库的原生适配器格式。模型以父权重为起点，保存一份冻结副本作为 DPO 参考。分别对两份答案的完整目标词元计算对数概率之和，扣除冻结参考值，然后用两者差计算负对数 sigmoid 损失。可通过 `--anchor` 增加正确答案的词元平均交叉熵。主实验保持为 0。一次遍历、固定学习率、梯度范数上限 1，样本数需为批大小的整数倍。种子只控制本阶段，旧版修复模型本身的训练种子为 17。

## 训练对照

```bash
python -m training.joint --base "$MODEL_DIR" --train private/repair.gz \
  --first 16 --count 8192 --batch 32 --output runs/mix.safetensors
python -m training.dual --base "$MODEL_DIR" --first private/first.gz \
  --repair private/errors.gz --judge my_judge --parent runs/grpo.safetensors \
  --fresh 6 --batch 8 --samples 6 --steps 48 --output runs/dual.safetensors
python -m unittest training.test_objectives training.test_joint training.test_dual training.test_preference -v
```

- `joint` 每批用指定数量的首答监督，其余用修复监督。按各任务的有效词元权重分别归一，再按样本数占比组合梯度。默认取同一批修复目标，可用 `--pool` 提供独立的题面和正确目标池。训练会创建输出目录，并拒绝覆盖已有检查点。
- `dual` 每一步在首答和修复两类提示中分别无放回抽样。首答文件含 id、problem，修复文件另含 code、feedback。每个提示采样 6 份答案。独立判题客户端 `my_judge.score` 依靠 state_id 查找训练用例，返回候选 id 到布尔值的映射。只对奖励有差异的组做梯度更新。该实验用静态修复输入，每一步实时采样新的候选解。
- [导出指南](../export/README.md)提供 FP32 原生权重到 PEFT 的转换与 BF16 舍入核对。只在隔离判题环境内运行模型生成的程序。

用 `python -m training.chosen --base "$MODEL_DIR" --parent runs/grpo.safetensors --train private/pairs.gz --output runs/positive.safetensors --seed 43` 可在相同的题面和正确程序上运行监督微调对照。默认批大小 16，学习率 4e-5。它不读取错误程序计算损失。两种方法训练步数相同，前向计算量不同。
