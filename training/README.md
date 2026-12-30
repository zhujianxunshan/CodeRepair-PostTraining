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
