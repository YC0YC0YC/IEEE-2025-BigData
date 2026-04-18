# IEEE BigData 2025 自杀风险预测 —— 源代码说明

这份代码是 IEEE BigData 2025 自杀风险检测任务的提交版本。任务本身是给定一个用户在 Reddit 上的若干条帖子（含时间戳），判断其自杀风险等级（0~3 四级，从无风险到有过尝试）。

整体思路比较常规：先用在心理健康语料上继续预训练过的 MentalRoBERTa 编码每条帖子，再用一个小的 Transformer 把同一用户多条帖子的时序关系聚起来，最后同时走 CORAL（序回归）和普通分类头两路输出，用集成平均做最终判决。训练上用 5 折交叉验证 + 加权采样 + Focal/CE/CORAL 三路联合 loss 来压类别不平衡。

## 目录结构

```
.
├── README.md
├── env.yml                         # conda 环境导出
├── data/                           # 输入数据
│   ├── train_xiu.csv               # 训练集
│   └── evaluate_on_leaderboard.csv # 榜单待评估数据
├── models/
│   └── mental/                     # MentalRoBERTa 本地权重 + tokenizer
├── outputs/                        # 训练/推理产物（默认空，跑完自动生成）
│   └── ANEWlytics.xlsx             # 现在已有的提交结果
├── src/                            # 主代码
│   ├── train.py                    # 早期版本：RoBERTa + CNN + BiLSTM
│   ├── suicide_risk_prediction.py  # 主训练脚本（5 折、CORAL、层次化 Transformer）
│   └── inference.py                # 推理：5 模型集成
├── ablation/                       # 四组消融实验，每组独立脚本
│   ├── 1_baseline/          # 完整模型（参照组）
│   ├── 2_no_transformer/    # 去掉用户级 Transformer，换成均值池化
│   ├── 3_no_features/       # 不使用时间间隔 & 文本统计特征
│   └── 4_simple_loss/       # 只用带权 CE，去掉 CORAL
└── figures/                        # 论文出图用的 matplotlib 脚本
    ├── 热力图.py / 饼状图.py / 性能对比.py
    ├── 可视化交叉验证.py / 数据扩充柱状图.py
    └── 英文脚本.txt
```

> `data/`、`models/mental/`、`outputs/` 在 `.gitignore` 里，仓库里只留占位 `.gitkeep`，实际文件需要自行获取（见下文「准备数据和权重」）。

所有脚本都以 `Path(__file__).resolve().parents[N]` 为根锚，从哪个目录执行都能跑通。训练产物（checkpoint、json、混淆矩阵图）统一落到 `outputs/`；消融实验的 JSON 结果仍然留在各自子目录，方便和脚本对照。

数据字段说明：`post_sequence` 是按时间排好的帖子列表（字符串形式的 Python list，代码里用 `ast.literal_eval` 解析），`created_utc` 是对应的时间戳列表，`suicide_risk` 是 0/1/2/3 的整数标签，`user_id` 仅用于追踪，不进模型。

## 模型结构

文件里定义在 `src/suicide_risk_prediction.py::HierarchicalSuicideRiskModel`。简要地说：

1. **帖子级编码**：MentalRoBERTa 取 `[CLS]` 向量，每条帖子截到 512 token。底层 embedding 和前 6 层冻结，只微调后面几层，显存友好也防过拟合。
2. **时间间隔嵌入**：相邻两条帖子的间隔（以天计，clamp 到 365）过一个 `Linear + LayerNorm + ReLU` 映射到 hidden_size，加到第 2 条开始的帖子向量上。
3. **用户级 Transformer**：3 层、8 头、GELU 激活的 `TransformerEncoder`，对 5 条帖子序列建模。
4. **Attention Pooling**：用一个可学习 query 做 multi-head attention 聚合，得到用户表示。
5. **统计特征分支**（可选，默认开）：每条帖子取 `[字符数, 词数, ! 数, ? 数]` 共 20 维，过两层 MLP，再和 Transformer 输出拼接走融合层。
6. **双输出头**：
   - `CORALLayer`：输出 `num_classes - 1 = 3` 个 logit，对应 $P(y>0), P(y>1), P(y>2)$，用序回归处理标签本身有序的特点。
   - 标准分类头：普通 4 类 softmax。
7. **集成预测**：两个头各自给一个预测，取平均再四舍五入。

loss 是 `CombinedLoss = 0.5·CORAL + 0.3·CE(with label smoothing) + 0.2·Focal`，CE 和 Focal 都带 balanced 类别权重。

`src/train.py` 是早期的简单版本（CNN + BiLSTM），现在已经不是主 pipeline，保留只是为了对比和追溯。

## 环境

推荐用 conda：

```bash
conda env create -f env.yml
conda activate suicide
```

关键依赖：`torch`, `transformers`, `scikit-learn`, `pandas`, `tqdm`, `matplotlib`, `seaborn`, `openpyxl`。`env.yml` 是在 Linux 上导出的完整环境，跨平台直接装可能会有包冲突，如果只是要跑起来，只装上面这几个核心包也够。

## 准备数据和权重

仓库出于合规和隐私考虑**没有打包数据和预训练权重**，clone 后需要自己补两样东西：

**1. MentalRoBERTa 权重 → `models/mental/`**

许可证是 CC-BY-NC-4.0 且是 HuggingFace 上的 gated model，需要先到 [mental/mental-roberta-base](https://huggingface.co/mental/mental-roberta-base) 申请访问、接受条款。拿到权限之后：

```bash
huggingface-cli login   # 用带权限的 token
huggingface-cli download mental/mental-roberta-base --local-dir models/mental
```

或者直接用 Python：

```python
from huggingface_hub import snapshot_download
snapshot_download(repo_id="mental/mental-roberta-base", local_dir="models/mental")
```

**2. 训练/评估数据 → `data/`**

数据来自 IEEE BigData 2025 竞赛，需从组委会渠道获取。拿到之后放成：

```
data/train_xiu.csv
data/evaluate_on_leaderboard.csv
```

CSV 列格式：`suicide_risk, post_sequence, created_utc, user_id`（`evaluate_on_leaderboard.csv` 没有 `suicide_risk` 列）。`post_sequence` 和 `created_utc` 都是 Python list 的字符串形式（可以直接被 `ast.literal_eval` 解析）。

## 训练

```bash
python src/suicide_risk_prediction.py
```

会自动：

1. 读 `data/train_xiu.csv`，把字符串列表字段解析成真实 list。
2. 按 `StratifiedKFold(n_splits=5)` 切 5 折，每折独立训练最多 20 epoch，带 early stopping（patience=5，监控 val macro-F1）。
3. 每折 `outputs/fold_{k}_best_model.pt` 保存最好那一轮的权重 + 优化器状态 + config。
4. 最后把 5 折的 OOF 预测拼起来，算整体 macro-F1 / MAE / quadratic-kappa，画混淆矩阵 `outputs/confusion_matrix.png`，汇总到 `outputs/kfold_results.json`。

几个可能需要改的超参都在 `Config` 类里：`batch_size`、`num_epochs`、两路学习率、`use_amp`（默认开混合精度）、`scheduler_type`（cosine / linear）等。显存吃紧的话把 `batch_size` 降到 4、`gradient_accumulation_steps` 加大就行。

## 推理

训完之后直接：

```bash
python src/inference.py
```

默认读 `data/evaluate_on_leaderboard.csv`，自动加载 `outputs/fold_1_best_model.pt` … `outputs/fold_5_best_model.pt`，对每个样本让 5 个模型各自前向，logit 平均后出预测，写到 `outputs/ANEWlytics.xlsx`。

脚本顶上有个 `prediction_mode` 开关，可以切：

- `'ensemble'` —— CORAL 头和分类头的预测取平均（默认）
- `'coral'` —— 只用 CORAL 头
- `'class'` —— 只用标准分类头

我们最终提交版本用的是 `'coral'`，经验上在这个任务上 CORAL 头对少数高风险类的召回更稳。

## 消融实验

`ablation/` 下每个子目录都是一个自包含脚本，跑法一样：

```bash
python ablation/1_baseline/1.py
python ablation/2_no_transformer/2.py
python ablation/3_no_features/3.py
python ablation/4_simple_loss/4.py
```

每个脚本跑完会在当前子目录吐一个 JSON（`ablation_result_*.json`），记录 `val_f1 / val_mae / val_kappa`。四组消融对应论文里的 Table：完整模型 vs 去掉 Transformer vs 去掉时间/统计特征 vs 去掉 CORAL。

注意脚本里还留有一段 dummy 数据兜底：如果 `data/train_xiu.csv` 不存在，会自动生成一份玩具数据占位，用于快速跑通流程。真实实验前请确认 `data/train_xiu.csv` 存在且正确。

## 论文配图

`figures/` 里是画论文图用的脚本，数据基本是直接硬编码在脚本里的（从训练日志里复制过来的），跑一下就能出 PDF/PNG。所有脚本都统一配了 Times New Roman 字体和 Type 42 embedded font，能直接通过 IEEE PDF eXpress 的校验。

- `热力图.py` —— 混淆矩阵
- `饼状图.py` —— 类别分布
- `性能对比.py` —— 原始 vs 增强数据集的 F1/MAE/Kappa 柱状图
- `可视化交叉验证.py` —— 5 折训练/验证损失曲线
- `数据扩充柱状图.py` —— 回译 + 外部数据扩增前后的样本量对比

## 一些可能踩的坑

- CSV 里 `post_sequence` 和 `created_utc` 是字符串化的 Python list。脚本里有兜底解析：优先 `ast.literal_eval`，失败再按 `|||`、`\n`、`;` 等分隔符切。如果自己造数据，尽量用标准 `repr(list)` 格式，省事。
- 原数据有脏字符（像 `__` 代替引号/撇号之类的），现在没做统一的 normalize，模型是连着脏字符一起学的，别忙着清洗。
- `src/inference.py::_parse_times` 里有个已知 bug：`x.split(sep) if s.strip()` 中的 `s` 未定义，这段分支只在数据格式非常规时才会走到，常规情况下走 `ast.literal_eval` 分支就结束了，不影响主流程。要改的话把 `if s.strip()` 改成列表推导里定义过的变量名即可。
- 5 折每折都会存完整 checkpoint（含优化器状态），一份大约 500MB+，`outputs/` 磁盘要留够。
- 推理脚本加载 checkpoint 用了 `weights_only=False`，这是因为保存时 pickle 了整个 `Config` 对象。跨机器复用权重的时候，保证 `Config` 类定义可导入就行。

## 伦理声明

这个任务涉及自杀风险，模型输出**不是临床诊断**，仅限研究用途。真实场景下任何风险判断都应交由专业人员。数据来自公开 Reddit 帖子，MentalRoBERTa 预训练阶段也只用匿名公开内容，没有采集用户画像。

如果你或身边的人正在经历心理困扰，请拨打当地心理援助热线（中国大陆：北京心理危机研究与干预中心 010-82951332 / 010-62713000；全国心理援助热线各地另有分机），或向专业精神科医生求助。
