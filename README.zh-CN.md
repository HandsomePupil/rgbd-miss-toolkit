# RGB-D Miss Toolkit

在自己的 Python 环境中，用 **DepthTrack_Miss v5** 和 **RGBD1K_Miss v5** 训练、评测 RGB-D 或 RGB-X 跟踪器。两套基准的第二路输入都是深度，初始化帧两路完整。[English](README.md)

已有权重可在 [Setup](#1-setup) 后直接进入 [Test](#4-test)。需要训练时，见 [Train](#3-train)。

## 1. Setup

### 安装到自己的跟踪器环境

首次使用时，克隆或解压工具包。把下面两个目录和已有 Conda 环境名改为服务器上的实际值，在 Bash 中运行。

```bash
TRACKER_DIR="/srv/projects/your-tracker"       # 自己的跟踪器项目根目录
TOOLKIT_DIR="/srv/tools/rgbd-miss-toolkit"    # 解压后含 setup.sh 的目录
TRACKER_ENV="your-tracker-env"                # conda env list 中已有的 Python 3.10+ 环境名

conda activate "$TRACKER_ENV" &&
  cd "$TRACKER_DIR" &&
  bash "$TOOLKIT_DIR/setup.sh"
```

安装脚本会校验随包提供的两份 v5 测试清单。跟踪器项目中尚无 `paths.local.json` 时，脚本会创建这个配置文件。后续命令都在同一环境和跟踪器项目根目录执行。

- **使用 venv** 时，将 `conda activate` 那一行替换为 `source "/path/to/venv/bin/activate" &&`，并填入实际路径。
- **离线安装**时，在 `setup.sh` 命令末尾加 `--wheel "/your/downloads/rgbd_miss-0.3.2-py3-none-any.whl"`，指向本机同版本的 wheel。

### 准备原始数据

从数据集作者处下载彩色帧、深度图和框标注。测试根目录的下一级是各条序列。工具包在读取原始帧时应用 v5 掩码。

| 原始数据入口 | `--dataset` 取值 | 测试根目录下的示例 | 每条序列的框标注 | v5 测试清单 |
|---|---|---|---|---|
| [DepthTrack](https://github.com/xiaozai/DeT) | `depthtrack` | `pigeon04_wild/` | `groundtruth.txt` | [序列与缺失条件](rgbd_miss/data/DepthTrack_Miss_v5/assignment.csv) |
| [RGBD1K](https://github.com/xuefeng-zhu5/RGBD1K) | `rgbd1k` | `cart1/` | `groundtruth_rect.txt` | [序列与缺失条件](rgbd_miss/data/RGBD1K_Miss_v5/assignment.csv) |

两库每条序列的首帧文件都是 `color/00000001.jpg` 和 `depth/00000001.png`。

适配器收到的 `frame.rgb` 和 `frame.x` 分别是 JPEG 和深度 PNG 字节，缺失的一路为 `None`。只解码可用的输入。若模型需要两个张量，可按可见帧的尺寸构造占位张量，在归一化、融合和模板更新时使用 `frame.availability`。

## 2. 两套缺失数据集如何构造

**5 种时序模式各配 30%、60%、90% 三档缺失率，共 15 种条件。** 每帧沿用原始帧号和标注框。`(RGB, Depth)` 掩码中，`(1,1)` 表示两路可用，`(1,0)` 表示只有 RGB，`(0,1)` 表示只有深度。

**第 1 帧两路完整，并提供任务初始框。** 缺失采样覆盖第 2–T 帧，预测区间长 `L = T − 1`，缺失帧数为 `n = floor(rate_percent × L / 100)`。清单直接记录首帧 `[1,1]`，读取器会拒绝不符合该约定的初始状态。

![五种 v5 时序示例各有一帧完整初始化及 20 帧预测区间。60% 对应其中 12 帧缺一路。−D 表示缺深度，−R 表示缺 RGB，括线标出连续或交替区间。](docs/figures/missing-patterns.png)

**随机**模式随机选帧，再为每帧随机选一路隐藏。**连续**模式在一个区间内隐藏同一路。**交替**模式将一个区间分成最多四个近等长的子段，轮流隐藏 RGB 和深度。**连续＋随机**和**交替＋随机**将一半缺失帧（向下取整）放在对应区间，其余从区间外随机抽取。

![3,001 帧 v5 序列由一帧完整初始化和 3,000 帧预测区间组成。30%、60%、90% 分别对应预测区间中的 900、1,800、2,700 帧缺一路，其余 2,100、1,200、300 帧完整。](docs/figures/missing-rates.png)

预测区间实际缺失率为 `n/L`，全时间线实际缺失率 `n/T` 单独报告，两者都合计缺 RGB 和缺深度的帧。每帧至少保留一路输入。只有初始化帧被预留为完整，第 2 帧起按采样结果确定可用性。

**训练**按回放抽取条件，同一时刻作为模板、搜索帧或记忆观测时共用相同可用性。**测试**固定每条序列的条件和掩码。v5 保留 v4 的序列分组和缺失方向语义。DepthTrack 沿用 FlexTrack 的序列分组，RGBD1K 按长度分层分组。两库在 30%/60%/90% 下分别有 15/15/20 和 17/17/16 条序列。每库 50 条测试序列，每条分别用缺失输入和完整输入运行一次，两库共 **200 条轨迹**。[FlexTrack 序列分组来源](https://huggingface.co/datasets/taryya/RGBX-Missing)

`T ≤ 1` 或缺失预算为零时会报错。连续＋随机至少需要 2 个缺失帧，交替至少需要 2 个，交替＋随机至少需要 4 个。训练抽到无法实现的短序列条件时计入采样机会并跳过。原生采集状态显示初始化帧缺一路时会报错。初始配对记忆可在真实观测、深度和区域有效性满足准入条件时，使用首帧和初始框建立。

Toolkit 0.3.2 只更新评分器。v5 协议、掩码和清单与 0.3.1 完全一致，默认随机种子仍为 **42**。已有的 0.3.1 轨迹可直接重新评分，无需重新运行跟踪器。

**v4 冷启动压力测试**保留独立掩码和发布文件。它在全部 T 帧上抽样，包含初始化帧，预算为 `floor(rate_percent × T / 100)`。校验、推理、评分和导出时显式使用 `--protocol v4`，结果单独报告。

## 3. Train

### 1）准备训练数据和适配器

使用工具包的训练循环时，在 `paths.local.json` 的 `datasets.depthtrack` 和 `datasets.rgbd1k` 中分别填写以下路径。相对路径以 JSON 所在目录为准。[配置示例](examples/paths.example.json)

| 字段 | 填写什么 |
|---|---|
| `train_root` | 训练集目录，包含训练和验证名单中的序列。RGBD1K 只使用有标注的帧。 |
| `train_list`、`validation_list` | 训练、验证名单，每行一个序列 ID，两份名单不能重复。RGBD1K 保留 `类别/序列` 路径。 |
| `test_root` | 测试集目录，用来检查是否与训练或验证重复。不用测试集时填 `null`。 |

在自己的跟踪器项目中创建 `my_adapter.py`，实现 `make_trainer(*, stage, seed, checkpoint)`。它返回的训练器需实现 `initialize`、`predict`、`loss`、`optimize` 和 `save`。若要试跑示例，可将示例复制为 `demo_adapter.py`，并将训练和测试命令中的模块名改为 `demo_adapter`。[可运行的训练与测试适配器](examples/causal_training.py)

### 2）检查划分并启动训练

```bash
CONFIG="./paths.local.json"          # 已填写的数据配置文件
TRAINER="my_adapter:make_trainer"    # 自己可导入的 Python 模块:工厂函数
WEIGHTS="./runs/mytracker-v1.pt"     # 训练要新建的权重文件
EPOCHS=1                            # 试跑轮数，可调整
REPLAYS=128                         # 每轮采样机会数，可调整
SEED=42                            # 随机种子

python -m rgbd_miss audit-splits --config "$CONFIG" --inspect-files &&
  python -m rgbd_miss train --config "$CONFIG" --trainer "$TRAINER" \
    --epochs "$EPOCHS" --replays-per-epoch "$REPLAYS" --seed "$SEED" --output "$WEIGHTS"
```

每次训练为 `WEIGHTS` 指定一个新文件名。若要从已有权重开始，在 `train` 命令末尾加 `--checkpoint "/path/to/starting-weights"` 并替换路径。

### 在自己的训练代码中使用

每次取训练样本时，先为整条序列生成一份掩码，再按原始帧索引读取模板帧和搜索帧。同一帧多次使用时共用这份掩码。帧索引从 0 开始，`global_index` 是本轮的样本编号。示例中的 `seq` 提供序列长度、数据集名、序列 ID 和两路图像的读取函数。

```python
from rgbd_miss import read_observation, sample_replay

mask = sample_replay(seq.frame_count, dataset=seq.dataset, sequence_id=seq.id,
                     seed=42, epoch=epoch, sample_index=global_index,
                     native=getattr(seq, "native", None))

def load_frame(i):
    return read_observation(i, mask.at([i])[0], seq.read_rgb, seq.read_x)

init_frame = load_frame(0)
templates = [load_frame(i) for i in template_ids]
searches = [load_frame(i) for i in search_ids]
```

本例从第 0 帧开始。若从同一序列的中间开始，选择掩码已经是 `(1,1)` 且有初始框的帧，后续取帧继续使用原来的掩码。若单独定义一段训练序列（episode），传入这段序列的真实长度和原生采集状态，并把局部索引对应到原始帧；它的真实起点必须有两路输入。

## 4. Test

### 1）接入跟踪器

测试已有权重只需原始测试集和测试适配器。在 `my_adapter.py` 中实现 `make_tracker(*, checkpoint)`，加载自己的权重，为每条序列返回新的跟踪器。`initialize(frame, init_box)` 接收首帧和初始框。`track(frame)` 返回 `Prediction(xywh, confidence)`，框坐标使用原图像素，置信度在 [0,1]。若跟踪器判断目标缺席，返回 `Prediction(None, None)`。[接口示例](examples/causal_training.py)

### 2）运行固定缺失和完整对照

按自己的跟踪器和测试数据修改下面的变量。示例使用 DepthTrack。

```bash
DATASET="depthtrack"                  # depthtrack 或 rgbd1k
PROTOCOL="v5"                        # v5 主测试，或 v4 冷启动压力测试
TEST_ROOT="/data/DepthTrack/test"     # 与 DATASET 对应的原始测试集根目录
TRACKER="my_adapter:make_tracker"     # 自己可导入的跟踪器工厂
WEIGHTS="./runs/mytracker-v1.pt"      # 已存在的权重文件，可直接使用自己的权重
RUN_ID="mytracker-v1"                # 标识这组模型配置和权重
RESULTS="./results/$RUN_ID"          # 轨迹输出根目录，新实验换目录

python -m rgbd_miss run --dataset "$DATASET" --protocol "$PROTOCOL" --root "$TEST_ROOT" \
  --tracker "$TRACKER" --checkpoint "$WEIGHTS" --tracker-id "$RUN_ID" \
  --condition both --results "$RESULTS"
```

`both` 将 v5 的两组轨迹写入 `$RESULTS/v5/DepthTrack_Miss/{missing,complete}/`。单序列试跑可加 `--sequence pigeon04_wild`，并使用单独的 `RESULTS` 目录。评分时使用全部 50 条序列的结果。

### 3）评分并切换数据集

在同一个 Bash 中分别打印固定缺失与完整输入的分数。

```bash
for CONDITION in missing complete; do
  python -m rgbd_miss score --dataset "$DATASET" --protocol "$PROTOCOL" --root "$TEST_ROOT" \
    --results "$RESULTS" --condition "$CONDITION" --evaluator vot-lt
done
```

评测 RGBD1K 时，将 `DATASET` 改为 `rgbd1k`，`TEST_ROOT` 改为其原始测试集根目录，再运行推理和评分命令。该库 v5 轨迹写入 `$RESULTS/v5/RGBD1K_Miss/{missing,complete}/`。推理和评分使用同一 `PROTOCOL`。v4 沿用 `$RESULTS/<dataset>/{missing,complete}/` 目录布局。

默认使用 `--evaluator vot-lt`，按 [VOT Toolkit 0.5.3](https://pypi.org/project/vot-toolkit/0.5.3/)（`votrgbd2021`）评分。评分器汇总所有序列的置信度，选取最多 100 个阈值，逐阈值对各序列的精确率和召回率取平均，报告最大 F 及对应的精确率、召回率。无有效标注框或框面积为 0 时，目标视为缺席。评分器从首帧图像头读取尺寸，用于裁剪越界框。

我们用 5 个跟踪器在两个数据集上分别核对完整输入和缺失输入的结果。20 组比较中，精确率、召回率和 F 分数与 VOT Toolkit 0.5.3 的差值均小于 0.01 个百分点。

复现 0.3.1 的分数时，改用 `--evaluator diagnostic-v1`：采用 101 个固定阈值和连续坐标 IoU，跳过无有效标注框的帧。如有独立的在场标注，在 `run` 和 `score` 中都传入 `--presence-file 文件名`（1 在场、0 缺席、−1 跳过）。评分 JSON 会记录评分器名称；使用自定义标注或无法读取图像尺寸时，`official_parity` 为 `false`。VOT 导出选项见 `python -m rgbd_miss export-vot --help`。
