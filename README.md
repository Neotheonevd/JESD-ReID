<div align="center">

# JESD-ReID

**Aligning without Homogenizing: Jointly Explainable Common-Specific Decomposition for Multi-Modal Object Re-Identification**

<p><strong>Sichen Shao</strong><sup>†</sup>, <strong>Xingguo Xu</strong><sup>†</sup>, Peize Li, Yuansheng Gao, Zijun Zhou, Junjie Cao<sup>✉</sup></p>

<p><sup>†</sup> Sichen Shao and Xingguo Xu contributed equally and share first authorship.<br>
<sup>✉</sup> Corresponding author: Junjie Cao.</p>

[方法简介](#方法简介) · [实验结果](#实验结果) · [快速开始](#快速开始) · [代码导航](#代码导航)

</div>

## 方法简介

RGB、近红外和热红外都能提供身份线索，但同一人的某些细节可能只在一个传感器中清晰可见。对所有特征施加相同的跨模态对齐约束，可能会削弱这些细节。JESD-ReID 先用一个可计算的准则定义什么是“共有”，再分别处理共有成分和各模态保留的残差。

![JESD-ReID 的研究动机](assets/motivation.png)

## 框架

![JESD-ReID 的整体架构](assets/framework.png)

1. **用共享码定义共有成分。** 带有文本条件的共享查询从三路视觉 token 提取语义观测，让同一位置的查询槽在三个模态间对应。JESD 通过联合岭回归求一个潜在码，经由三个受约束的模态字典同时重建这些观测。字典共享一个基底，每个传感器保留低秩修正。各路重建解码回视觉 token 空间后得到共有特征，原 token 减去该特征即为该路的特有残差。
2. **按成分的作用对齐。** 对共有分支，低体积正则约束三路描述子共同张成的空间。对特有分支，关系最优传输匹配局部 token 的邻域距离结构，使跨传感器的局部关系可以对应，同时允许各路保留不同的特征值。
3. **聚合身份线索。** 六个轻量专家分别处理三种传感器的共有与特有分支。样本相关的门控决定每路贡献的强度，三路特征共同预测一张共享的可形变采样网格，决定融合时从哪些位置收集证据。

## 实验结果

论文 Table 1 报告三个数据集上的直接检索结果，均使用 CLIP 和图像描述，无重排序。RGBNT201 一行是三个随机种子的平均值。

| 数据集 | mAP (%) | Rank-1 (%) | 论文主表使用的描述子 |
| --- | ---: | ---: | --- |
| RGBNT201 | **82.6** | **87.6** | JESD 区域描述子 |
| RGBNT100 | **90.1** | **98.7** | JESD 描述子结合局部视觉特征和从图像描述中提取的车辆属性 |
| MSVR310 | **66.6** | **78.5** | 使用训练集车辆特征对描述子做场景校准 |

**共享码让身份线索更容易跨分支检索。** 在 RGBNT201 上，以一个解码后的共有分支作查询、另一个作图库，独立码的 mAP 为 **10.12%**，共享码为 **63.39%**。两种设置都输入全部三个模态。这项对照检验的是融合前共有表征的跨分支一致性。

**残差仍保留互补的身份线索。** 留出一路传感器的图像和文本，用其余两路预测该路的共有槽，检索 mAP 为 **52.80%**。再加入被留出传感器自身的实测残差，mAP 升至 **57.22%**。这说明残差为两路预测提供了额外的检索信息。

## 快速开始

下面的命令对应仓库归档的 **RGBNT201 配对专家校正版**。该版本额外拟合三个特有专家的跨相机校正器，共享码三种子平均 mAP 为 **82.960%**。复现此版本时以逐种子记录为准。[归档评测结果](assets/rgbnt201_results.json)

### 1. 环境

原实验使用 Linux、Python 3.12、PyTorch 2.8、torchvision 0.23 和 timm 0.9.16。先安装与 CUDA 匹配的 PyTorch 和 torchvision，再从仓库根目录安装其余依赖。

```bash
python -m pip install -r requirements.txt "timm==0.9.16"
```

### 2. 数据与预训练权重

将 RGBNT201 图像和逐图文本放在同一数据集目录下。文本文件名和下载位置见 [QwenVL_Anno](QwenVL_Anno/README.md)。

```text
DATA/RGBNT201/
├── train_171/
├── test/
└── text/
```

六份已拟合的专家校正器随仓库提供，覆盖三个种子的共享码和独立码。准备好数据后，用定版实验包恢复与之配套的 CLIP、初始化检查点、底模更新和区域读出。恢复脚本逐个校验 SHA-256，并跳过仓库中已经存在且一致的校正器。[已拟合的专家权重](PTH/experts)

```bash
python scripts/restore_weights.py /path/to/JESD_RGBNT201_paired_experts_20261125.zip
```

```text
PTH/
├── ViT-B-16.pt       # CLIP
├── initial.pth       # 共享的初始化检查点
├── models/           # 六组底模的参数更新
├── readouts/         # 对应的区域读出
└── experts/          # 对应的专家校正器
```

### 3. 直接使用已拟合的专家评测

运行 `test.py` 即可。它会按种子和求码方式加载配套校正器，并核对底模和区域读出的哈希。例如，下面的命令会加载 `PTH/experts/1111_shared_relation.pt`。

```bash
python test.py --config_file configs/RGBNT201/JESD.yml --seed 1111 --code-mode shared
```

种子可选 `1111`、`1112`、`1113`，求码方式可选 `shared` 或 `independent`。每组结果默认写入 `replay/<seed>_<mode>_relation/`，其中 `result.json` 的 `scores.both` 对应归档 JSON 中该种子和求码方式的指标，`frozen`、`native` 和 `region` 分别对应原检查点、仅校正原融合路径和仅校正区域读出。各路径的 NPZ 保存逐查询结果。

<details>
<summary>可选实验：从冻结底模重新拟合专家</summary>

根目录的 `train.py` 从所选种子和求码方式的冻结底模出发，用训练集重新拟合三个特有专家的校正器。拟合使用 888 个训练三元组，涵盖 171 个身份，其中 51 个身份提供跨相机配对。重新拟合和正式评测均需要 CUDA。

```bash
python train.py --config_file configs/RGBNT201/JESD.yml --seed 1111 --code-mode shared
python test.py --config_file configs/RGBNT201/JESD.yml --artifact refit/1111_shared/paired_calibration.pt --out replay/refit_1111
```

</details>

如需研究更早阶段的底模训练，共享码和独立码的配对训练实现和六组运行配置分别见 [engine/jesd/train_matched.py](engine/jesd/train_matched.py) 和 [configs/RGBNT201/runs](configs/RGBNT201/runs)。本次定版归档覆盖 RGBNT201。

## 代码导航

| 路径 | 内容 |
| --- | --- |
| [config](config) · [configs](configs) | 配置定义、按数据集组织的 YAML、定版运行配置与权重校验清单 |
| [QwenVL_Anno](QwenVL_Anno) · [data](data) | 文本标注说明、数据集读取、采样和数据增强 |
| [modeling](modeling) · [layers](layers) | CLIP、JESD 分解、角色专家、融合模块和损失函数 |
| [engine](engine) · [solver](solver) | 训练循环、配对底模训练、优化器和学习率调度 |
| [scripts](scripts) · [utils](utils) | 专家拟合与评测、归档恢复、诊断和通用工具 |
| [assets](assets) | 论文插图和当前版本的逐种子结果 |

JESD 分解和当前版本的专家校正分别见 [modeling/coda/jesd.py](modeling/coda/jesd.py) 和 [scripts/expert_camera_offset.py](scripts/expert_camera_offset.py)。项目沿用 IDEA 的部分数据与训练代码。[IDEA 原仓库](https://github.com/924973292/IDEA)
