<div align="center">

# JESD-ReID

**Aligning without Homogenizing: Jointly Explainable Common-Specific Decomposition for Multi-Modal Object Re-Identification**

Sichen Shao<sup>*</sup>, Xingguo Xu<sup>*</sup>, Peize Li, Yuansheng Gao, Zijun Zhou, Junjie Cao<sup>✉</sup>

<sup>*</sup> 共同第一作者　　<sup>✉</sup> 通讯作者

[方法简介](#方法简介) · [实验结果](#实验结果) · [快速开始](#快速开始) · [代码导航](#代码导航)

</div>

## 方法简介

同一身份在 RGB、近红外和热红外图像里既有共同的外观线索，也有只在某个传感器上清晰可见的细节。JESD-ReID 给“共有”一个可以计算的定义：三个传感器的观测能够由同一个潜在码通过各自的字典联合解释。这个定义使我们可以单独检验，共享求码到底改善了哪部分表征。

![JESD-ReID 的研究动机](assets/motivation.png)

## 框架

![JESD-ReID 的整体架构](assets/framework.png)

1. **形成观测。** 共享查询结合逐图文本描述，从三路 CLIP 视觉 token 中分别提取语义观测。
2. **分解和对齐。** 联合岭回归求出共享码。模态字典由共享基底和低秩修正组成，各路解码得到 common 特征。原 token 减去解码结果即为该路残差。模型分别约束 common 描述子和残差内部的局部关系。独立码对照为每路观测分别求码。
3. **聚合和检索。** 六个专家对应三个传感器的 common 与特有分支。当前 RGBNT201 版本还用同身份跨相机的训练配对，为三个特有专家拟合低秩校正。校正作用于原融合路径和特有区域读出。推理只使用当前样本的特征。

## 实验结果

以下为本仓库保存的 **RGBNT201 配对专家校正版**。836 个查询使用原图及水平翻转，保留逐图描述和相机信息，按描述子距离直接排序。同身份且同相机的图库项按协议排除。

| 种子 | 共享码 mAP (%) | 共享码 Rank-1 (%) | 独立码 mAP (%) | 独立码 Rank-1 (%) |
| --- | ---: | ---: | ---: | ---: |
| 1111 | 82.931 | 87.919 | 82.703 | 87.799 |
| 1112 | 82.965 | 88.158 | 82.805 | 87.799 |
| 1113 | 82.985 | 88.278 | 82.813 | 87.919 |
| **平均** | **82.960** | **88.118** | **82.774** | **87.839** |

共享码在三个种子上均领先，按未舍入数据计算，平均高 **0.187 个 mAP 百分点**。固定共享码检查点，在推理时关闭全部专家校正，平均 mAP 为 82.563%。只让校正进入原融合路径时，增量小于 0.001 个百分点；让校正进入特有区域读出时，平均提高 0.399 个百分点。相同监督和检索头下，普通残差读出也达到 82.985%。这组结果直接反映了区域读出对跨相机校正的利用。新版单独移除形变采样的影响尚待实测。[六组完整结果](assets/rgbnt201_results.json)

## 快速开始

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

持有定版实验包时，从原始归档恢复下列权重。脚本逐个校验 20 个文件的 SHA-256，已恢复且内容一致的文件会跳过。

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

### 3. 评测发布的检查点

```bash
python test.py --config_file configs/RGBNT201/JESD.yml --seed 1111 --code-mode shared
```

种子可选 `1111`、`1112`、`1113`，求码方式可选 `shared` 或 `independent`。每组结果默认写入 `replay/<seed>_<mode>_relation/`，其中 `result.json` 的 `scores.both` 对应上表，`frozen`、`native` 和 `region` 分别对应原检查点、仅校正原融合路径和仅校正区域读出。各路径的 NPZ 保存逐查询结果。

### 4. 重新拟合专家并评测

根目录的 `train.py` 从所选种子和求码方式的冻结底模出发，用训练集重新拟合三个特有专家的校正器。拟合使用 888 个训练三元组，涵盖 171 个身份，其中 51 个身份提供跨相机配对。重新拟合和正式评测均需要 CUDA。

```bash
python train.py --config_file configs/RGBNT201/JESD.yml --seed 1111 --code-mode shared
python test.py --config_file configs/RGBNT201/JESD.yml --artifact refit/1111_shared/paired_calibration.pt --out replay/refit_1111
```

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
