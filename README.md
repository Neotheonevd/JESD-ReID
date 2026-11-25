# JESD-ReID

**Aligning without Homogenizing: Jointly Explainable Common-Specific Decomposition for Multi-Modal Object Re-Identification**

JESD-ReID 用同步采集的 RGB、近红外（NIR）和热红外（TIR）图像检索同一身份。本仓库保存 2026-11-25 定版的 **RGBNT201 配对专家校正版**，包含共享码、独立码、相同设置下的三个种子，以及从冻结检查点拟合和评测专家校正的入口。

## 方法

1. **形成观测。** 共享查询在逐图文本描述的条件下，从 CLIP 视觉 token 中提取少量语义观测。三个传感器分别保留自己的观测。
2. **联合解释。** JESD 用一个潜在码，通过三个模态字典同时拟合这些观测。字典由共享基底和模态相关的低秩修正组成。解码出各路 common 特征后，从原视觉 token 减去对应的 common 特征，得到特有残差。这里的“共有”由联合拟合目标定义，残差仍可能携带相机或传感器变化。独立码对照为每路观测分别求码。
3. **校正特有分支。** 同一个人在两台相机下的外观会变化。训练时用同身份跨相机的区域特征差，为 RGB、NIR、TIR 三个特有专家各拟合一个低秩校正。拟合使用 888 个训练三元组，覆盖 171 个身份，其中 51 个身份提供跨相机配对。三个 common 专家沿用原权重。测试时从当前样本的专家特征估计校正量，并送入原融合和特有区域读出。

## RGBNT201 结果

以下是 836 个官方查询的结果。推理使用原图与水平翻转，保留图像描述和相机信息，沿用约 0.05 的原融合权重。同身份、同相机的图库项按协议排除，直接以描述子距离排序，无重排序。

| 种子 | 共享码 mAP (%) | 共享码 Rank-1 (%) | 独立码 mAP (%) | 独立码 Rank-1 (%) |
| --- | ---: | ---: | ---: | ---: |
| 1111 | 82.931 | 87.919 | 82.703 | 87.799 |
| 1112 | 82.965 | 88.158 | 82.805 | 87.799 |
| 1113 | 82.985 | 88.278 | 82.813 | 87.919 |
| **平均** | **82.960** | **88.118** | **82.774** | **87.839** |

共享码在三组配对实验中均领先，平均差值为 **0.187 个 mAP 百分点**。固定共享码检查点，在推理时关闭全部专家校正，mAP 从 82.960% 降至 82.563%。单独保留校正进入原融合的路径，平均增量小于 0.001 个百分点。让校正进入特有区域读出，平均提高 0.399 个百分点。在相同监督、宽度、门值和检索头下，普通残差读出也达到 82.985%。因此这组实验最直接支持跨相机校正和区域读出的作用。新版单独去掉形变采样的消融尚待实测。六组完整指标见 [results.json](results.json)。

## 代码目录

| 位置 | 内容 |
| --- | --- |
| [scripts/expert_camera_offset.py](scripts/expert_camera_offset.py) | 配对方向拟合、三个特有专家的校正，以及原融合与区域分支的接入位置 |
| [scripts/fit_calibrated_experts.py](scripts/fit_calibrated_experts.py) | 从指定底模和训练集提取专家特征，拟合校正器 |
| [scripts/evaluate_calibrated_experts.py](scripts/evaluate_calibrated_experts.py) | 载入校正器，检查底模和读出哈希，评测四种校正路径 |
| [JESD_MIGRATION_20261121/code_deploy](JESD_MIGRATION_20261121/code_deploy) | 匹配训练、分解、区域描述子与关系传输实现 |
| [JESD_MIGRATION_20261121/controls](JESD_MIGRATION_20261121/controls) | 六个底模的配置、随机种子与来源校验值 |
| [JESD_REBUTTAL_20261108/manuscript_warm_transfer_src](JESD_REBUTTAL_20261108/manuscript_warm_transfer_src) | CLIP、模型、数据加载与上游训练代码 |
| [weights.sha256](weights.sha256) | 公共父权重、CLIP 权重和六组底模更新、区域读出、专家校正器的文件清单 |

## 复现

**1. 配置环境。** 从仓库根目录运行下列命令。原实验使用 Linux、Python 3.12、PyTorch 2.8、torchvision 0.23 和 timm 0.9.16。先安装与本机 CUDA 匹配的 PyTorch 和 torchvision，再安装项目依赖。正式评测入口需要 CUDA。

```bash
python -m pip install -r JESD_REBUTTAL_20261108/manuscript_warm_transfer_src/requirements.txt "timm==0.9.16"
```

**2. 准备数据和权重。** 将已有 RGBNT201 数据放到以下位置。图像、逐图描述和模型大文件单独保存。持有项目定版实验包时，用恢复脚本按 SHA-256 校验和解出所需权重。

```text
JESD_REBUTTAL_20261108/DATA/RGBNT201/
├── train_171/
├── test/
└── text/
```

```bash
python scripts/restore_weights.py /path/to/JESD_RGBNT201_paired_experts_20261125.zip
```

**3. 复现一组检索结果。** 以下命令评测种子 1111 的共享码模型。结果写入 `replay/1111_shared/result.json`，同目录的 NPZ 保存逐查询结果。JSON 中的 `both` 对应上面的主表，`native` 和 `region` 分别表示校正只送入原融合或区域读出，`frozen` 表示原检查点。

```bash
python scripts/evaluate_calibrated_experts.py \
  --work JESD_MIGRATION_20261121 --readouts readouts \
  --artifact experts/1111_shared_relation.pt --out replay/1111_shared
```

要复现另一组，将权重名中的种子换为 `1111`、`1112` 或 `1113`，求码方式换为 `shared` 或 `independent`，并使用对应的输出目录。校正器记录了对应底模和读出的哈希。

**4. 重新拟合配对专家。** 这一步冻结已有底模，从 RGBNT201 训练集重新拟合三个特有专家的校正器。随后可将评测命令的 `--artifact` 指向新生成的文件。

```bash
python scripts/fit_calibrated_experts.py \
  --work JESD_MIGRATION_20261121 --readouts readouts \
  --seed 1111 --code-mode shared --objective paired --out refit/1111_shared

python scripts/evaluate_calibrated_experts.py \
  --work JESD_MIGRATION_20261121 --readouts readouts \
  --artifact refit/1111_shared/paired_calibration.pt --out replay/1111_shared_refit
```
