# RGBNT201 文本标注

当前配置为每个同步三元组读取 RGB、近红外和热红外的逐图描述。将以下六个 JSON 放入 `DATA/RGBNT201/text/`，文件名中的近红外和热红外缩写分别为 `NI` 和 `TI`。

| 划分 | RGB | NIR | TIR |
| --- | --- | --- | --- |
| 训练 | `train_RGB.json` | `train_NI.json` | `train_TI.json` |
| 测试 | `test_RGB.json` | `test_NI.json` | `test_TI.json` |

下载文件见 [IDEA 的 RGBNT201 文本标注](https://github.com/924973292/IDEA/tree/main/QwenVL_Anno/RGBNT201/text)。加载逻辑见 [RGBNT201_Text.py](../data/datasets/RGBNT201_Text.py)。
