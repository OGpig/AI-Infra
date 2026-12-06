# models/

存放模型文件。**二进制不入 Git**（见根目录 `.gitignore`），本文件只记录"有哪些模型、从哪来、多大"。

## 命名

```
<网络>_<输入尺寸>_<精度>.rknn     例: yolov8n_640_int8.rknn
<网络>_<输入尺寸>.onnx            例: yolov8n_640.onnx
```

## 目录约定

| 位置 | 内容 |
|---|---|
| `models/*.onnx` | 转换输入（WIN 存放，转换时推到 VM） |
| `models/*.rknn` | 转换产物（WIN 归集，部署时推到 BOARD） |
| `datasets/calib.txt` | INT8 量化校准集清单（每行一个样本路径，**VM 上**） |

## 模型台账

| 模型 | 来源 | 输入 | 精度 | 大小 | 备注 |
|---|---|---|---|---|---|
| mobilenetv2-12_fp16.rknn | VM 自带 `/home/tronlong/rknn_model_zoo/examples/mobilenet/model/mobilenetv2-12.onnx` | mobilenetv2-12.onnx | FP16 | 7,640,625 B | 已转换并部署；未测 NPU 推理或分类精度 |

## 校验和

转换后建议记录，便于确认"板上跑的就是这个文件"：

```bash
sha256sum models/*.rknn     # [VM] 或 [BOARD]，各自从项目根目录执行
```

2026-12-06：输入 ONNX 的 SHA-256 为 `10c7eccc10d48a50265ed7904e00673690d56d1653a8e1e90a4b2b69e5add47a`；
输出 RKNN 的 SHA-256 为 `382ca68fb2005a0ee9c521d9fdc1438ccf5fd7f454626a1c3c71600deae310a4`（三端一致）。
