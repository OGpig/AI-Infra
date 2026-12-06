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
| `qwen2.5-0.5b_fp16.rkllm` | Qwen/Qwen2.5-0.5B-Instruct | chat | FP16 | 1214.8 MiB | 对照组，2 GB 板上仅剩 40 MiB 余量 |
| `qwen2.5-0.5b_w8a8.rkllm` | 同上 | chat | W8A8 | 747.1 MiB | 14.7 tok/s |
| `qwen2.5-0.5b_w4a16.rkllm` | 同上 | chat | W4A16_g128 | 587.2 MiB | **推荐**，17.3 tok/s |

## 校验和

转换后建议记录，便于确认"板上跑的就是这个文件"：

```bash
md5sum models/*.rknn        # [VM] 或 [BOARD]
```
