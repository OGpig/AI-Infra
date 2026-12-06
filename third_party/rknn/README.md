# rknn 运行时头文件与库

| 文件 | 来源 | 说明 |
|---|---|---|
| `include/rknn_api.h`、`include/rknn_matmul_api.h` | airockchip/rknn-toolkit2（`rknpu2/runtime/Linux/librknn_api/include/`） | 公开 API，可直接调用 |
| `lib/aarch64/librknnrt.so` | 板端 `/usr/lib/librknnrt.so` | 闭源运行时，仅用于链接；`.so` 不入库 |

冒烟测试：`src/cpp/rknn_matmul_smoke.cpp`（板上实跑返回 -5 = 参数校验生效，符号可用）。

```bash
aarch64-linux-gnu-g++ -O1 src/cpp/rknn_matmul_smoke.cpp \
  -Ithird_party/rknn/include -Lthird_party/rknn/lib/aarch64 -lrknnrt -o build/out/bin/rknn_matmul_smoke
```
