# RK3588 推理代码（明火烟雾 / 安全帽）

本目录是渔船智能管理平台在 **RK3588 板端本地推理** 的代码：明火烟雾与安全帽两个
YOLOv8n 模型已转成 RKNN 格式，海上无信号也能跑，不依赖远程服务。

| 文件 | 说明 |
|---|---|
| `infer.py` | 板端推理（rknn-toolkit-lite2）：图片/视频/RTSP/摄像头输入，letterbox 预处理，DFL+NMS 后处理，画框保存，JSON 结果输出 |
| `convert.py` | PC 端 ONNX → RKNN 转换脚本（FP16 / INT8 量化、校准集参数），换模型重转用 |
| 本文件 | 板端环境安装、运行命令、量化说明、平台集成接口 |

模型文件（仓库根目录下）：

| 模型 | 类别（索引顺序） | ONNX（转换源） | RKNN FP16 | RKNN INT8 |
|---|---|---|---|---|
| 明火烟雾 | `0: smoke`、`1: fire` | `fire-smoke/fire-smoke-yolov8n-rkopt.onnx`（拆分检测头）；另有原始标准版 `fire-smoke/fire-smoke-yolov8n.onnx` | `fire-smoke/fire-smoke-yolov8n-fp16.rknn` | `fire-smoke/fire-smoke-yolov8n-int8.rknn` |
| 安全帽 | `0: Hardhat`、`1: NO-Hardhat` | `helmet/helmet-yolov8n.onnx`（拆分检测头） | `helmet/helmet-yolov8n-fp16.rknn` | `helmet/helmet-yolov8n-int8.rknn` |

> **为什么用拆分检测头 ONNX**：标准 Ultralytics 导出的 YOLOv8 ONNX 是单输出
> `(1, 6, 8400)`，DFL/Softmax 在图内。实测（rknn-toolkit2 2.3.2）明火烟雾标准版
> FP16 能转、模拟推理与 ONNX 一致，但 **INT8 量化后类别分数被压到 0**（12 张测试图
> 最高置信度全为 0），不可用。因此两个模型都改用拆分检测头导出：每个 stride
> （8/16/32）分别输出 box 分支 `(1,64,H,W)` 与 cls 分支 `(1,2,H,W)` 共 6 个输出，
> DFL 解码与 NMS 放在 `infer.py` 后处理。这与 Rockchip rknn_model_zoo 的做法一致。
> `infer.py` 同时兼容标准单输出格式的自定义 RKNN 模型。

## 板端环境安装

板端只需要 **rknn-toolkit-lite2**（PC 端的 rknn-toolkit2 不能装板子上，也不要混用）。
本仓库模型由 rknn-toolkit2 **2.3.2** 转换，板端驱动/运行时需与之匹配：

- 板端 `librknnrt.so`（RKNPU 驱动运行时）版本应 **≥ 2.3.2** 对应版本；太旧会报
  `init_runtime` 失败或模型版本不兼容。查看版本：
  `strings /usr/lib/librknnrt.so | grep -i "librknnrt version"`（路径以板子镜像为准，
  常见还有 `/usr/lib/aarch64-linux-gnu/librknnrt.so`）。
- Python 版 lite2 与 librknnrt 版本要配套，官方发布在
  https://github.com/airockchip/rknn-toolkit2/tree/master/rknn-toolkit-lite2
  按板子 Python 版本选 wheel（aarch64）。很多 RK3588 厂商镜像已预装，先检查：
  `python3 -c "from rknnlite.api import RKNNLite; print('ok')"`。
- 依赖：`numpy`、`opencv-python`（或厂商镜像自带）。`infer.py` 不依赖 torch/ultralytics。

```bash
# 示例：板端安装（wheel 文件名按实际 Python 版本与 lite2 版本调整）
pip3 install rknn_toolkit_lite2-2.3.2-cp310-cp310-manylinux_2_17_aarch64.manylinux2014_aarch64.whl
pip3 install numpy opencv-python
```

## 运行命令

```bash
cd rk3588-inference

# 图片：明火烟雾 INT8，保存画框图与 JSON
python3 infer.py --model fire-smoke --quant int8 \
    --source test.jpg --output result.jpg --json result.json

# 图片：安全帽 FP16（默认量化档位），JSON 打印到 stdout
python3 infer.py --model helmet --source test.jpg

# 视频文件：逐帧 JSON（每帧一行）写入文件，画框视频另存
python3 infer.py --model helmet --quant int8 \
    --source deck.mp4 --output deck_result.mp4 --json deck_result.jsonl

# RTSP 摄像头流（渔船平台典型接法）
python3 infer.py --model fire-smoke --quant int8 \
    --source rtsp://192.168.1.10:554/stream1 --json fire.jsonl

# 多模型并行时各绑一个 NPU 核，避免抢核抖动
python3 infer.py --model fire-smoke --quant int8 --core-mask 0 --source rtsp://...
python3 infer.py --model helmet    --quant int8 --core-mask 1 --source rtsp://...

# 自定义 RKNN 与类别名
python3 infer.py --rknn /path/model.rknn --classes smoke,fire --source a.jpg
```

主要参数：`--conf` 置信度阈值（默认 0.25）、`--iou` NMS 阈值（默认 0.45）、
`--core-mask auto|0|1|2|0_1|0_1_2` NPU 绑核、`--output` 画框结果路径、
`--json` JSON 输出路径（不指定打印 stdout）。

输入约定：RGB、uint8、letterbox 到 640×640（填充 114）；归一化 /255 已通过转换时的
mean/std 写进模型，`infer.py` 已按此预处理，集成时不要再做一遍归一化或 BGR/RGB 互换。

## FP16 vs INT8 与重新校准

- **FP16**（`--quant fp16`，默认）：不量化，精度与 ONNX 基本一致（模拟推理输出与
  ONNX 相关系数 ≈1.0），体积约 7 MB，速度慢于 INT8。适合先上板验证精度基线。
- **INT8**（`--quant int8`）：体积约 4 MB，NPU 速度最快。模拟推理验证中安全帽
  INT8 与 ONNX 输出相关系数约 0.99，12 张测试图最高置信度与 FP16 接近。

> ⚠️ **INT8 校准警告**：本仓库 INT8 模型的校准集是公开 **COCO128 的 100 张图片**
> （letterbox 到 640），**不是真实渔船场景**，仅用于验证量化管线。正式上板前必须用
> 真实渔船摄像头画面（几百张，覆盖白天/夜晚补光/逆光/雨雾/不同点位）重新校准转换，
> 否则精度可能大幅下降。重新校准在 PC 上做：

```bash
# PC 端（x86_64 Linux，Python 3.12 实测可用）
pip install rknn-toolkit2==2.3.2 "numpy<=1.26.4" setuptools==75.8.0
# 准备校准集清单 calib.txt：每行一张真实场景图片路径（建议 200~500 张）
python3 convert.py --onnx ../fire-smoke/fire-smoke-yolov8n-rkopt.onnx \
    --output ../fire-smoke/fire-smoke-yolov8n-int8.rknn \
    --quantize int8 --dataset calib.txt
python3 convert.py --onnx ../helmet/helmet-yolov8n.onnx \
    --output ../helmet/helmet-yolov8n-int8.rknn \
    --quantize int8 --dataset calib.txt
```

校准图片会被工具包缩放到 640×640；建议预先按推理相同的 letterbox 方式处理
（等比缩放+114 灰边），与板端预处理严格一致。重转后先在 PC 上用模拟推理
（`load_onnx`+`build` 后 `init_runtime()` 不带 target）与 FP16 对比输出，
再上板实测帧率与精度。

## 性能预期（量级参考，未上板实测）

640×640 输入、YOLOv8n、RK3588 单核：官方基准 INT8 纯推理约 76 FPS，
社区保守实测约 32~52 FPS；FP16 明显慢于 INT8。端到端还要扣 letterbox、DFL 解码、
NMS 与视频解码的 CPU 开销，多路视频/多模型时按保守值预算并绑核（`--core-mask`）。
以上为公开基准量级，**本仓库模型尚未在真实 RK3588 板子上实测**，上板后以
`infer.py` 打印的平均纯推理 ms/帧为准。

## 与渔船平台集成：输出 JSON 格式

图片模式输出一个 JSON 对象；视频/RTSP 模式每帧输出一行 JSON（JSON Lines），
平台侧逐行读取即可。坐标为**原图**像素坐标 `bbox_xyxy=[x1,y1,x2,y2]`。

```json
{"model": "fire-smoke", "source": "test.jpg", "image_size": [1920, 1080], "infer_ms": 13.2,
 "detections": [
   {"class_id": 1, "class_name": "fire", "confidence": 0.87, "bbox_xyxy": [812.0, 340.5, 960.2, 512.8]},
   {"class_id": 0, "class_name": "smoke", "confidence": 0.63, "bbox_xyxy": [780.0, 180.0, 1010.0, 420.0]}
 ]}
```

视频帧记录多两个字段：`"frame": 帧号`、`"timestamp": Unix 时间戳（秒）`。

集成建议（海上场景）：单帧检测不要直接报警——明火烟雾做时序确认（连续多帧命中+
持续时间阈值，防晚霞/蒸汽/反光误报），未戴安全帽结合人员跟踪与多帧投票，
并加告警冷却；验收用自有摄像头点位留出集看召回率与误报次/摄像头/天，
不要只看公开数据集 mAP。许可证提醒见仓库根 README（Ultralytics AGPL-3.0）。
