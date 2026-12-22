# 渔船智能管理平台 YOLO 模型合集（RK3588 本地推理）

本仓库汇集了可用于渔船智能管理平台四类安全检测（明火烟雾、安全帽、救生衣、灭火器）的公开 YOLO 模型权重，供在 **RK3588 板子本地实时推理**（海上无信号，不调用远程服务）时做原型验证与后续自训练基线。

> ⚠️ **许可证警告（重要）**：本仓库权重均来自公开开源模型，保留原始来源与许可证说明。Ultralytics YOLOv5 / YOLOv8 / YOLO11 官方为 **AGPL-3.0**，闭源商用、嵌入式/边缘设备部署需购买 Ultralytics Enterprise License，询价入口：https://www.ultralytics.com/license 。自训练模型同样受此约束；买授权不解决训练数据集本身的权利问题。避开 AGPL 的干净路线是 Apache-2.0 的 YOLOX 重训。各模型具体许可证见下表，商用前务必逐项核查。

> ⚠️ **精度口径**：下文 mAP 等指标均为原作者自报，未做第三方复测，更未在 RK3588 / 真实渔船场景实测，不能直接当工业验收结果。

## 模型清单

| 目录 | 检测类别 | 架构 | 输入尺寸 | 自报精度 | 来源 | 许可证 |
|---|---|---|---|---|---|---|
| `fire-smoke/` | 明火 fire、烟雾 smoke | YOLOv8n | 640×640 | mAP50 0.754、mAP50-95 0.430、Recall 0.688（D-Fire 测试集） | [rabahdev/fire-smoke-yolov8n](https://huggingface.co/rabahdev/fire-smoke-yolov8n)；ONNX 版 [tanzfisch/fire-smoke-yolov8n-onnx](https://huggingface.co/tanzfisch/fire-smoke-yolov8n-onnx) | AGPL-3.0 |
| `helmet/` | 戴安全帽 Hardhat、未戴 NO-Hardhat | YOLOv8n | 640×640 | mAP@0.5 0.836（验证集，约 19.7k 数据） | [keremberke/yolov8n-hard-hat-detection](https://huggingface.co/keremberke/yolov8n-hard-hat-detection) | 模型卡未明示，底层 Ultralytics AGPL-3.0 |
| `construction-hazard/` | 11 类工地危害：Hardhat / Mask / NO-Hardhat / NO-Mask / NO-Safety Vest / Person / Safety Cone / Safety Vest / machinery / utility pole / vehicle | YOLO11n、YOLO11s（legacy 版） | 640×640 | 未公布安全帽分项 mAP（原仓库 YOLO26 版自报 box mAP50-95：26n 0.4765 / 26s 0.5996，仅供参考） | [yihong1120/Construction-Hazard-Detection](https://huggingface.co/yihong1120/Construction-Hazard-Detection) | AGPL-3.0 |
| `ppe-extinguisher/` | 19 类 PPE，含灭火器 Fire_Extinguisher | YOLOv8s | 640×640 | 整体 mAP50 ≈ 0.76，未公布灭火器单类精度 | [killuminati1/construction-ppe-yolov8](https://huggingface.co/killuminati1/construction-ppe-yolov8/tree/main) | 模型卡标 Apache-2.0，但上游 Ultralytics AGPL，商用仍需核查 |

说明：

- `construction-hazard/` 只收录了 YOLO11 legacy 版（RK3588 的 RKNN 支持已验证路径）；原仓库的 YOLO26 版未收录（RKNN 支持未查证）。其中 `yolo11s.onnx` 约 37.9 MB，超过 GitHub 网页上传 25 MB 上限，未放入本仓库，需要时从原始链接下载：https://huggingface.co/yihong1120/Construction-Hazard-Detection （路径 `models/yolo11/onnx/yolo11s.onnx`）。`yolo11s.pt`（约 19.2 MB）已收录，可自行导出 ONNX。
- `helmet/` 原仓库只有 `best.pt`（无 ONNX），附带 `config.json` 记录输入尺寸与自报分数；部署时需自行导出 ONNX。
- `ppe-extinguisher/args.yaml` 为原训练参数（YOLOv8s、640 输入、60 epochs），供复现参考。
- `construction-hazard/class_names.txt` 为 11 类类别名，顺序即类别索引。

## 救生衣：无成熟开源权重，需自训练

调研结论：**是否穿救生衣没有满足工业级 + 权重代码齐全 + 可闭源商用的开源模型**，本仓库不收录权重。注意市面 PPE 模型检的是反光背心（Safety Vest），不是救生衣，不能直接用于未穿救生衣告警。

自训练冷启动数据集（公开数据 + 自有甲板数据微调）：

- CONTIL Life Jacket（wear / notwear，约 2.69k 张，CC BY 4.0）：https://universe.roboflow.com/contil-rn9fi/life-jacket-kt521
- galaxy1567 Life Jacket（wear / notwear，2,938 张，CC BY 4.0，与上可能重叠需去重）：https://universe.roboflow.com/galaxy1567-13ycg/life-jacket-l9nlc
- raptor_v2（life_jacket / life_ring 物体检测，4,483 张，Public Domain）：https://universe.roboflow.com/raptor-prf7x/raptor_v2

类别设计建议：标注 `person_wearing` / `person_not_wearing`，或 person + life_jacket 双检测做框关联；背对镜头、半身遮挡、未扣好等状态要在标注规范里先定义。

## 灭火器：自训练数据集补充

`ppe-extinguisher/` 的权重可做零样本基线，但灭火器单类精度未公布。工业级路径同样是自训练：

- koreat/fire-extinguisher（5,524 张，CC BY 4.0）：https://universe.roboflow.com/koreat/fire-extinguisher-yhw9m/dataset/3
- fireextinguisher-z5atr（3,262 张，CC BY 4.0）：https://universe.roboflow.com/fire-extinguisher/fireextinguisher-z5atr/dataset/2
- Onekode6（2,831 张，CC BY 4.0）：https://universe.roboflow.com/onekode6/fire-extinguisher-oixbq

合并前须统一标注口径（框瓶体还是箱体）、去重抽检。

## RK3588 部署路径

1. **转换工具**：RKNN-Toolkit2（PC 端 ONNX → RKNN 转换与 INT8 量化）：https://github.com/airockchip/rknn-toolkit2
2. **官方模型仓库**：rknn_model_zoo（YOLOv5/v8/v11 优化版 ONNX + 转换脚本 + Python/C++ 示例）：https://github.com/airockchip/rknn_model_zoo.git
3. **导出优化图**：自训或微调模型须用 Rockchip fork 导出（检测头拆分，DFL/NMS 移到 CPU 后处理；原版 ONNX 直接转会遇不支持算子 / CPU fallback）：
   - https://github.com/airockchip/ultralytics_yolov8
   - https://github.com/airockchip/ultralytics_yolo11
   - Ultralytics 官方 RKNN 导出文档：https://docs.ultralytics.com/integrations/rockchip-rknn
4. **性能量级**（640×640、INT8、单核、纯推理不含前后处理）：官方基准 YOLOv8n 76.3 FPS / YOLO11n 64.0 FPS，s 档 35–49 FPS；社区保守实测 n 档约 32–52 FPS，预算按保守值打折，端到端还要扣 letterbox、DFL、NMS 与视频解码的 CPU 开销。
5. **INT8 量化**：校准集须用几百张真实渔船场景图，预处理（mean/std、RGB/BGR、letterbox）与训练严格一致；校准得当时 mAP 损失约 0.4–1.4 个点，校准集不代表真实分布时可崩掉三分之一。先转 FP16 做基线，再 INT8 对比。

## 架构建议：四类合并为一个多类别模型

若四类看同一路画面，**强烈建议合并训练为一个多类别模型**（如 YOLO11s 或 YOLOX-s），单次推理出全部类别。四个独立模型等于同一帧重复跑 4 遍 backbone，算力浪费约 4 倍；合并后省下的算力可换 s 档提精度或多跑几路视频。

必须分开时：RK3588 NPU 三核共 6 TOPS，单实例默认只吃一核，须显式绑核（core_mask），否则多模型抢核、延迟抖动约 40%；3 个高频各占一核，第 4 个（如灭火器在位，慢变化）3–5 FPS 分时轮询；用 C++ / 多进程避免 Python GIL；RGA 做 resize / 色彩转换。

## 海上场景验收提醒

- **域偏移是最大风险**：公开模型多在工地/陆地数据上训练，海面反光、夜晚补光、雨雾、逆光、船体晃动、橙色工装与救生衣混淆，都会让自报 mAP 大幅缩水。验收必须用自有摄像头点位留出集（按船 / 日期 / 摄像头划分，不能随机抽帧），指标看未穿 / 未戴召回率与误报次/摄像头/天，而非 mAP 单值。
- **单帧不报警**：结合人员跟踪、多帧投票、区域规则、告警冷却；明火烟雾加时序确认与持续时间阈值，避免晚霞、蒸汽、反光误报。
- **授权先行**：闭源交付前二选一——买 Ultralytics Enterprise License，或用 Apache-2.0 的 YOLOX 重训避开 AGPL；数据集 CC BY 需署名，CC BY-NC / 学术条款的不能商用。

## 文件清单与 SHA256

下载日期：2026-12-22。以下 SHA256 为本仓库文件校验值（与原始 HuggingFace 文件一致，未做任何修改）。

| 文件 | 大小（字节） | SHA256 |
|---|---|---|
| `fire-smoke/best.pt` | 6,229,802 | `b91633799ceb052c814b4f8b77a37efc9a40f002d528df97d74463585fa4f28f` |
| `fire-smoke/fire-smoke-yolov8n.onnx` | 12,239,248 | `e0f424ebecedd80ba9be95e06d22a68015098762ceecade0eebfd3029a35f48c` |
| `helmet/best.pt` | 6,229,688 | `05ed3a517485292d42d6eb6c9be3987ea51cd162e04807d2741eadcac8a19e6c` |
| `helmet/config.json` | 161 | `3261315d2a490dfd5ef549aabaf6ff6141614fd7687200e88f302ed08084e738` |
| `construction-hazard/yolo11n.pt` | 5,446,547 | `f55600c106ba7952c64d2aec70dc673240b422bdbd989d395d301b0d5426b02b` |
| `construction-hazard/yolo11n.onnx` | 10,590,715 | `1eb7911cbfcae972da752a7cd9d3939c8e060f0bf0f7e8b4d0ab6cd979703165` |
| `construction-hazard/yolo11s.pt` | 19,153,626 | `5784502619f8d54d71530e0b36b6af3741a7bbfc2614d613c03eea33b0fa2b95` |
| `construction-hazard/class_names.txt` | 109 | `f8a5f120af5d179658b379d3f979a6391bcfa12b8400028c941e835bd8432cc3` |
| `ppe-extinguisher/best.pt` | 22,537,898 | `31ef3ca04a17cf545f3fcfc64c4af8993a41d52ccc460e82aff01d5354603533` |
| `ppe-extinguisher/args.yaml` | 1,801 | `add6de40f2c95ad2f0a26aece34b96d113e162b487c2945f4fec7f09046378a9` |

未收录（超 25 MB 网页上传上限）：`construction-hazard/yolo11s.onnx`（37,922,785 字节），原始链接见上文说明。

## 来源与致谢

所有权重版权归原作者所有，本仓库仅做汇集与说明，保留原始来源链接与许可证信息。如原作者要求移除，请联系仓库维护者。
