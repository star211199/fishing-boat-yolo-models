#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RK3588 板端 YOLOv8 推理（rknn-toolkit-lite2）。

支持两个模型（自动按输出格式适配后处理）：
  - fire-smoke 明火/烟雾、helmet 安全帽：均为拆分检测头 ONNX 转出的 RKNN，
    6 个输出（每个 stride 8/16/32 各一个 box 分支 (1,64,H,W) 与
    cls 分支 (1,nc,H,W) logits），DFL 解码在本文件后处理里做。
    （明火烟雾原标准 ONNX 图内含 DFL/Softmax，FP16 可转但 INT8 量化后
    类别分数被压到 0，故改用拆分头导出，见仓库 README。）
  - 自定义模型若是标准 Ultralytics 单输出 (1, 4+nc, 8400)
    （cxcywh + 已 sigmoid 分数），后处理同样自动适配。

输入约定：RGB、uint8、letterbox 到 640x640（填充 114），归一化 /255
已在 RKNN 转换时通过 mean/std 写进模型，板端直接喂 uint8。

用法示例（板子上）：
    # 图片，明火烟雾 INT8，保存画框图 + JSON
    python3 infer.py --model fire-smoke --quant int8 \
        --source test.jpg --output result.jpg --json result.json
    # 视频 / RTSP，安全帽
    python3 infer.py --model helmet --source rtsp://192.168.1.10/stream1
    # 自定义 RKNN 路径与类别名
    python3 infer.py --rknn /path/model.rknn --classes smoke,fire --source a.jpg
"""

import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

# 内置模型表：路径相对本文件所在目录（rk3588-inference/ 的上一级是仓库根）
_HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {
    "fire-smoke": {
        "classes": ["smoke", "fire"],
        "fp16": os.path.join(_HERE, "..", "fire-smoke", "fire-smoke-yolov8n-fp16.rknn"),
        "int8": os.path.join(_HERE, "..", "fire-smoke", "fire-smoke-yolov8n-int8.rknn"),
    },
    "helmet": {
        "classes": ["Hardhat", "NO-Hardhat"],
        "fp16": os.path.join(_HERE, "..", "helmet", "helmet-yolov8n-fp16.rknn"),
        "int8": os.path.join(_HERE, "..", "helmet", "helmet-yolov8n-int8.rknn"),
    },
}
STRIDES = (8, 16, 32)
REG_MAX = 16  # YOLOv8 DFL 每边分布的 bin 数，box 分支通道 4*REG_MAX=64


# ---------------------------------------------------------------- 预处理
def letterbox(img_bgr, imgsz=640, color=(114, 114, 114)):
    """等比缩放 + 灰边填充到 imgsz x imgsz，返回 RGB uint8 图与还原参数。"""
    h, w = img_bgr.shape[:2]
    scale = min(imgsz / w, imgsz / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(img_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((imgsz, imgsz, 3), color, dtype=np.uint8)
    pad_x, pad_y = (imgsz - nw) // 2, (imgsz - nh) // 2
    canvas[pad_y:pad_y + nh, pad_x:pad_x + nw] = resized
    rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
    return rgb, scale, pad_x, pad_y


# ---------------------------------------------------------------- 后处理
def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def decode_standard(output, num_classes):
    """标准单输出 (1, 4+nc, 8400)：cxcywh（640 坐标系）+ 已 sigmoid 的分数。"""
    pred = output[0].T  # (8400, 4+nc)
    cx, cy, w, h = pred[:, 0], pred[:, 1], pred[:, 2], pred[:, 3]
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1)
    scores = pred[:, 4:4 + num_classes]
    return boxes, scores


def decode_split(outputs, num_classes, imgsz=640):
    """拆分检测头 6 输出：box/cls 成对出现（stride 8、16、32 顺序）。

    box 分支 (1, 64, H, W) 是 DFL 分布 logits；cls 分支 (1, nc, H, W)
    是分类 logits（未过 sigmoid）。这里做 DFL 期望解码得到 ltrb 距离。
    """
    all_boxes, all_scores = [], []
    bins = np.arange(REG_MAX, dtype=np.float32)
    for i, stride in enumerate(STRIDES):
        box = outputs[2 * i][0]        # (64, H, W)
        cls = outputs[2 * i + 1][0]    # (nc, H, W)
        _, gh, gw = box.shape
        # DFL：(4, 16, H*W) -> softmax over 16 -> 期望距离（网格单位）
        dist = box.reshape(4, REG_MAX, gh * gw).astype(np.float32)
        dist = np.exp(dist - dist.max(axis=1, keepdims=True))
        dist /= dist.sum(axis=1, keepdims=True)
        ltrb = (dist * bins[None, :, None]).sum(axis=1)  # (4, H*W) 左/上/右/下
        # 网格中心点（网格单位）
        gy, gx = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
        cx = (gx.reshape(-1) + 0.5).astype(np.float32)
        cy = (gy.reshape(-1) + 0.5).astype(np.float32)
        x1 = (cx - ltrb[0]) * stride
        y1 = (cy - ltrb[1]) * stride
        x2 = (cx + ltrb[2]) * stride
        y2 = (cy + ltrb[3]) * stride
        all_boxes.append(np.stack([x1, y1, x2, y2], axis=1))
        all_scores.append(_sigmoid(cls.reshape(num_classes, -1).T.astype(np.float32)))
    return np.concatenate(all_boxes, axis=0), np.concatenate(all_scores, axis=0)


def nms(boxes, scores, iou_thresh):
    """纯 numpy NMS（单类），返回保留的索引。"""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0, x2 - x1) * np.maximum(0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while len(order) > 0:
        i = order[0]
        keep.append(i)
        if len(order) == 1:
            break
        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest]); yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest]); yy2 = np.minimum(y2[i], y2[rest])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[rest] - inter + 1e-9)
        order = rest[iou <= iou_thresh]
    return keep


def postprocess(outputs, class_names, conf_thresh=0.25, iou_thresh=0.45,
                scale=1.0, pad_x=0, pad_y=0, orig_w=None, orig_h=None, imgsz=640):
    """把 RKNN 原始输出解码成检测列表（坐标还原到原图）。自动识别输出格式。"""
    nc = len(class_names)
    if len(outputs) == 1:
        boxes, scores = decode_standard(np.asarray(outputs[0], dtype=np.float32), nc)
    elif len(outputs) == 6:
        boxes, scores = decode_split([np.asarray(o) for o in outputs], nc, imgsz)
    else:
        raise ValueError(f"不支持的输出个数: {len(outputs)}，"
                         f"shapes={[np.asarray(o).shape for o in outputs]}")

    class_ids = scores.argmax(axis=1)
    confidences = scores.max(axis=1)
    mask = confidences >= conf_thresh
    boxes, class_ids, confidences = boxes[mask], class_ids[mask], confidences[mask]

    detections = []
    for cid in range(nc):  # 逐类 NMS
        idx = np.where(class_ids == cid)[0]
        if len(idx) == 0:
            continue
        for k in nms(boxes[idx], confidences[idx], iou_thresh):
            j = idx[k]
            x1, y1, x2, y2 = boxes[j]
            # 去掉 letterbox 填充、还原到原图坐标
            x1 = (x1 - pad_x) / scale; x2 = (x2 - pad_x) / scale
            y1 = (y1 - pad_y) / scale; y2 = (y2 - pad_y) / scale
            if orig_w is not None:
                x1 = min(max(x1, 0), orig_w); x2 = min(max(x2, 0), orig_w)
            if orig_h is not None:
                y1 = min(max(y1, 0), orig_h); y2 = min(max(y2, 0), orig_h)
            detections.append({
                "class_id": int(cid),
                "class_name": class_names[cid],
                "confidence": round(float(confidences[j]), 4),
                "bbox_xyxy": [round(float(v), 1) for v in (x1, y1, x2, y2)],
            })
    detections.sort(key=lambda d: -d["confidence"])
    return detections


def draw(img_bgr, detections):
    for d in detections:
        x1, y1, x2, y2 = [int(v) for v in d["bbox_xyxy"]]
        cv2.rectangle(img_bgr, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f'{d["class_name"]} {d["confidence"]:.2f}'
        cv2.putText(img_bgr, label, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    return img_bgr


# ---------------------------------------------------------------- 板端推理
class RKNNModel:
    """rknn-toolkit-lite2 封装（仅板端可用，PC 上导入本文件做后处理不受影响）。"""

    def __init__(self, rknn_path, core_mask="auto"):
        from rknnlite.api import RKNNLite
        self.rknn = RKNNLite()
        ret = self.rknn.load_rknn(rknn_path)
        if ret != 0:
            raise RuntimeError(f"load_rknn 失败 ret={ret}: {rknn_path}")
        masks = {
            "auto": RKNNLite.NPU_CORE_AUTO,
            "0": RKNNLite.NPU_CORE_0,
            "1": RKNNLite.NPU_CORE_1,
            "2": RKNNLite.NPU_CORE_2,
            "0_1": RKNNLite.NPU_CORE_0_1,
            "0_1_2": RKNNLite.NPU_CORE_0_1_2,
        }
        ret = self.rknn.init_runtime(core_mask=masks[core_mask])
        if ret != 0:
            raise RuntimeError(f"init_runtime 失败 ret={ret}（检查驱动/librknnrt 版本与模型是否匹配）")

    def run(self, rgb_uint8):
        """输入 letterbox 后的 RGB uint8 (640,640,3)，返回原始输出列表。"""
        return self.rknn.inference(inputs=[np.expand_dims(rgb_uint8, 0)])

    def release(self):
        self.rknn.release()


def detect_frame(model, img_bgr, class_names, conf, iou, imgsz):
    rgb, scale, pad_x, pad_y = letterbox(img_bgr, imgsz)
    t0 = time.time()
    outputs = model.run(rgb)
    infer_ms = (time.time() - t0) * 1000
    h, w = img_bgr.shape[:2]
    dets = postprocess(outputs, class_names, conf, iou, scale, pad_x, pad_y, w, h, imgsz)
    return dets, infer_ms


def parse_args():
    p = argparse.ArgumentParser(description="RK3588 YOLOv8 RKNN 推理")
    p.add_argument("--model", choices=list(MODELS), default="fire-smoke",
                   help="内置模型：fire-smoke 明火烟雾 / helmet 安全帽")
    p.add_argument("--quant", choices=["fp16", "int8"], default="fp16",
                   help="fp16 精度基线（默认）；int8 更快但本仓库 INT8 校准集非渔船场景，"
                        "正式使用前须用真实场景图重新校准（见 README）")
    p.add_argument("--rknn", default=None, help="自定义 .rknn 路径（覆盖 --model/--quant）")
    p.add_argument("--classes", default=None,
                   help="自定义类别名，逗号分隔，如 smoke,fire（顺序即类别索引）")
    p.add_argument("--source", required=True,
                   help="图片路径 / 视频路径 / RTSP 地址 / 摄像头编号（如 0）")
    p.add_argument("--conf", type=float, default=0.25, help="置信度阈值，默认 0.25")
    p.add_argument("--iou", type=float, default=0.45, help="NMS IoU 阈值，默认 0.45")
    p.add_argument("--imgsz", type=int, default=640, help="输入尺寸，默认 640（须与模型一致）")
    p.add_argument("--core-mask", choices=["auto", "0", "1", "2", "0_1", "0_1_2"],
                   default="auto", help="NPU 绑核：多模型并行时各绑一核（0/1/2）")
    p.add_argument("--output", default=None, help="画框结果保存路径（图片或 .mp4 视频）")
    p.add_argument("--json", default=None,
                   help="JSON 结果保存路径；不指定则打印到 stdout（视频为每帧一行 JSON）")
    return p.parse_args()


def main():
    args = parse_args()
    rknn_path = args.rknn or os.path.normpath(MODELS[args.model][args.quant])
    class_names = (args.classes.split(",") if args.classes
                   else MODELS[args.model]["classes"])
    if not os.path.isfile(rknn_path):
        sys.exit(f"RKNN 文件不存在: {rknn_path}")
    print(f"模型: {rknn_path}\n类别: {class_names}", file=sys.stderr)

    model = RKNNModel(rknn_path, args.core_mask)
    json_file = open(args.json, "w", encoding="utf-8") if args.json else None

    def emit(record):
        line = json.dumps(record, ensure_ascii=False)
        if json_file:
            json_file.write(line + "\n"); json_file.flush()
        else:
            print(line)

    try:
        is_image = os.path.isfile(args.source) and \
            os.path.splitext(args.source)[1].lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        if is_image:
            img = cv2.imread(args.source)
            if img is None:
                sys.exit(f"读不到图片: {args.source}")
            dets, ms = detect_frame(model, img, class_names, args.conf, args.iou, args.imgsz)
            emit({"model": args.model, "source": args.source,
                  "image_size": [img.shape[1], img.shape[0]],
                  "infer_ms": round(ms, 2), "detections": dets})
            if args.output:
                cv2.imwrite(args.output, draw(img, dets))
                print(f"画框图已保存: {args.output}", file=sys.stderr)
        else:
            src = int(args.source) if args.source.isdigit() else args.source
            cap = cv2.VideoCapture(src)
            if not cap.isOpened():
                sys.exit(f"打开视频源失败: {args.source}")
            writer = None
            frame_id, total_ms = 0, 0.0
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                dets, ms = detect_frame(model, frame, class_names,
                                        args.conf, args.iou, args.imgsz)
                total_ms += ms
                emit({"model": args.model, "source": str(args.source),
                      "frame": frame_id, "timestamp": round(time.time(), 3),
                      "image_size": [frame.shape[1], frame.shape[0]],
                      "infer_ms": round(ms, 2), "detections": dets})
                if args.output:
                    if writer is None:
                        fps = cap.get(cv2.CAP_PROP_FPS) or 25
                        writer = cv2.VideoWriter(
                            args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps,
                            (frame.shape[1], frame.shape[0]))
                    writer.write(draw(frame, dets))
                frame_id += 1
            cap.release()
            if writer:
                writer.release()
            if frame_id:
                print(f"共 {frame_id} 帧，平均纯推理 {total_ms / frame_id:.1f} ms/帧"
                      f"（约 {1000 * frame_id / total_ms:.1f} FPS，不含前后处理）",
                      file=sys.stderr)
    finally:
        if json_file:
            json_file.close()
        model.release()


if __name__ == "__main__":
    main()
