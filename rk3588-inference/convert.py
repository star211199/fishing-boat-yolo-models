#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PC 端 ONNX -> RKNN 转换脚本（RK3588）。

在 x86_64 Linux PC 上运行，需要 rknn-toolkit2（本仓库模型用 2.3.2 转换，
Python 3.12）。板端运行用的是 rknn-toolkit-lite2，不要混装。

用法示例：
    # FP16（不量化，精度基线）
    python convert.py --onnx ../fire-smoke/fire-smoke-yolov8n.onnx \
        --output ../fire-smoke/fire-smoke-yolov8n-fp16.rknn

    # INT8 量化（需要校准集图片清单，每行一张图片路径）
    python convert.py --onnx ../helmet/helmet-yolov8n.onnx \
        --output ../helmet/helmet-yolov8n-int8.rknn \
        --quantize int8 --dataset calib.txt

⚠️ INT8 校准警告：校准集必须用真实部署场景图片（渔船甲板/机舱等摄像头画面，
几百张，覆盖白天/夜晚/逆光/雨雾），且预处理与推理一致。本仓库随附的 INT8
模型校准集是公开 COCO128 图片（非真实渔船场景），仅供管线验证，上板正式使用
前必须用真实场景图按本脚本重新校准转换。

输入约定（与 infer.py 一致）：RGB、uint8、letterbox 到 640x640（填充值 114）。
归一化（/255）由 RKNN 内部 mean/std 完成，所以板端直接喂 uint8 即可。
"""

import argparse
import os
import sys


def parse_args():
    p = argparse.ArgumentParser(description="ONNX -> RKNN (RK3588) 转换")
    p.add_argument("--onnx", required=True, help="输入 ONNX 路径")
    p.add_argument("--output", required=True, help="输出 .rknn 路径")
    p.add_argument("--target", default="rk3588", help="目标平台，默认 rk3588")
    p.add_argument("--quantize", choices=["none", "int8"], default="none",
                   help="none=FP16 不量化（默认）；int8=INT8 量化（需 --dataset）")
    p.add_argument("--dataset", default=None,
                   help="INT8 校准集清单 txt，每行一张图片路径（相对路径以 txt 所在目录为基准）")
    p.add_argument("--mean", type=float, nargs=3, default=[0.0, 0.0, 0.0],
                   help="输入均值（RGB 顺序），默认 0 0 0")
    p.add_argument("--std", type=float, nargs=3, default=[255.0, 255.0, 255.0],
                   help="输入标准差（RGB 顺序），默认 255 255 255（即 /255 归一化）")
    return p.parse_args()


def main():
    args = parse_args()
    if not os.path.isfile(args.onnx):
        sys.exit(f"ONNX 文件不存在: {args.onnx}")
    do_quant = args.quantize == "int8"
    if do_quant and not args.dataset:
        sys.exit("INT8 量化必须提供 --dataset 校准集清单")
    if do_quant and not os.path.isfile(args.dataset):
        sys.exit(f"校准集清单不存在: {args.dataset}")

    from rknn.api import RKNN

    rknn = RKNN(verbose=True)
    try:
        # 配置：归一化在模型内部做，板端喂 uint8 RGB letterbox 图
        ret = rknn.config(
            mean_values=[args.mean],
            std_values=[args.std],
            target_platform=args.target,
            quantized_dtype="w8a8",        # INT8 权重+激活
            quantized_algorithm="normal",  # 常规校准（kl_divergence 对检测模型通常更差）
            quantized_method="channel",    # 逐通道量化，精度优于逐层
            # 模型按 RGB 训练/推理，校准图保持 RGB，不要转 BGR
            # （该开关 True 表示把校准图 RGB->BGR，仅适用于 BGR 训练的模型）
            quant_img_RGB2BGR=False,
        )
        if ret != 0:
            sys.exit(f"rknn.config 失败，ret={ret}")

        print(f"--> 加载 ONNX: {args.onnx}")
        ret = rknn.load_onnx(model=args.onnx)
        if ret != 0:
            sys.exit(f"load_onnx 失败，ret={ret}")

        print(f"--> 构建 RKNN（quantize={args.quantize}）")
        ret = rknn.build(do_quantization=do_quant, dataset=args.dataset)
        if ret != 0:
            sys.exit(f"build 失败，ret={ret}")

        os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
        print(f"--> 导出: {args.output}")
        ret = rknn.export_rknn(args.output)
        if ret != 0:
            sys.exit(f"export_rknn 失败，ret={ret}")
        print(f"完成: {args.output} ({os.path.getsize(args.output)} 字节)")
    finally:
        rknn.release()


if __name__ == "__main__":
    main()
