"""
OCR 预处理脚本 — GPU加速，带断点续传
处理所有图片提取文字，用于 BERT+ViT 融合模型增强

用法：
  python3 preprocess_ocr.py                          # 从断点继续
  python3 preprocess_ocr.py --restart                 # 重新开始
  python3 preprocess_ocr.py --image_ids id1 id2 id3   # 指定ID
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
from PIL import Image
from tqdm import tqdm
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true", help="重新开始，忽略已有缓存")
    parser.add_argument("--image_ids", nargs="*", help="只处理指定 ID")
    parser.add_argument("--batch_size", type=int, default=1, help="分批处理（EasyOCR 不支持跨图 batch）")
    parser.add_argument("--resize", type=float, default=0.5, help="缩放比例（0.5=缩小50%加速）")
    parser.add_argument("--data_path", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--image_dir", type=str, default="/mnt/workspace/image/dataset_images")
    parser.add_argument("--cache_path", type=str, default="/mnt/workspace/image/ocr_cache.json")
    return parser.parse_args()


def load_image_ids(args):
    """加载所有需要 OCR 的图片 ID"""
    with open(args.data_path, encoding="utf-8") as f:
        data = json.load(f)

    if args.image_ids:
        # 只处理指定的 ID
        target = set(args.image_ids)
        return [d for d in data if d["id"] in target]
    return data


def load_cache(args):
    """加载已有 OCR 缓存"""
    if args.restart or not os.path.exists(args.cache_path):
        return {}
    with open(args.cache_path, encoding="utf-8") as f:
        return json.load(f)


def save_cache(cache, args):
    """保存 OCR 缓存"""
    tmp_path = args.cache_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp_path, args.cache_path)


def process_image(reader, img_path, resize_ratio):
    """对单张图片做 OCR，返回识别文字"""
    if not os.path.exists(img_path):
        return ""

    try:
        img = cv2.imread(img_path)
        if img is None:
            return ""
        h, w = img.shape[:2]

        # 缩小图片加速（对 UI 截图有效）
        if resize_ratio != 1.0:
            new_w = int(w * resize_ratio)
            new_h = int(h * resize_ratio)
            img = cv2.resize(img, (new_w, new_h))

        # 执行 OCR
        results = reader.readtext(img, paragraph=True)

        # 提取文字
        texts = []
        for res in results:
            text = res[1].strip()
            if text:
                texts.append(text)

        return "\n".join(texts)
    except Exception as e:
        print(f"  OCR 出错 {img_path}: {e}")
        return ""


def main():
    args = parse_args()

    # 加载数据
    all_items = load_image_ids(args)
    cache = load_cache(args)

    print(f"总样本: {len(all_items)}")
    print(f"已有缓存: {len(cache)}")

    # 过滤已缓存的
    if not args.restart:
        todo = [d for d in all_items if d["id"] not in cache]
    else:
        todo = all_items

    print(f"待处理: {len(todo)}")

    if not todo:
        print("全部完成!")
        return

    # 初始化 EasyOCR（只做一次，占显存 ~2GB）
    print("\n初始化 EasyOCR...")
    import easyocr
    reader = easyocr.Reader(
        ["ch_sim", "en"],
        gpu=True,
        verbose=False,
    )

    # 主循环
    print(f"\n开始 OCR (缩放={args.resize}, {args.image_dir})")
    start_time = time.time()
    pbar = tqdm(todo, desc="OCR")
    for item in pbar:
        img_id = item["id"]
        img_names = item.get("image", [])

        texts = []
        for img_name in img_names:
            img_path = os.path.join(args.image_dir, img_name)
            text = process_image(reader, img_path, args.resize)
            if text:
                texts.append(text)

        cache[img_id] = "\n".join(texts)

        # 每 200 条保存一次断点
        if len(cache) % 200 == 0:
            save_cache(cache, args)
            elapsed = time.time() - start_time
            speed = len(cache) / elapsed if elapsed > 0 else 0
            pbar.set_postfix({"已处理": len(cache), "速度": f"{speed:.1f}条/s"})

    # 最终保存
    save_cache(cache, args)
    elapsed = time.time() - start_time
    print(f"\n✅ 完成! 总耗时: {elapsed:.0f}s, 平均: {elapsed/len(todo):.2f}s/条")
    print(f"OCR 缓存: {len(cache)} 条 -> {args.cache_path}")


if __name__ == "__main__":
    main()
