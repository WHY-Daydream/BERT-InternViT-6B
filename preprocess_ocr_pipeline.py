"""
OCR 预处理（流水线版）— 单 GPU 进程 + CPU 多线程预加载
GPU 推理是瓶颈，不要让多个进程抢 GPU
CPU 提前解码好下一张图，GPU 专注推理

用法：
  python3 preprocess_ocr_pipeline.py
  python3 preprocess_ocr_pipeline.py --workers 2    # CPU 预加载线程数
"""

import argparse
import json
import os
import time
from threading import Thread
from queue import Queue
import cv2
import numpy as np
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2, help="CPU 图片预加载线程数 (默认2)")
    parser.add_argument("--restart", action="store_true", help="重新开始")
    parser.add_argument("--resize", type=float, default=0.5, help="缩放比例")
    parser.add_argument("--data_path", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--image_dir", type=str, default="/mnt/workspace/image/dataset_images")
    parser.add_argument("--cache_path", type=str, default="/mnt/workspace/image/ocr_cache.json")
    return parser.parse_args()


def decode_worker(work_queue, result_queue, image_dir, resize):
    """CPU 线程：读取并解码图片，放入结果队列"""
    while True:
        item = work_queue.get()
        if item is None:
            work_queue.task_done()
            break
        img_id = item["id"]
        img_names = item.get("image", [])
        decoded = []
        for img_name in img_names:
            img_path = os.path.join(image_dir, img_name)
            if not os.path.exists(img_path):
                continue
            img = cv2.imread(img_path)
            if img is None:
                continue
            h, w = img.shape[:2]
            if resize != 1.0:
                img = cv2.resize(img, (int(w * resize), int(h * resize)))
            decoded.append(img)
        result_queue.put((img_id, decoded))
        work_queue.task_done()


def main():
    args = parse_args()

    # 加载数据
    with open(args.data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    # 加载缓存
    if args.restart or not os.path.exists(args.cache_path):
        cache = {}
        print("从头开始")
    else:
        with open(args.cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        print(f"已有缓存: {len(cache):,} 条")

    todo = [d for d in all_data if d["id"] not in cache]
    print(f"总样本: {len(all_data):,} | 待处理: {len(todo):,}")

    if not todo:
        print("✅ 全部完成!")
        return

    # ========== 启动 CPU 解码线程 ==========
    n_workers = min(args.workers, len(todo))
    work_queue = Queue(maxsize=n_workers * 4)   # 限制内存占用
    result_queue = Queue(maxsize=n_workers * 4)

    decoders = []
    for _ in range(n_workers):
        t = Thread(target=decode_worker, args=(work_queue, result_queue, args.image_dir, args.resize))
        t.daemon = True
        t.start()
        decoders.append(t)

    # ========== 初始化 EasyOCR（GPU 单实例） ==========
    import easyocr
    print("初始化 EasyOCR...")
    t0 = time.time()
    reader = easyocr.Reader(["ch_sim", "en"], gpu=True, verbose=False)
    print(f"  EasyOCR 初始化: {time.time()-t0:.1f}s")

    # ========== 填充工作队列 ==========
    for item in todo:
        work_queue.put(item)

    # ========== 主循环：GPU 逐张推理 ==========
    start_time = time.time()
    pbar = tqdm(total=len(todo), desc="OCR 流水线", unit="张")
    processed = 0
    save_interval = 200
    last_batch = []

    while processed < len(todo):
        # 从结果队列取已解码的图片
        img_id, decoded_imgs = result_queue.get()

        # GPU 推理
        texts = []
        for img in decoded_imgs:
            try:
                ocr_results = reader.readtext(img, paragraph=True)
                for r in ocr_results:
                    t = r[1].strip()
                    if t:
                        texts.append(t)
            except Exception:
                pass

        cache[img_id] = "\n".join(texts)
        last_batch.append(img_id)
        processed += 1

        # 定时保存
        if len(last_batch) >= save_interval:
            # 合并写入
            batch_data = {k: cache[k] for k in last_batch}
            tmp_path = args.cache_path + ".tmp"
            all_cache = {}
            if os.path.exists(args.cache_path):
                try:
                    with open(args.cache_path, encoding="utf-8") as f:
                        all_cache = json.load(f)
                except:
                    pass
            all_cache.update(batch_data)
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(all_cache, f, ensure_ascii=False)
            os.replace(tmp_path, args.cache_path)
            last_batch = []

        elapsed = time.time() - start_time
        speed = processed / elapsed if elapsed > 0 else 0
        remaining = (len(todo) - processed) / speed if speed > 0 else 0
        pbar.update(1)
        pbar.set_postfix({
            "速度": f"{speed:.2f}张/s",
            "剩余": f"{remaining/60:.0f}min",
            "缓存": f"{len(cache)}/{len(all_data)}",
        })

    pbar.close()

    # 最后一批保存
    if last_batch:
        tmp_path = args.cache_path + ".tmp"
        all_cache = {}
        if os.path.exists(args.cache_path):
            with open(args.cache_path, encoding="utf-8") as f:
                all_cache = json.load(f)
        all_cache.update({k: cache[k] for k in last_batch})
        with open(tmp_path, "w", encoding="utf-8") as f:
            json.dump(all_cache, f, ensure_ascii=False)
        os.replace(tmp_path, args.cache_path)

    elapsed = time.time() - start_time
    print(f"\n✅ OCR 完成!")
    print(f"   总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"   平均速度: {len(todo)/elapsed:.2f}张/s")
    print(f"   缓存: {args.cache_path} ({len(cache):,} 条)")


if __name__ == "__main__":
    main()
