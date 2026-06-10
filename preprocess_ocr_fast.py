"""
OCR 预处理脚本（多进程并行版）— GPU 加速，带断点续传
每路 OCR 吃 ~2GB 显存，A10 (22GB) 推荐 4-6 路并行

用法：
  python3 preprocess_ocr_fast.py --workers 4        # 4 路并行（推荐）
  python3 preprocess_ocr_fast.py --workers 6        # 6 路极限
  python3 preprocess_ocr_fast.py --restart --workers 4  # 重新开始
"""

import argparse
import json
import os
import sys
import time
import multiprocessing as mp
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="并行进程数 (默认4)")
    parser.add_argument("--restart", action="store_true", help="重新开始")
    parser.add_argument("--resize", type=float, default=0.5, help="缩放比例")
    parser.add_argument("--data_path", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--image_dir", type=str, default="/mnt/workspace/image/dataset_images")
    parser.add_argument("--cache_path", type=str, default="/mnt/workspace/image/ocr_cache.json")
    return parser.parse_args()


def worker_process(worker_id, chunk_todo, image_dir, resize, result_queue):
    """每个 worker 进程：初始化自己的 EasyOCR，处理分配的图片列表"""
    import easyocr
    import cv2
    import os

    # 每个 worker 独立初始化 EasyOCR（各自的 GPU context）
    reader = easyocr.Reader(
        ["ch_sim", "en"],
        gpu=True,
        verbose=False,
    )

    results = {}
    for item in chunk_todo:
        img_id = item["id"]
        img_names = item.get("image", [])

        texts = []
        for img_name in img_names:
            img_path = os.path.join(image_dir, img_name)
            if not os.path.exists(img_path):
                continue
            try:
                img = cv2.imread(img_path)
                if img is None:
                    continue
                h, w = img.shape[:2]
                if resize != 1.0:
                    img = cv2.resize(img, (int(w * resize), int(h * resize)))
                ocr_results = reader.readtext(img, paragraph=True)
                chunk_texts = [r[1].strip() for r in ocr_results if r[1].strip()]
                texts.extend(chunk_texts)
            except Exception as e:
                pass  # 单张失败不影响整体

        results[img_id] = "\n".join(texts)

    result_queue.put((worker_id, results))


def main():
    args = parse_args()

    # 加载数据
    with open(args.data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    # 加载已有缓存
    if args.restart or not os.path.exists(args.cache_path):
        cache = {}
        print("从头开始，不加载已有缓存")
    else:
        with open(args.cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        print(f"已有缓存: {len(cache)} 条")

    # 过滤出未处理的
    todo = [d for d in all_data if d["id"] not in cache]
    total_todo = len(todo)
    total_all = len(all_data)

    print(f"总样本: {total_all}")
    print(f"待处理: {total_todo}")

    if total_todo == 0:
        print("✅ 全部完成!")
        return

    # 将待处理数据分片
    chunk_size = (total_todo + args.workers - 1) // args.workers
    chunks = [todo[i:i + chunk_size] for i in range(0, total_todo, chunk_size)]
    actual_workers = len(chunks)
    print(f"启动 {actual_workers} 个并行进程...")

    # 启动 worker 进程
    mp.set_start_method("spawn", force=True)
    result_queue = mp.Queue()
    processes = []

    for i, chunk in enumerate(chunks):
        if not chunk:
            continue
        p = mp.Process(
            target=worker_process,
            args=(i, chunk, args.image_dir, args.resize, result_queue),
        )
        p.start()
        processes.append(p)

    # 收集结果
    start_time = time.time()
    completed = 0
    with tqdm(total=total_todo, desc="OCR 并行") as pbar:
        for _ in range(actual_workers):
            worker_id, worker_results = result_queue.get()
            cache.update(worker_results)
            completed += len(worker_results)

            # 每完成一个 worker 就保存一次
            tmp_path = args.cache_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            os.replace(tmp_path, args.cache_path)

            elapsed = time.time() - start_time
            speed = completed / elapsed if elapsed > 0 else 0
            pbar.update(len(worker_results))
            pbar.set_postfix({
                "已完成": f"{len(cache)}/{total_all}",
                "速度": f"{speed:.1f}条/s",
                "进程": f"{worker_id+1}/{actual_workers}",
            })

    # 等待所有进程结束
    for p in processes:
        p.join()

    elapsed = time.time() - start_time
    print(f"\n✅ OCR 完成!")
    print(f"   总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"   平均: {elapsed/total_todo:.2f}s/条")
    print(f"   缓存: {len(cache)} 条 -> {args.cache_path}")


if __name__ == "__main__":
    main()
