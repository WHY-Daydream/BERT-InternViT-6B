"""
OCR 预处理（A10 暴力榨干版）
核心思想：readtext_batched(batch_size=N) 让 GPU 一次处理 N 张图
CPU 多线程解码，GPU 批量推理

用法：
  python3 preprocess_ocr_turbo.py                    # batch_size=32
  python3 preprocess_ocr_turbo.py --batch-size 64     # 64张大batch
  python3 preprocess_ocr_turbo.py --batch-size 128    # 极限
"""

import argparse
import json
import os
import time
from threading import Thread, Event
from queue import Queue
import cv2
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--restart", action="store_true")
    parser.add_argument("--resize", type=float, default=0.5)
    parser.add_argument("--decode-workers", type=int, default=4, help="CPU 解码线程")
    parser.add_argument("--batch-size", type=int, default=32, help="readtext_batched batch_size")
    parser.add_argument("--data_path", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--image_dir", type=str, default="/mnt/workspace/image/dataset_images")
    parser.add_argument("--cache_path", type=str, default="/mnt/workspace/image/ocr_cache.json")
    return parser.parse_args()


def decode_worker(worker_id, todo_items, image_dir, resize, out_queue, done_event):
    """CPU 解码线程"""
    for item in todo_items:
        if done_event.is_set():
            break
        img_id = item["id"]
        img_names = item.get("image", [])
        imgs = []
        for name in img_names:
            path = os.path.join(image_dir, name)
            if not os.path.exists(path):
                continue
            img = cv2.imread(path)
            if img is None:
                continue
            h, w = img.shape[:2]
            if resize != 1.0:
                img = cv2.resize(img, (int(w * resize), int(h * resize)))
            imgs.append(img)
        out_queue.put((img_id, imgs))
    out_queue.put(("__DONE__", worker_id))


def main():
    args = parse_args()

    with open(args.data_path, encoding="utf-8") as f:
        all_data = json.load(f)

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

    # 启动 CPU 解码线程
    n_decoders = min(args.decode_workers, len(todo))
    chunks = [todo[i::n_decoders] for i in range(n_decoders)]
    img_queue = Queue(maxsize=n_decoders * 8)
    done_event = Event()

    for i, chunk in enumerate(chunks):
        t = Thread(target=decode_worker, args=(i, chunk, args.image_dir, args.resize, img_queue, done_event))
        t.daemon = True
        t.start()
    print(f"启动 {n_decoders} 个 CPU 解码线程, batch_size={args.batch_size}", flush=True)

    # 初始化 EasyOCR
    import easyocr
    print("初始化 EasyOCR...", flush=True)
    t0 = time.time()
    reader = easyocr.Reader(["ch_sim", "en"], gpu=True, verbose=False)
    print(f"  EasyOCR 初始化: {time.time()-t0:.1f}s", flush=True)

    # 主循环：攒 batch → readtext_batched → 保存
    start_time = time.time()
    pbar = tqdm(total=len(todo), desc="OCR Turbo", unit="张")
    processed = 0
    last_batch = []
    workers_alive = n_decoders

    # 攒 batch 的缓冲区
    pending = []  # [(img_id, img), ...]

    while workers_alive > 0:
        item = img_queue.get()
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__DONE__":
            workers_alive -= 1
            continue

        img_id, imgs = item
        # 只取第一张图（绝大部分样本只有一张）
        if imgs:
            pending.append((img_id, imgs[0]))

        # 攒够 batch 或最后一个 worker 结束，就批量推理
        if len(pending) >= args.batch_size:
            _flush_batch(pending, reader, cache, last_batch, args, pbar, start_time)
            processed += len(pending)
            pending = []

    # 处理剩余不足 batch 的
    if pending:
        _flush_batch(pending, reader, cache, last_batch, args, pbar, start_time)
        processed += len(pending)

    pbar.close()
    done_event.set()

    # 最后一批保存到文件
    if last_batch:
        _save_cache_batch(cache, last_batch, args)

    elapsed = time.time() - start_time
    print(f"\n✅ OCR 完成!")
    print(f"   总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"   速度: {processed/elapsed:.2f} 张/s")
    print(f"   缓存: {args.cache_path} ({len(cache):,} 条)")


def _flush_batch(pending, reader, cache, last_batch, args, pbar, start_time):
    """对一批图片执行 readtext_batched"""
    img_ids = [p[0] for p in pending]
    images = [p[1] for p in pending]

    try:
        # 批量推理！batch_size 控制 GPU 一次处理多少张
        all_results = reader.readtext_batched(images, batch_size=args.batch_size, paragraph=True)
    except Exception as e:
        print(f"\n⚠️ batch 出错: {e}，逐张回退", flush=True)
        all_results = []
        for img in images:
            try:
                all_results.append(reader.readtext(img, paragraph=True))
            except:
                all_results.append([])

    for img_id, results in zip(img_ids, all_results):
        texts = [r[1].strip() for r in results if r[1].strip()]
        cache[img_id] = "\n".join(texts)
        last_batch.append(img_id)

    # 每 500 条保存一次
    if len(last_batch) >= 500:
        _save_cache_batch(cache, last_batch, args)
        last_batch.clear()

    pbar.update(len(pending))
    elapsed = time.time() - start_time
    speed = (len(cache) - 5600) / elapsed if elapsed > 0 else 0
    pbar.set_postfix({
        "速度": f"{speed:.1f}张/s",
        "batch": len(pending),
    })


def _save_cache_batch(cache, keys, args):
    """保存一批缓存到文件"""
    tmp = args.cache_path + ".tmp"
    old = {}
    if os.path.exists(args.cache_path):
        try:
            with open(args.cache_path, encoding="utf-8") as f:
                old = json.load(f)
        except:
            pass
    old.update({k: cache[k] for k in keys if k in cache})
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(old, f, ensure_ascii=False)
    os.replace(tmp, args.cache_path)


if __name__ == "__main__":
    main()
