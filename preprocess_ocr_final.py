"""
OCR 预处理（流水线版）— CPU 多线程预解码 + GPU 单进程推理
瓶颈在 CPU 图片解码，用多个线程预加载，GPU 专心推理

用法：
  python3 preprocess_ocr_final.py                     # 默认 2 个解码线程
  python3 preprocess_ocr_final.py --decode-workers 4  # 4 个解码线程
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
    parser.add_argument("--decode-workers", type=int, default=2, help="CPU 解码线程数 (默认2)")
    parser.add_argument("--data_path", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--image_dir", type=str, default="/mnt/workspace/image/dataset_images")
    parser.add_argument("--cache_path", type=str, default="/mnt/workspace/image/ocr_cache.json")
    return parser.parse_args()


def decode_worker(worker_id, todo_items, image_dir, resize, out_queue, done_event):
    """CPU 解码线程 — 从分片列表中循环解码图片"""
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
    # 每个 worker 完成后放一个结束标记（用字符串标记）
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

    # 启动 CPU 解码线程（队列最大缓冲 16 张图）
    n_decoders = min(args.decode_workers, len(todo))
    chunks = [todo[i::n_decoders] for i in range(n_decoders)]
    img_queue = Queue(maxsize=16)
    done_event = Event()

    for i, chunk in enumerate(chunks):
        t = Thread(target=decode_worker, args=(i, chunk, args.image_dir, args.resize, img_queue, done_event))
        t.daemon = True
        t.start()
    print(f"启动 {n_decoders} 个 CPU 解码线程", flush=True)

    # 初始化 EasyOCR（GPU）
    import easyocr
    print("初始化 EasyOCR...", flush=True)
    t0 = time.time()
    reader = easyocr.Reader(["ch_sim", "en"], gpu=True, verbose=False)
    print(f"  EasyOCR 初始化: {time.time()-t0:.1f}s", flush=True)

    # 主线程：GPU 推理
    start_time = time.time()
    pbar = tqdm(total=len(todo), desc="OCR", unit="张")
    processed = 0
    last_batch = []
    workers_alive = n_decoders

    while workers_alive > 0:
        item = img_queue.get()
        # 检查是否是结束标记
        if isinstance(item, tuple) and len(item) == 2 and item[0] == "__DONE__":
            workers_alive -= 1
            continue

        img_id, imgs = item

        # 逐张 OCR
        texts = []
        for img in imgs:
            try:
                results = reader.readtext(img, paragraph=True)
                for r in results:
                    t = r[1].strip()
                    if t:
                        texts.append(t)
            except:
                pass

        cache[img_id] = "\n".join(texts)
        last_batch.append(img_id)
        processed += 1

        # 每 200 条保存一次
        if len(last_batch) >= 200:
            batch = {k: cache[k] for k in last_batch}
            tmp = args.cache_path + ".tmp"
            old = {}
            if os.path.exists(args.cache_path):
                try:
                    with open(args.cache_path, encoding="utf-8") as f:
                        old = json.load(f)
                except:
                    pass
            old.update(batch)
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(old, f, ensure_ascii=False)
            os.replace(tmp, args.cache_path)
            last_batch = []

        elapsed = time.time() - start_time
        speed = processed / elapsed if elapsed > 0 else 0
        remain = (len(todo) - processed) / speed if speed > 0 else 0
        pbar.update(1)
        pbar.set_postfix({"速度": f"{speed:.2f}张/s", "剩余": f"{remain/60:.0f}min"})

    pbar.close()
    done_event.set()

    # 最后一批
    if last_batch:
        tmp = args.cache_path + ".tmp"
        old = {}
        if os.path.exists(args.cache_path):
            with open(args.cache_path, encoding="utf-8") as f:
                old = json.load(f)
        old.update({k: cache[k] for k in last_batch})
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(old, f, ensure_ascii=False)
        os.replace(tmp, args.cache_path)

    elapsed = time.time() - start_time
    print(f"\n✅ OCR 完成!")
    print(f"   总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"   速度: {len(todo)/elapsed:.2f} 张/s")
    print(f"   缓存: {args.cache_path} ({len(cache):,} 条)")


if __name__ == "__main__":
    main()
