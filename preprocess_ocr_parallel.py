"""
OCR 预处理（多进程独立进程版）— 支持实时进度
每路 ~2GB 显存，A10 (22GB) 推荐 4 路

用法：
  python3 preprocess_ocr_parallel.py --workers 4        # 4路并行
  python3 preprocess_ocr_parallel.py --workers 4 --restart  # 重来
"""

import argparse
import json
import os
import subprocess
import sys
import time
from tqdm import tqdm


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4, help="并行进程数")
    parser.add_argument("--restart", action="store_true", help="重新开始")
    parser.add_argument("--resize", type=float, default=0.5)
    parser.add_argument("--data_path", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--image_dir", type=str, default="/mnt/workspace/image/dataset_images")
    parser.add_argument("--cache_path", type=str, default="/mnt/workspace/image/ocr_cache.json")
    parser.add_argument("--work_dir", type=str, default="/tmp/ocr_workers")
    return parser.parse_args()


def main():
    args = parse_args()
    os.makedirs(args.work_dir, exist_ok=True)

    # 加载数据
    with open(args.data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    # 加载已有缓存
    if args.restart or not os.path.exists(args.cache_path):
        cache = {}
        print("从头开始")
        # 清理 worker 目录
        for f in os.listdir(args.work_dir):
            os.remove(os.path.join(args.work_dir, f))
    else:
        with open(args.cache_path, encoding="utf-8") as f:
            cache = json.load(f)
        print(f"已有缓存: {len(cache):,} 条")

    todo = [d for d in all_data if d["id"] not in cache]
    print(f"总样本: {len(all_data):,} | 待处理: {len(todo):,}")

    if not todo:
        print("✅ 全部完成!")
        return

    # 分片
    n = len(todo)
    k = min(args.workers, n)
    chunks = [todo[i * n // k:(i + 1) * n // k] for i in range(k)]

    # 启动 worker 进程
    processes = []
    for i, chunk in enumerate(chunks):
        chunk_file = os.path.join(args.work_dir, f"chunk_{i}.json")

        # 清理旧标记
        for f in ["done_flag_" + str(i), "result_" + str(i) + ".json"]:
            fp = os.path.join(args.work_dir, f)
            if os.path.exists(fp):
                os.remove(fp)

        # 写入 chunk
        with open(chunk_file, "w", encoding="utf-8") as f:
            json.dump(chunk, f, ensure_ascii=False)

        cmd = [
            sys.executable, "ocr_worker.py",
            str(i), chunk_file, args.work_dir, args.image_dir, str(args.resize),
        ]
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        processes.append(p)
        print(f"  Worker {i}: {len(chunk)} 条 (PID {p.pid})")

    print(f"\n{len(processes)} 个 worker 已启动...")

    # 轮询等待
    start_time = time.time()
    prev_done = len(cache)
    pbar = tqdm(total=len(todo), desc="OCR 并行", unit="张")

    while True:
        time.sleep(5)

        # 检查所有 worker 是否完成
        all_done = True
        for i in range(len(chunks)):
            done_flag = os.path.join(args.work_dir, f"done_flag_{i}")
            if not os.path.exists(done_flag):
                all_done = False

        # 合并所有中间结果
        for i in range(len(chunks)):
            result_file = os.path.join(args.work_dir, f"result_{i}.json")
            if os.path.exists(result_file):
                try:
                    with open(result_file, encoding="utf-8") as f:
                        worker_results = json.load(f)
                    cache.update(worker_results)
                except:
                    pass

        # 更新进度条
        new_done = len(cache) - len(all_data) + len(todo)  # 本次 session 完成数
        done_in_session = len(cache) - (len(all_data) - len(todo))
        pbar.n = done_in_session
        elapsed = time.time() - start_time
        speed = done_in_session / elapsed if elapsed > 0 else 0
        pbar.set_postfix({
            "总计": f"{len(cache)}/{len(all_data)}",
            "速度": f"{speed:.1f}张/s",
            "剩余": f"{(len(todo)-done_in_session)/speed/60:.0f}min" if speed > 0 else "?",
        })
        pbar.refresh()

        # 每 10 秒保存一次缓存
        if len(cache) - prev_done >= 200:
            tmp_path = args.cache_path + ".tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(cache, f, ensure_ascii=False)
            os.replace(tmp_path, args.cache_path)
            prev_done = len(cache)

        if all_done:
            break

    pbar.close()

    # 最终保存
    tmp_path = args.cache_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False)
    os.replace(tmp_path, args.cache_path)

    # 等待进程结束
    for p in processes:
        p.wait()

    # 清理临时文件
    for i in range(len(chunks)):
        for suffix in ["chunk_", "result_", "done_", "done_flag_"]:
            fp = os.path.join(args.work_dir, f"{suffix}{i}.json" if suffix != "done_flag_" else f"{suffix}{i}")
            if suffix == "done_flag_":
                fp = os.path.join(args.work_dir, f"{suffix}{i}")
            if os.path.exists(fp):
                os.remove(fp)
    # 清理 done_*.json（断点续传文件）
    for f in os.listdir(args.work_dir):
        if f.startswith("done_") and f.endswith(".json"):
            os.remove(os.path.join(args.work_dir, f))

    elapsed = time.time() - start_time
    print(f"\n✅ OCR 全部完成!")
    print(f"   总耗时: {elapsed:.0f}s ({elapsed/60:.1f}min)")
    print(f"   速度: {len(todo)/elapsed:.1f}张/s")
    print(f"   缓存: {args.cache_path} ({len(cache):,} 条)")


if __name__ == "__main__":
    main()
