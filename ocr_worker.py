"""
OCR Worker — 由 preprocess_ocr_parallel.py 启动的独立进程
每处理 100 条保存一次中间结果，支持实时进度
"""

import json
import os
import sys
import cv2


def main():
    worker_id = int(sys.argv[1])
    input_file = sys.argv[2]
    output_dir = sys.argv[3]  # 保存中间结果的目录
    image_dir = sys.argv[4]
    resize = float(sys.argv[5])

    with open(input_file, encoding="utf-8") as f:
        chunk = json.load(f)

    # 加载已处理的（断点续传）
    done_file = os.path.join(output_dir, f"done_{worker_id}.json")
    processed_ids = set()
    if os.path.exists(done_file):
        with open(done_file, encoding="utf-8") as f:
            processed_ids = set(json.load(f))
        print(f"[Worker {worker_id}] 已有 {len(processed_ids)} 条已处理，继续")

    import easyocr
    reader = easyocr.Reader(["ch_sim", "en"], gpu=True, verbose=False)

    results = {}
    batch = []
    batch_count = 0

    for idx, item in enumerate(chunk):
        img_id = item["id"]
        if img_id in processed_ids:
            continue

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
                for r in ocr_results:
                    t = r[1].strip()
                    if t:
                        texts.append(t)
            except:
                pass

        results[img_id] = "\n".join(texts)
        processed_ids.add(img_id)
        batch.append(img_id)
        batch_count += 1

        # 每 100 条保存一次中间结果
        if batch_count % 100 == 0:
            # 写入结果文件
            result_file = os.path.join(output_dir, f"result_{worker_id}.json")
            tmp_file = result_file + ".tmp"
            chunk_results = {k: results[k] for k in batch[-100:]}
            # 追加保存（先读已有再合并）
            all_results = {}
            if os.path.exists(result_file):
                try:
                    with open(result_file, encoding="utf-8") as f:
                        all_results = json.load(f)
                except:
                    all_results = {}
            all_results.update(chunk_results)
            with open(tmp_file, "w", encoding="utf-8") as f:
                json.dump(all_results, f, ensure_ascii=False)
            os.replace(tmp_file, result_file)

            # 保存已处理 ID 列表（断点续传用）
            with open(done_file, "w", encoding="utf-8") as f:
                json.dump(list(processed_ids), f, ensure_ascii=False)

            print(f"[Worker {worker_id}] +{batch_count} / {len(chunk)}")

    # 最终保存
    result_file = os.path.join(output_dir, f"result_{worker_id}.json")
    all_results = {}
    if os.path.exists(result_file):
        with open(result_file, encoding="utf-8") as f:
            all_results = json.load(f)
    # 最后一批可能不足 100 条
    remaining = {k: results[k] for k in results if k not in all_results}
    all_results.update(remaining)
    with open(result_file, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False)

    # 标记完成
    with open(os.path.join(output_dir, f"done_flag_{worker_id}"), "w") as f:
        f.write("done")

    print(f"[Worker {worker_id}] ✅ 完成 {len(all_results)} 条")


if __name__ == "__main__":
    main()
