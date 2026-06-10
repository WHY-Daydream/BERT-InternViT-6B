"""
MIRE 竞赛提交文件转换工具
将预测结果转换为 submit.csv 格式

用法：
  # 用已有 prediction.csv 生成 submit.csv
  python3 convert2submit.py --test data/all.json --pred predictions.csv --save submit.csv

  # 用模型重新预测并生成提交文件
  python3 convert2submit.py --model multimodal --mode predict_and_convert
"""

import argparse
import json
import csv
import os
import sys
import pandas as pd
from pathlib import Path


def convert2submit(test_file, prediction_file, save_path):
    """将预测结果映射回原始数据，生成 submit.csv"""
    # 加载预测结果
    pred_map = {}
    with open(prediction_file, encoding="utf-8") as f:
        if prediction_file.endswith(".csv"):
            reader = csv.DictReader(f)
            for row in reader:
                pred_map[row["id"]] = row["predict"]
        elif prediction_file.endswith(".jsonl"):
            for line in f:
                row = json.loads(line.strip())
                pred_map[row["id"]] = row["predict"]

    # 加载原始数据
    with open(test_file, encoding="utf-8") as f:
        test_data = json.load(f)

    # 构造提交数据
    save_data = []
    matched = 0
    for item in test_data:
        item["predict"] = pred_map.get(item["id"], "")
        if item["predict"]:
            matched += 1
        save_data.append(item)

    print(f"匹配: {matched}/{len(test_data)}")

    df = pd.DataFrame(save_data)
    df.to_csv(save_path, index=None, encoding="utf-8-sig")
    print(f"提交文件已保存: {save_path} ({len(save_data)} 条)")


def predict_with_model(args):
    """用 BERT+ViT 融合模型做预测"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    import torch
    from torch.utils.data import DataLoader
    from config_multimodal_v2 import Config
    from data_multimodal_v2 import MultimodalDatasetV2, collate_fn
    from model_multimodal_v2 import MultimodalClassifierV2
    from transformers import BertTokenizer

    conf = Config()

    # 加载模型（兼容两种 checkpoint 格式）
    model = MultimodalClassifierV2(conf).to(conf.device)
    if os.path.exists(conf.model_save_path):
        ckpt = torch.load(conf.model_save_path, map_location=conf.device)
        if "model_state" in ckpt:
            model.load_trainable_from_state(ckpt["model_state"])
        else:
            model.load_state_dict(ckpt)
        print(f"模型已加载: {conf.model_save_path}")
    else:
        print(f"⚠️ 模型不存在: {conf.model_save_path}")
        return

    model.eval()

    # 加载全部数据
    with open(conf.data_path, encoding="utf-8") as f:
        all_data = json.load(f)

    tokenizer = BertTokenizer.from_pretrained(conf.text_encoder_path)
    dataset = MultimodalDatasetV2(all_data, conf, tokenizer, is_train=False)
    loader = DataLoader(
        dataset, batch_size=conf.batch_size * 2,
        shuffle=False, collate_fn=collate_fn, num_workers=4,
    )

    # 预测
    predictions = []
    from tqdm import tqdm
    for batch in tqdm(loader, desc="Predicting"):
        input_ids = batch["input_ids"].to(conf.device)
        attention_mask = batch["attention_mask"].to(conf.device)
        images = batch["image"].to(conf.device)
        with torch.no_grad():
            logits = model(input_ids, attention_mask, images)
            preds = torch.argmax(logits, dim=-1)
        for i, p in enumerate(preds.cpu().numpy()):
            predictions.append({"id": batch["id"][i], "predict": conf.class_list[p]})

    pred_file = args.pred.replace(".csv", ".jsonl") if args.pred else args.save.replace(".csv", ".jsonl")
    with open(pred_file, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"预测已保存: {pred_file} ({len(predictions)} 条)")

    return pred_file


def parse_args():
    parser = argparse.ArgumentParser(description="MIRE 提交文件转换")
    parser.add_argument("--test", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json")
    parser.add_argument("--pred", type=str, default="/mnt/workspace/image/predictions.csv",
                        help="预测结果文件 (.csv 或 .jsonl)")
    parser.add_argument("--save", type=str, default="/mnt/workspace/image/submit.csv",
                        help="输出的 submit.csv 路径")
    parser.add_argument("--mode", type=str, default="convert", choices=["convert", "predict_and_convert"])
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "predict_and_convert":
        print("=== 步骤1: 模型预测 ===")
        pred_file = predict_with_model(args)
        if pred_file:
            args.pred = pred_file
        else:
            sys.exit(1)

    print("\n=== 步骤2: 生成 submit.csv ===")
    convert2submit(args.test, args.pred, args.save)
