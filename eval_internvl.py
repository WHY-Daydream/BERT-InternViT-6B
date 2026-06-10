#!/usr/bin/env python3
"""
MIRE 风格评测脚本 — 在验证集上评估 InternVL2.5 LoRA 模型
用法：
  # 评测所有 epoch checkpoint
  python3 eval_internvl.py --checkpoint work_dirs/internvl2_5_2b_mire_lora/checkpoint-xxx --split val

  # 批量评测所有 checkpoint
  for ckpt in work_dirs/internvl2_5_2b_mire_lora/checkpoint-*; do
    python3 eval_internvl.py --checkpoint "$ckpt" --split val
  done
"""

import json
import os
import re
import sys
import argparse

import torch
from PIL import Image
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report

# InternVL 路径
INTERNVL_PATH = os.path.join(os.path.dirname(__file__), "InternVL/internvl_chat")
sys.path.insert(0, INTERNVL_PATH)

from internvl.model.internvl_chat import InternVLChatModel
from internvl.conversation import get_conv_template
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="LoRA checkpoint 路径")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train"])
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    return parser.parse_args()


def load_model(checkpoint_path):
    print(f"加载模型: {checkpoint_path}")
    model = InternVLChatModel.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path,
        trust_remote_code=True,
        use_fast=False,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    print(f"  设备: {device}")
    return model, tokenizer, device


def load_data(split):
    base = "InternVL/internvl_chat/data"
    if split == "val":
        path = f"{base}/mire_data_val.jsonl"
    else:
        path = f"{base}/mire_data_train.jsonl"

    data = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line))
    print(f"加载数据: {path} ({len(data)} 条)")
    return data


def evaluate():
    args = parse_args()
    model, tokenizer, device = load_model(args.checkpoint)

    # 加载类别列表
    label_path = "InternVL/internvl_chat/data/mire_data_classes.json"
    label_list = json.load(open(label_path, encoding="utf-8"))
    print(f"类别列表: {len(label_list)} 类")

    data = load_data(args.split)

    correct = 0
    total = 0
    all_preds = []
    all_labels = []

    for item in tqdm(data, desc="Evaluating"):
        conversations = item["conversations"]
        img_names = item["image"]
        true_label = conversations[1]["value"]

        # 加载图片
        img_path = os.path.join("/mnt/workspace/image/dataset_images", img_names[0])
        if not os.path.exists(img_path):
            continue
        image = Image.open(img_path).convert("RGB")

        # 构建 prompt（去掉 <image> 前缀，传给 model.chat 会自己处理）
        prompt = conversations[0]["value"]
        if prompt.startswith("<image>\n"):
            prompt = prompt[len("<image>\n"):]

        # 生成
        template = get_conv_template("internvl2_5")
        template.system_message = ""
        template.append_message(template.roles[0], f"<image>\n{prompt}")
        template.append_message(template.roles[1], None)
        full_prompt = template.get_prompt()

        with torch.no_grad():
            response = model.chat(
                tokenizer, image, full_prompt,
                generation_config=dict(
                    max_new_tokens=args.max_new_tokens,
                    do_sample=False,
                    temperature=0.0,
                    top_k=1,
                )
            )
        pred = response.strip()

        all_preds.append(pred)
        all_labels.append(true_label)
        if pred == true_label:
            correct += 1
        total += 1

    # 计算指标
    accuracy = correct / total if total > 0 else 0

    # 转索引算 F1
    label_to_idx = {l: i for i, l in enumerate(label_list)}
    y_true_idx = []
    y_pred_idx = []
    for t, p in zip(all_labels, all_preds):
        if t in label_to_idx and p in label_to_idx:
            y_true_idx.append(label_to_idx[t])
            y_pred_idx.append(label_to_idx[p])

    weighted_f1 = f1_score(y_true_idx, y_pred_idx, average="weighted")
    macro_f1 = f1_score(y_true_idx, y_pred_idx, average="macro")

    print(f"\n{'='*60}")
    print(f"  数据集: {args.split}")
    print(f"  样本数: {total}")
    print(f"  准确率: {accuracy:.4f} ({correct}/{total})")
    print(f"  加权F1: {weighted_f1:.4f}")
    print(f"  宏 F1:  {macro_f1:.4f}")
    print(f"{'='*60}")

    # 分类报告
    report = classification_report(
        y_true_idx, y_pred_idx,
        labels=list(range(len(label_list))),
        target_names=label_list,
        digits=4,
        zero_division=0,
    )
    print(f"\n分类报告:\n{report}")

    # 保存详细结果
    result_path = args.checkpoint.rstrip("/") + f"_eval_{args.split}.json"
    with open(result_path, "w", encoding="utf-8") as f:
        json.dump({
            "checkpoint": args.checkpoint,
            "split": args.split,
            "total": total,
            "accuracy": accuracy,
            "weighted_f1": weighted_f1,
            "macro_f1": macro_f1,
            "correct": correct,
            "details": [
                {"true": t, "pred": p, "match": t == p}
                for t, p in zip(all_labels, all_preds)
            ],
        }, f, ensure_ascii=False, indent=2)
    print(f"结果已保存: {result_path}")

    return weighted_f1


if __name__ == "__main__":
    evaluate()
