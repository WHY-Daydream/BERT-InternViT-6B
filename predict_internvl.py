"""
InternVL2.5-2B LoRA 推理评估脚本 — 电商多模态分类
对标 MIRE baseline 的评估方式：生成式分类，计算 F1 / Accuracy

用法：
  python3 predict_internvl.py \
    --checkpoint work_dirs/internvl2_5_2b_mire_lora/checkpoint-xxx \
    --split val       # val 或 train 或 all
    --output results/predictions.csv
"""

import argparse
import json
import os
import re
import sys

import torch
import torch.nn.functional as F
from tqdm import tqdm
from sklearn.metrics import f1_score, accuracy_score, classification_report
from PIL import Image

# InternVL 路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "InternVL/internvl_chat"))

from internvl.model.internvl_chat import InternVLChatModel
from internvl.conversation import get_conv_template
from transformers import AutoTokenizer


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="LoRA checkpoint 路径 (如 work_dirs/xxx/checkpoint-200)")
    parser.add_argument("--split", type=str, default="val", choices=["val", "train", "all"])
    parser.add_argument("--output", type=str, default="results/predictions_internvl.csv")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=32)
    parser.add_argument("--num_beams", type=int, default=1)
    return parser.parse_args()


def load_model(checkpoint_path):
    """加载 InternVL2.5-2B + LoRA 权重"""
    print(f"加载模型: {checkpoint_path}")

    model = InternVLChatModel.from_pretrained(
        checkpoint_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    ).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint_path, trust_remote_code=True, use_fast=False
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    print(f"设备: {device}")
    return model, tokenizer, device


def load_jsonl(jsonl_path):
    """加载 JSONL 文件"""
    data = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def get_image_path(root_dir, img_names):
    """获取完整图片路径（支持单图和多图）"""
    if not img_names or len(img_names) == 0:
        return None
    return os.path.join(root_dir, img_names[0])


def predict_single(model, tokenizer, device, image_path, prompt_text, template_name="internvl2_5"):
    """对单条样本推理"""
    # 加载图片
    if image_path and os.path.exists(image_path):
        image = Image.open(image_path).convert("RGB")
    else:
        image = None

    # 构造对话
    template = get_conv_template(template_name)
    template.system_message = ""
    template.append_message(template.roles[0], f"<image>\n{prompt_text}")
    template.append_message(template.roles[1], None)
    query = template.get_prompt()

    # 模型生成
    with torch.no_grad():
        # InternVL 的生成接口
        generation_config = dict(
            num_beams=args.num_beams,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            temperature=0.0,
        )
        response = model.chat(tokenizer, image, query, generation_config)
    return response.strip()


def batch_predict(model, tokenizer, device, data_items, root_dir, args):
    """批量推理"""
    results = []
    for item in tqdm(data_items, desc="Predicting"):
        img_path = get_image_path(root_dir, item.get("image", []))
        # 提取用户 prompt（取 conversation 第一条 human 的内容，去掉 <image> 前缀）
        conversations = item.get("conversations", [])
        if conversations and conversations[0]["from"] == "human":
            prompt = conversations[0]["value"]
            # 去掉 <image>\n 前缀
            if prompt.startswith("<image>\n"):
                prompt = prompt[len("<image>\n"):]
        else:
            prompt = ""
        true_label = conversations[1]["value"] if len(conversations) > 1 else ""

        pred = predict_single(model, tokenizer, device, img_path, prompt, "internvl2_5")
        results.append({
            "id": item["id"],
            "true": true_label,
            "predict": pred,
        })
    return results


def evaluate(results, class_list=None):
    """计算评估指标"""
    y_true = [r["true"] for r in results]
    y_pred = [r["predict"] for r in results]

    # 过滤掉不在类别列表中的预测
    if class_list:
        class_set = set(class_list)
        valid = [(t, p) for t, p in zip(y_true, y_pred) if t in class_set and p in class_set]
        if len(valid) < len(y_true):
            invalid_true = [p for t, p in zip(y_true, y_pred) if p not in class_set]
            print(f"警告: {len(invalid_true)} 个预测不在类别列表中: {set(invalid_true)}")
        y_true = [v[0] for v in valid]
        y_pred = [v[1] for v in valid]

    # 完全匹配的准确率
    exact_match = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = exact_match / len(y_true) if y_true else 0

    # 将标签转为索引计算 F1
    if class_list:
        label_to_idx = {l: i for i, l in enumerate(class_list)}
        y_true_idx = [label_to_idx.get(t, -1) for t in y_true]
        y_pred_idx = [label_to_idx.get(p, -1) for p in y_pred]
        valid_idx = [(ti, pi) for ti, pi in zip(y_true_idx, y_pred_idx) if ti >= 0 and pi >= 0]
        if valid_idx:
            y_true_idx = [v[0] for v in valid_idx]
            y_pred_idx = [v[1] for v in valid_idx]
            weighted_f1 = f1_score(y_true_idx, y_pred_idx, average="weighted")
            macro_f1 = f1_score(y_true_idx, y_pred_idx, average="macro")
        else:
            weighted_f1 = macro_f1 = 0.0
    else:
        weighted_f1 = f1_score(y_true, y_pred, average="weighted")
        macro_f1 = f1_score(y_true, y_pred, average="macro")

    print(f"\n{'='*50}")
    print(f"样本数: {len(y_true)}")
    print(f"准确率(Acc): {accuracy:.4f} ({exact_match}/{len(y_true)})")
    print(f"加权F1: {weighted_f1:.4f}")
    print(f"宏F1: {macro_f1:.4f}")

    if class_list:
        report = classification_report(
            y_true_idx, y_pred_idx,
            labels=list(range(len(class_list))),
            target_names=class_list,
            digits=4, zero_division=0,
        )
        print(f"\n分类报告:\n{report}")

    return {
        "accuracy": accuracy,
        "weighted_f1": weighted_f1,
        "macro_f1": macro_f1,
    }


def main():
    global args
    args = parse_args()

    # 加载模型
    model, tokenizer, device = load_model(args.checkpoint)

    # 加载类别列表
    class_list_path = "InternVL/internvl_chat/data/mire_data_classes.json"
    class_list = json.load(open(class_list_path, encoding="utf-8"))
    print(f"类别列表 ({len(class_list)} 类): {class_list[:5]}...")

    # 加载数据
    if args.split == "val":
        jsonl_path = "InternVL/internvl_chat/data/mire_data_val.jsonl"
    elif args.split == "train":
        jsonl_path = "InternVL/internvl_chat/data/mire_data_train.jsonl"
    else:
        jsonl_path = "InternVL/internvl_chat/data/mire_data.jsonl"
    root_dir = "/mnt/workspace/image/dataset_images"

    data = load_jsonl(jsonl_path)
    print(f"加载数据: {jsonl_path} ({len(data)} 条)")

    # 推理
    results = batch_predict(model, tokenizer, device, data, root_dir, args)

    # 评估
    metrics = evaluate(results, class_list)

    # 保存结果
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    import csv
    with open(args.output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["id", "true", "predict"])
        writer.writeheader()
        writer.writerows(results)
    print(f"结果已保存: {args.output}")

    return metrics


if __name__ == "__main__":
    args = None
    main()
