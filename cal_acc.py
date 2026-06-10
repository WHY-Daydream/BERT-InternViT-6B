"""
MIRE 竞赛评估工具 — 计算 F1 / Accuracy / Precision / Recall

对标 MIRE baseline 评估方式：
  python3 cal_acc.py --test data/all.json --pred predictions.jsonl
  -> {"f1": 0.7882, "accuracy": 0.8060, "precision": 0.8093, "recall": 0.787}

支持预测格式：
  - CSV (id, predict)
  - JSONL (每行 {"id": "...", "predict": "..."})
"""

import argparse
import json
import csv
import sys
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, classification_report


def load_data(test_file, pred_file):
    """加载测试集标签和预测结果"""
    with open(test_file, encoding="utf-8") as f:
        test_data = json.load(f)

    # 测试集标签
    test_labels = {item["id"]: item["output"] for item in test_data}

    # 预测结果
    pred_labels = {}
    if pred_file.endswith(".csv"):
        with open(pred_file, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                pred_labels[row["id"]] = row["predict"]
    elif pred_file.endswith(".jsonl"):
        with open(pred_file, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line.strip())
                pred_labels[row["id"]] = row["predict"]

    # 对齐标签
    y_true = []
    y_pred = []
    for item_id in test_labels:
        if item_id in pred_labels:
            y_true.append(test_labels[item_id])
            y_pred.append(pred_labels[item_id])

    print(f"测试集: {len(test_labels)} 条")
    print(f"有预测结果: {len(y_true)} 条")
    print(f"无预测结果: {len(test_labels) - len(y_true)} 条")

    return y_true, y_pred


def calculate_metrics(y_true, y_pred):
    """
    计算多分类指标: 加权F1, 总体acc, precision, recall
    对标 MIRE baseline 评估方法
    """
    metrics = {
        "f1": float(f1_score(y_true, y_pred, average="weighted")),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, average="weighted", zero_division=0)),
    }
    return metrics


def cal_acc(test_file, pred_file):
    """主评估函数"""
    y_true, y_pred = load_data(test_file, pred_file)
    metrics = calculate_metrics(y_true, y_pred)
    return metrics


def parse_args():
    parser = argparse.ArgumentParser(description="MIRE 竞赛评估工具")
    parser.add_argument("--test", type=str,
                        default="/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json",
                        help="测试集标签文件 (JSON)")
    parser.add_argument("--pred", type=str, required=True,
                        help="预测结果文件 (.csv 或 .jsonl)")
    parser.add_argument("--report", action="store_true", default=False,
                        help="输出详细分类报告")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    y_true, y_pred = load_data(args.test, args.pred)
    metrics = calculate_metrics(y_true, y_pred)

    print(f"\n{'='*50}")
    print(f"  F1 (加权):\t{metrics['f1']:.4f}")
    print(f"  Accuracy:\t{metrics['accuracy']:.4f}")
    print(f"  Precision:\t{metrics['precision']:.4f}")
    print(f"  Recall:\t{metrics['recall']:.4f}")
    print(f"{'='*50}")

    if args.report:
        # 获取类别列表
        from collections import Counter
        all_labels = sorted(set(y_true + y_pred))
        label_to_idx = {l: i for i, l in enumerate(all_labels)}
        y_true_idx = [label_to_idx[l] for l in y_true]
        y_pred_idx = [label_to_idx.get(l, -1) for l in y_pred]
        valid = [(t, p) for t, p in zip(y_true_idx, y_pred_idx) if p >= 0]
        if valid:
            yt = [v[0] for v in valid]
            yp = [v[1] for v in valid]
            report = classification_report(
                yt, yp,
                target_names=[all_labels[i] for i in sorted(set(yt + yp))],
                digits=4, zero_division=0,
            )
            print(f"\n分类报告:\n{report}")

    # 输出 JSON 格式（方便程序调用）
    print(f"\nJSON: {json.dumps(metrics, ensure_ascii=False)}")
