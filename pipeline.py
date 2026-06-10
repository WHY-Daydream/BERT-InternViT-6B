"""
自动流水线脚本 — 完成 OCR → 训练 BERT+ViT → 训练 InternVL LoRA → 评估

用法：
  # 只跑 BERT+ViT 训练（需要先有 OCR 缓存）
  python3 pipeline.py --mode train_bert_vit

  # 全流程
  python3 pipeline.py --mode full

  # 仅评估
  python3 pipeline.py --mode eval
"""

import argparse
import json
import os
import sys
import time


def run_step(name, cmd):
    print(f"\n{'='*60}")
    print(f"  [{name}] {cmd}")
    print(f"{'='*60}")
    ret = os.system(cmd)
    if ret != 0:
        print(f"⚠️  [{name}] 返回码 {ret}")
    return ret


def step_ocr(args):
    if args.skip_ocr:
        print("跳过 OCR")
        return 0
    return run_step("OCR 预处理", "python3 preprocess_ocr.py --resize 0.5")


def step_convert_data():
    return run_step("数据转换", "python3 convert_to_internvl_jsonl.py")


def step_train_bert_vit():
    return run_step("BERT+ViT 训练", "python3 train_multimodal_v2.py")


def step_train_internvl_lora():
    script = "InternVL/internvl_chat/shell/internvl2.5/2nd_finetune/internvl2_5_2b_mire_lora.sh"
    return run_step("InternVL LoRA 训练", f"cd InternVL/internvl_chat && bash {script}")


def step_eval_bert_vit():
    return run_step("BERT+ViT 评估 + 提交", "python3 convert2submit.py --mode predict_and_convert")


def step_eval_final():
    print("\n生成最终评估报告...")
    print("\nBERT+ViT 结果:")
    os.system("python3 cal_acc.py --pred /mnt/workspace/image/predictions.csv 2>/dev/null || echo '  (无预测文件)'")
    print("\n\n完整评估:")
    print("  python3 cal_acc.py --pred predictions.csv --report")


def parse_args():
    parser = argparse.ArgumentParser(description="MIRE 全流程流水线")
    parser.add_argument("--mode", type=str, default="full",
                        choices=["full", "train_bert_vit", "train_internvl", "eval", "all"])
    parser.add_argument("--skip-ocr", action="store_true", help="跳过 OCR")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.mode == "full":
        step_ocr(args)
        step_convert_data()
        step_train_bert_vit()
        step_train_internvl_lora()
        step_eval_bert_vit()
        step_eval_final()

    elif args.mode == "train_bert_vit":
        step_train_bert_vit()

    elif args.mode == "train_internvl":
        step_convert_data()
        step_train_internvl_lora()

    elif args.mode == "eval":
        step_eval_bert_vit()
        step_eval_final()

    elif args.mode == "all":
        step_ocr(args)
        step_train_bert_vit()
        step_eval_bert_vit()
        step_eval_final()

    print(f"\n✅ 流水线完成 [mode={args.mode}]")
