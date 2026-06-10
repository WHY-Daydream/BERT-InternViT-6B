"""
将电商多模态分类数据转换为 InternVL 训练用的 JSONL 格式。
对标 MIRE 项目的思路：保留完整 prompt（含标签描述列表），使用生成式分类。

输出格式（每行一个 JSON）：
{
  "id": "...",
  "image": ["relative/path.jpg"],
  "conversations": [
    {"from": "human", "value": "<image>\n用户指令（含对话历史+标签列表）"},
    {"from": "gpt", "value": "分类标签"}
  ]
}
"""

import json
import os
import random


def convert(input_json_path, image_dir, output_jsonl_path, output_meta_path):
    with open(input_json_path, encoding="utf-8") as f:
        data = json.load(f)

    print(f"总样本: {len(data)}")

    # 统计类别
    class_to_items = {}
    for item in data:
        label = item["output"]
        class_to_items.setdefault(label, []).append(item)

    print(f"总类别: {len(class_to_items)}")
    for label, items in sorted(class_to_items.items(), key=lambda x: -len(x[1])):
        print(f"  {label}: {len(items)}")

    # 构建 JSONL
    jsonl_lines = []
    skipped_multi = 0
    for item in data:
        img_names = item.get("image", [])

        # InternVL 的多图支持有 assert 问题，只用单图样本（占 95.2%）
        if len(img_names) != 1:
            skipped_multi += 1
            continue

        label = item["output"]
        instruction = item.get("instruction", "")
        inp = item.get("input", "")

        # 清理 instruction 中的 <image> 占位符（InternVL 自动处理图片标记）
        instruction_clean = instruction.replace("<image>", "").strip()
        # 去掉 url 噪音
        import re
        instruction_clean = re.sub(r'<http>[^\s]*', '', instruction_clean)
        instruction_clean = re.sub(r'\n{3,}', '\n\n', instruction_clean).strip()

        # 构造用户输入
        user_content = instruction_clean
        if inp and inp.strip():
            user_content += "\n" + inp.strip()

        # 在开头插入 <image>（只有单图，InternVL 通过此占位符注入图片特征）
        user_content = "<image>\n" + user_content

        # 构造 conversation
        conversations = [
            {"from": "human", "value": user_content},
            {"from": "gpt", "value": label},
        ]

        line = {
            "id": item["id"],
            "image": img_names,
            "conversations": conversations,
        }
        jsonl_lines.append(line)

    print(f"跳过多图样本: {skipped_multi} 条")

    # 保存 JSONL
    with open(output_jsonl_path, "w", encoding="utf-8") as f:
        for line in jsonl_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"\nJSONL 已保存: {output_jsonl_path} ({len(jsonl_lines)} 条)")

    # 读取原始 class_list 构造 meta 配置
    with open(input_json_path, encoding="utf-8") as f:
        all_data = json.load(f)
    all_labels = sorted(set(item["output"] for item in all_data))
    class_list_path = output_jsonl_path.replace(".jsonl", "_classes.json")
    with open(class_list_path, "w", encoding="utf-8") as f:
        json.dump(all_labels, f, ensure_ascii=False, indent=2)
    print(f"类别列表已保存: {class_list_path} ({len(all_labels)} 类)")

    # 数据集划分（80% 训练，20% 验证）
    random.seed(42)
    random.shuffle(jsonl_lines)
    n = len(jsonl_lines)
    train_lines = jsonl_lines[:int(n * 0.8)]
    val_lines = jsonl_lines[int(n * 0.8):]
    print(f"划分: 训练 {len(train_lines)}, 验证 {len(val_lines)}")

    train_jsonl = output_jsonl_path.replace(".jsonl", "_train.jsonl")
    val_jsonl = output_jsonl_path.replace(".jsonl", "_val.jsonl")

    with open(train_jsonl, "w", encoding="utf-8") as f:
        for line in train_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    with open(val_jsonl, "w", encoding="utf-8") as f:
        for line in val_lines:
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"训练: {train_jsonl}")
    print(f"验证: {val_jsonl}")

    # 生成 meta JSON（InternVL 训练框架需要）
    meta = {
        "mire_train": {
            "root": image_dir,
            "annotation": os.path.abspath(train_jsonl),
            "data_augment": False,
            "repeat_time": 1,
            "length": len(train_lines),
        },
        "mire_val": {
            "root": image_dir,
            "annotation": os.path.abspath(val_jsonl),
            "data_augment": False,
            "repeat_time": 1,
            "length": len(val_lines),
        },
    }
    with open(output_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"Meta 已保存: {output_meta_path}")


if __name__ == "__main__":
    input_path = "/mnt/workspace/.cache/modelscope/datasets/smau0441/Intent_Recognition_and_Image_Classification_in_E-commerce_Scenarios/all.json"
    image_dir = "/mnt/workspace/image/dataset_images"
    output_jsonl = "/mnt/workspace/image/InternVL/internvl_chat/data/mire_data.jsonl"
    output_meta = "/mnt/workspace/image/InternVL/internvl_chat/shell/data/mire_finetune.json"

    convert(input_path, image_dir, output_jsonl, output_meta)
