#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
训练数据准备脚本 - 创建适用于模型训练的数据格式
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any
import pandas as pd
from tqdm import tqdm


class TrainingDataPreparer:
    """训练数据准备器"""

    def __init__(self):
        self.training_examples = []

    def load_processed_data(self, processed_dir: str) -> Dict[str, Any]:
        """加载处理后的数据"""
        processed_dir = Path(processed_dir)

        data = {}

        # 加载案例数据
        case_path = processed_dir / "case_studies.json"
        if case_path.exists():
            with open(case_path, 'r', encoding='utf-8') as f:
                data['cases'] = json.load(f)

        # 加载情景数据
        scenario_path = processed_dir / "scenarios.json"
        if scenario_path.exists():
            with open(scenario_path, 'r', encoding='utf-8') as f:
                data['scenarios'] = json.load(f)

        # 加载问答数据
        qa_path = processed_dir / "qa_pairs.json"
        if qa_path.exists():
            with open(qa_path, 'r', encoding='utf-8') as f:
                data['qa_pairs'] = json.load(f)

        print(f"加载数据: {len(data.get('cases', []))} 案例, "
              f"{len(data.get('scenarios', []))} 情景, "
              f"{len(data.get('qa_pairs', []))} 问答对")

        return data

    def create_instruction_examples(self, data: Dict[str, Any]) -> List[Dict[str, str]]:
        """创建指令跟随示例"""
        examples = []

        # 从案例创建指令
        for case in data.get('cases', []):
            if case.get('problem') and case.get('solution'):
                instruction = f"分析以下青少年心理案例，并提供专业建议：\n\n问题描述：{case['problem']}"
                response = f"案例分析：{case['title']}\n\n专业建议：{case['solution']}\n\n注意事项：请根据具体情况调整干预策略。"

                examples.append({
                    "instruction": instruction[:500],
                    "input": "",
                    "output": response[:1000],
                    "category": "case_analysis"
                })

        # 从问答数据创建指令
        for qa in data.get('qa_pairs', []):
            instruction = f"问题：{qa['question']}"
            response = f"回答：{qa['answer']}"

            examples.append({
                "instruction": instruction,
                "input": "",
                "output": response,
                "category": "qa"
            })

        # 从情景数据创建指令
        for scenario in data.get('scenarios', []):
            if scenario.get('full_content'):
                # 创建情景分析指令
                instruction = f"作为心理辅导员，如何处理以下情景：\n{scenario['full_content'][:300]}"
                response = f"情景分析：{scenario['title']}\n\n处理步骤：\n1. 建立信任关系\n2. 评估问题严重程度\n3. 制定干预计划\n4. 实施针对性辅导\n5. 跟踪评估效果\n\n具体策略请参考专业指导方案。"

                examples.append({
                    "instruction": instruction,
                    "input": "",
                    "output": response,
                    "category": "scenario_handling"
                })

        return examples

    def create_conversation_examples(self, data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """创建对话格式示例"""
        conversations = []

        # 心理咨询对话示例
        counseling_dialogs = [
            {
                "system": "你是一名专业的青少年心理咨询师，需要耐心、共情、专业地帮助来访者。",
                "conversations": [
                    {
                        "role": "user",
                        "content": "老师，我最近学习压力好大，总是睡不着觉怎么办？"
                    },
                    {
                        "role": "assistant",
                        "content": "听到你说学习压力大并且影响睡眠，我很关心你的状态。首先，我们可以尝试一些放松技巧，比如深呼吸和渐进式肌肉放松。你能告诉我具体是什么学习内容让你感到压力吗？"
                    }
                ]
            }
        ]

        # 从案例数据创建对话
        for case in data.get('cases', [])[:50]:  # 取前50个案例
            if case.get('problem'):
                problem = case['problem'][:200]
                solution = case.get('solution', '')[300]

                conversation = {
                    "system": "你是一名经验丰富的青少年心理辅导员，擅长处理学习压力、情绪管理和人际关系问题。",
                    "conversations": [
                        {
                            "role": "user",
                            "content": f"我遇到一个问题：{problem}"
                        },
                        {
                            "role": "assistant",
                            "content": f"我理解你的困扰。根据专业经验，建议：{solution}"
                        }
                    ]
                }
                conversations.append(conversation)

        return conversations

    def split_data(self, examples: List[Dict],
                   train_ratio: float = 0.8,
                   valid_ratio: float = 0.1) -> Dict[str, List]:
        """分割数据为训练集、验证集和测试集"""
        random.shuffle(examples)

        total = len(examples)
        train_end = int(total * train_ratio)
        valid_end = train_end + int(total * valid_ratio)

        return {
            'train': examples[:train_end],
            'valid': examples[train_end:valid_end],
            'test': examples[valid_end:]
        }

    def save_to_jsonl(self, data: List[Dict], filepath: str):
        """保存为JSONL格式"""
        with open(filepath, 'w', encoding='utf-8') as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + '\n')

    def prepare_all(self, processed_dir: str = "data/processed",
                    output_dir: str = "data/processed"):
        """准备所有训练数据"""
        # 加载数据
        data = self.load_processed_data(processed_dir)

        # 创建指令示例
        print("创建指令示例...")
        instruction_examples = self.create_instruction_examples(data)

        # 创建对话示例
        print("创建对话示例...")
        conversation_examples = self.create_conversation_examples(data)

        # 分割数据
        print("分割数据...")
        instruction_split = self.split_data(instruction_examples)
        conversation_split = self.split_data(conversation_examples)

        # 保存数据
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存指令格式数据
        print("保存指令格式数据...")
        for split_name, split_data in instruction_split.items():
            output_path = output_dir / f"instruction_{split_name}.jsonl"
            self.save_to_jsonl(split_data, output_path)
            print(f"  {split_name}: {len(split_data)} 条数据 -> {output_path}")

        # 保存对话格式数据
        print("保存对话格式数据...")
        for split_name, split_data in conversation_split.items():
            output_path = output_dir / f"conversation_{split_name}.jsonl"
            self.save_to_jsonl(split_data, output_path)
            print(f"  {split_name}: {len(split_data)} 条数据 -> {output_path}")

        # 创建混合格式数据（用于微调）
        print("创建混合格式数据...")
        all_examples = []
        for conv in conversation_examples:
            all_examples.append({
                "messages": conv["conversations"]
            })

        mixed_split = self.split_data(all_examples)
        for split_name, split_data in mixed_split.items():
            output_path = output_dir / f"chat_{split_name}.jsonl"
            self.save_to_jsonl(split_data, output_path)
            print(f"  {split_name}: {len(split_data)} 条数据 -> {output_path}")

        # 生成统计信息
        stats = {
            "total_instruction_examples": len(instruction_examples),
            "total_conversation_examples": len(conversation_examples),
            "instruction_split": {k: len(v) for k, v in instruction_split.items()},
            "conversation_split": {k: len(v) for k, v in conversation_split.items()}
        }

        stats_path = output_dir / "data_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"\n数据统计已保存到: {stats_path}")
        print(f"总计: {stats['total_instruction_examples']} 指令示例 + "
              f"{stats['total_conversation_examples']} 对话示例")


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="准备训练数据")
    parser.add_argument("--processed_dir", type=str,
                        default="data/processed",
                        help="处理后的数据目录")
    parser.add_argument("--output_dir", type=str,
                        default="data/processed",
                        help="输出目录")

    args = parser.parse_args()

    preparer = TrainingDataPreparer()
    preparer.prepare_all(args.processed_dir, args.output_dir)


if __name__ == "__main__":
    main()