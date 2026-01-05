#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版数据预处理脚本 - 支持混合格式文档并修复路径问题
"""

import json
import re
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Tuple
import random
import sys
import os
from tqdm import tqdm

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

class DataPreprocessor:
    """数据预处理器类"""

    def __init__(self):
        self.processed_data = []

    def load_data(self, input_path: str) -> List[Dict[str, Any]]:
        """加载提取的数据"""
        input_path = Path(input_path)

        # 如果文件不存在，尝试从其他位置查找
        if not input_path.exists():
            print(f"文件不存在: {input_path}")
            print("搜索可能的位置...")

            # 尝试在项目根目录查找
            possible_paths = [
                input_path,
                Path("data/raw/extracted_data.json"),
                Path("../data/raw/extracted_data.json"),
                Path("extracted_data.json"),
            ]

            for path in possible_paths:
                if path.exists():
                    print(f"找到文件: {path}")
                    input_path = path
                    break
            else:
                # 如果找不到提取的数据，尝试直接处理原始文件
                print("未找到提取的数据文件，将直接处理原始文档...")
                return self.load_raw_documents()

        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        print(f"加载了 {len(data)} 条数据")
        return data

    def load_raw_documents(self) -> List[Dict[str, Any]]:
        """直接加载原始文档"""
        from scripts.utils import extract_document_content

        raw_data = []
        raw_dir = Path("data/raw")

        if not raw_dir.exists():
            print(f"原始数据目录不存在: {raw_dir}")
            return []

        # 定义文档类型映射
        doc_type_mapping = {
            "case_studies": ["case", "案例", "个案", "辅导"],
            "scenarios": ["情景", "场景", "教案", "活动"],
            "qa_database": ["问答", "qa", "数据库", "excel"]
        }

        # 遍历所有文件
        for root, dirs, files in os.walk(raw_dir):
            for file in files:
                file_path = Path(root) / file

                # 确定类别
                category = "unknown"
                file_lower = file.lower()
                for cat, keywords in doc_type_mapping.items():
                    if any(keyword in file_lower for keyword in keywords):
                        category = cat
                        break

                # 如果是根目录下的文件，根据子目录确定类别
                if category == "unknown" and root == str(raw_dir):
                    for dir_name in dirs:
                        if dir_name in doc_type_mapping:
                            for keyword in doc_type_mapping[dir_name]:
                                if keyword in file_lower:
                                    category = dir_name
                                    break

                # 提取内容
                print(f"处理文件: {file_path} [{category}]")
                content = extract_document_content(file_path)

                if content and len(content) > 100:
                    raw_data.append({
                        "file_name": file,
                        "category": category,
                        "content": content,
                        "file_path": str(file_path)
                    })

        print(f"直接加载了 {len(raw_data)} 个原始文档")
        return raw_data

    def clean_content(self, content: str) -> str:
        """深度清理内容"""
        if not content:
            return ""

        # 移除文件路径、日期等元数据
        patterns_to_remove = [
            r'file:///[A-Za-z]:[^\s]*',
            r'[A-Za-z]:\\[^\\\s]*',
            r'\d{4}[-/]\d{1,2}[-/]\d{1,2}',
            r'\d{1,2}:\d{1,2}:\d{1,2}',
            r'第[一二三四五六七八九十\d]+[章节部分]',
        ]

        for pattern in patterns_to_remove:
            content = re.sub(pattern, '', content)

        # 合并多个换行和空格
        content = re.sub(r'\n{3,}', '\n\n', content)
        content = re.sub(r'[ \t]{2,}', ' ', content)

        # 移除空行
        lines = [line.strip() for line in content.split('\n') if line.strip()]
        content = '\n'.join(lines)

        return content.strip()

    def categorize_content(self, content: str, category: str,
                           filename: str) -> Dict[str, Any]:
        """根据内容类型进行分类和格式化"""

        # 识别案例类型
        case_keywords = {
            '厌学': 'learning_reluctance',
            '学习困难': 'learning_difficulty',
            '焦虑': 'anxiety',
            '抑郁': 'depression',
            '考试': 'exam_related',
            '高考': 'gaokao',
            '家庭': 'family_issues',
            '社交': 'social_skills',
            '情绪': 'emotion_management',
            '自尊': 'self_esteem',
            '适应': 'adaptation',
            '危机': 'crisis',
            '完美': 'perfectionism',
            '离婚': 'divorce',
            '复读': 'retake',
            '爱情': 'relationship',
            '网络': 'internet_addiction'
        }

        content_type = 'unknown'
        content_lower = content.lower()
        filename_lower = filename.lower()

        for keyword, ctype in case_keywords.items():
            if keyword in content_lower or keyword in filename_lower:
                content_type = ctype
                break

        # 提取标题
        lines = content.split('\n')
        title = filename.replace('.doc', '').replace('.docx', '').replace('.pdf', '').replace('.xlsx', '')
        if len(lines) > 0 and len(lines[0]) < 100:
            title = lines[0]

        # 尝试提取问题和解决方案
        problem = ""
        solution = ""

        # 查找问题描述部分
        problem_markers = ['问题描述', '案例描述', '情况介绍', '背景', '表现', '问题', '困扰']
        solution_markers = ['解决方案', '干预措施', '辅导方法', '建议', '策略', '处理', '对策']

        for marker in problem_markers:
            pattern = fr'{marker}[:：]\s*(.*?)(?=\n\n|$)'
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                problem = match.group(1).strip()
                break

        if not problem and len(content) > 200:
            # 提取前几段作为问题描述
            paragraphs = content.split('\n\n')
            for para in paragraphs[:3]:
                if len(para.strip()) > 50:
                    problem += para.strip() + '\n'
            problem = problem.strip()

        for marker in solution_markers:
            pattern = fr'{marker}[:：]\s*(.*?)(?=\n\n|$)'
            match = re.search(pattern, content, re.DOTALL | re.IGNORECASE)
            if match:
                solution = match.group(1).strip()
                break

        if not solution and len(content) > 500:
            # 尝试提取后半部分作为解决方案
            mid_point = len(content) // 2
            possible_solution = content[mid_point:]
            paragraphs = possible_solution.split('\n\n')
            for para in paragraphs:
                if len(para.strip()) > 50:
                    solution += para.strip() + '\n'
                if len(solution) > 300:
                    break
            solution = solution.strip()

        return {
            'title': title[:200],
            'content_type': content_type,
            'problem': problem[:1000] if problem else "",
            'solution': solution[:1000] if solution else "",
            'full_content': content[:5000],
            'source_category': category,
            'filename': filename
        }

    def process_qa_data(self, content: str, filename: str) -> List[Dict[str, Any]]:
        """处理问答数据"""
        qa_pairs = []

        # 尝试不同的分割模式
        patterns = [
            r'问[：:]\s*(.*?)\s*答[：:]\s*(.*?)(?=\n问|$)',
            r'Q[：:]\s*(.*?)\s*A[：:]\s*(.*?)(?=\nQ|$)',
            r'问题[：:]\s*(.*?)\s*回答[：:]\s*(.*?)(?=\n问题|$)',
            r'问：\s*(.*?)\s*答：\s*(.*?)(?=\n|$)',
            r'提问：\s*(.*?)\s*回复：\s*(.*?)(?=\n|$)',
        ]

        for pattern in patterns:
            matches = re.findall(pattern, content, re.DOTALL)
            for question, answer in matches:
                if len(question.strip()) > 10 and len(answer.strip()) > 20:
                    qa_pairs.append({
                        'question': question.strip(),
                        'answer': answer.strip(),
                        'source': filename,
                        'qa_type': 'structured'
                    })

        # 如果没有找到结构化问答，尝试按段落分割
        if not qa_pairs:
            paragraphs = [p.strip() for p in content.split('\n\n') if len(p.strip()) > 30]

            # 尝试识别问答模式
            for i in range(len(paragraphs) - 1):
                para1 = paragraphs[i]
                para2 = paragraphs[i + 1]

                # 检查是否是问答对
                is_question = any(marker in para1 for marker in ['?', '？', '如何', '怎么', '为什么', '怎么办'])
                is_answer = len(para2) > len(para1) * 0.5  # 回答通常比问题长

                if is_question and is_answer:
                    qa_pairs.append({
                        'question': para1[:200],
                        'answer': para2,
                        'source': filename,
                        'qa_type': 'paragraph'
                    })

        return qa_pairs

    def process_all(self, input_path: str,
                    output_dir: str = "data/processed") -> Tuple[str, str, str]:
        """处理所有数据"""
        # 加载数据
        raw_data = self.load_data(input_path)

        if not raw_data:
            print("错误: 没有加载到任何数据")
            return "", "", ""

        # 处理不同类别的数据
        case_studies = []
        scenarios = []
        qa_data = []

        for item in tqdm(raw_data, desc="处理数据"):
            category = item.get('category', 'unknown')
            content = self.clean_content(item['content'])
            filename = item['file_name']

            if not content or len(content) < 50:
                continue

            if 'case' in category or '案例' in category or '个案' in filename:
                # 案例研究数据
                processed = self.categorize_content(content, category, filename)
                case_studies.append(processed)

            elif 'scenario' in category or '情景' in category or '教案' in filename:
                # 情景数据
                processed = self.categorize_content(content, category, filename)
                scenarios.append(processed)

            elif 'qa' in category or '问答' in filename or 'database' in category:
                # 问答数据
                qa_pairs = self.process_qa_data(content, filename)
                qa_data.extend(qa_pairs)
            else:
                # 未知类别，根据内容判断
                if any(keyword in content.lower() for keyword in ['案例', '个案', '辅导']):
                    processed = self.categorize_content(content, 'case_studies', filename)
                    case_studies.append(processed)
                elif any(keyword in content.lower() for keyword in ['问答', 'q&a', '问题']):
                    qa_pairs = self.process_qa_data(content, filename)
                    qa_data.extend(qa_pairs)
                else:
                    processed = self.categorize_content(content, 'scenarios', filename)
                    scenarios.append(processed)

        print(f"处理完成: {len(case_studies)} 个案例, {len(scenarios)} 个情景, {len(qa_data)} 个问答对")

        # 保存处理后的数据
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存案例数据
        case_output = output_dir / "case_studies.json"
        if case_studies:
            with open(case_output, 'w', encoding='utf-8') as f:
                json.dump(case_studies, f, ensure_ascii=False, indent=2)
            print(f"案例数据保存到: {case_output}")
        else:
            print("警告: 没有案例数据")
            case_output = ""

        # 保存情景数据
        scenario_output = output_dir / "scenarios.json"
        if scenarios:
            with open(scenario_output, 'w', encoding='utf-8') as f:
                json.dump(scenarios, f, ensure_ascii=False, indent=2)
            print(f"情景数据保存到: {scenario_output}")
        else:
            print("警告: 没有情景数据")
            scenario_output = ""

        # 保存问答数据
        qa_output = output_dir / "qa_pairs.json"
        if qa_data:
            with open(qa_output, 'w', encoding='utf-8') as f:
                json.dump(qa_data, f, ensure_ascii=False, indent=2)
            print(f"问答数据保存到: {qa_output}")
        else:
            print("警告: 没有问答数据")
            qa_output = ""

        return str(case_output), str(scenario_output), str(qa_output)


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="预处理数据")
    parser.add_argument("--input_file", type=str,
                        default="data/raw/extracted_data.json",
                        help="输入JSON文件路径")
    parser.add_argument("--output_dir", type=str,
                        default="data/processed",
                        help="输出目录")
    parser.add_argument("--direct_process", action="store_true",
                        help="直接处理原始文档，跳过提取步骤")

    args = parser.parse_args()

    preprocessor = DataPreprocessor()
    preprocessor.process_all(args.input_file, args.output_dir)


if __name__ == "__main__":
    main()