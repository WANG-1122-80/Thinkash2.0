#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
数据提取脚本 - 从文档文件中提取文本内容
"""

import os
import sys
import re
import pandas as pd
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from tqdm import tqdm

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 尝试导入文档处理库
try:
    from docx import Document
    DOCX_AVAILABLE = True
except ImportError:
    DOCX_AVAILABLE = False
    print("警告: python-docx 未安装，将无法处理 .docx 文件")

try:
    import PyPDF2
    PDF_AVAILABLE = True
except ImportError:
    PDF_AVAILABLE = False
    print("警告: PyPDF2 未安装，将无法处理 .pdf 文件")

try:
    import openpyxl
    EXCEL_AVAILABLE = True
except ImportError:
    EXCEL_AVAILABLE = False
    print("警告: openpyxl 未安装，将无法处理 .xlsx 文件")


class DataExtractor:
    """数据提取器类"""

    def __init__(self, base_dir: str = "data/raw"):
        self.base_dir = Path(base_dir)
        self.extracted_data = []

    def extract_docx(self, file_path: Path) -> str:
        """提取 .docx 文件内容"""
        if not DOCX_AVAILABLE:
            print(f"  ⚠ python-docx 未安装，跳过 {file_path.name}")
            return ""

        try:
            doc = Document(file_path)
            text = []
            for paragraph in doc.paragraphs:
                if paragraph.text.strip():
                    text.append(paragraph.text.strip())
            return "\n".join(text)
        except Exception as e:
            print(f"处理 {file_path} 时出错: {e}")
            return ""

    def extract_pdf(self, file_path: Path) -> str:
        """提取 .pdf 文件内容"""
        if not PDF_AVAILABLE:
            print(f"  ⚠ PyPDF2 未安装，跳过 {file_path.name}")
            return ""

        try:
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    text += page.extract_text()
            return text
        except Exception as e:
            print(f"处理 {file_path} 时出错: {e}")
            return ""

    def extract_doc(self, file_path: Path) -> str:
        """提取 .doc 文件内容"""
        try:
            # 尝试不同编码读取
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding, errors='ignore') as f:
                        content = f.read()
                    if content.strip():
                        return content
                except:
                    continue
            return ""
        except Exception as e:
            print(f"处理 {file_path} 时出错: {e}")
            return ""

    def extract_txt(self, file_path: Path) -> str:
        """提取 .txt 文件内容"""
        try:
            # 尝试不同编码读取
            encodings = ['utf-8', 'gbk', 'gb2312', 'latin-1']
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as f:
                        content = f.read()
                    if content.strip():
                        return content
                except:
                    continue
            return ""
        except Exception as e:
            print(f"处理 {file_path} 时出错: {e}")
            return ""

    def extract_excel(self, file_path: Path) -> List[Dict[str, Any]]:
        """提取 .xlsx 文件内容"""
        if not EXCEL_AVAILABLE:
            print(f"  ⚠ openpyxl 未安装，跳过 {file_path.name}")
            return []

        try:
            wb = openpyxl.load_workbook(file_path, read_only=True)
            data = []

            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]

                # 获取标题行
                headers = []
                for cell in ws[1]:
                    if cell.value:
                        headers.append(str(cell.value).strip())

                # 读取数据行
                for row in ws.iter_rows(min_row=2, values_only=True):
                    row_data = {}
                    for i, cell in enumerate(row):
                        if i < len(headers) and cell:
                            row_data[headers[i]] = str(cell).strip()
                    if row_data:
                        data.append({
                            "sheet": sheet_name,
                            "data": row_data,
                            "source": file_path.name
                        })

            return data
        except Exception as e:
            print(f"处理 {file_path} 时出错: {e}")
            return []

    def clean_text(self, text: str) -> str:
        """清理文本"""
        if not text:
            return ""

        # 移除多余的空格和换行
        text = re.sub(r'\s+', ' ', text)
        # 移除特殊字符（保留中文、英文、数字和常用标点）
        text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；："\'《》【】、（）\-]', '', text)
        return text.strip()

    def guess_category(self, filename: str) -> str:
        """根据文件名猜测类别"""
        filename_lower = filename.lower()

        if any(keyword in filename_lower for keyword in
               ['案例', 'case', '辅导', '咨询', '厌学', '焦虑', '抑郁', '心理']):
            return "case_studies"
        elif any(keyword in filename_lower for keyword in
                 ['情景', '场景', '教案', '活动', '课程', '教学']):
            return "scenarios"
        elif any(keyword in filename_lower for keyword in
                 ['问答', 'qa', '问题', '答案', '数据库', '问答题']):
            return "qa_database"
        else:
            return "unknown"

    def extract_file(self, file_path: Path, category: str) -> Optional[Dict[str, Any]]:
        """根据文件类型提取内容"""
        suffix = file_path.suffix.lower()

        if suffix == '.docx':
            content = self.extract_docx(file_path)
        elif suffix == '.pdf':
            content = self.extract_pdf(file_path)
        elif suffix == '.doc':
            content = self.extract_doc(file_path)
        elif suffix == '.xlsx':
            content_data = self.extract_excel(file_path)
            # 将Excel数据转换为文本格式
            content_parts = []
            for item in content_data:
                if item['data']:
                    content_parts.append(json.dumps(item['data'], ensure_ascii=False))
            content = "\n\n".join(content_parts)
        elif suffix in ['.txt', '.text']:
            content = self.extract_txt(file_path)
        else:
            print(f"  ⚠ 不支持的文件类型: {suffix} ({file_path.name})")
            return None

        if not content or (isinstance(content, str) and len(content.strip()) < 50):
            print(f"  ⚠ 内容为空或太短 (<50字符): {file_path.name}")
            return None

        # 清理内容
        content = self.clean_text(content)

        if len(content.strip()) < 50:
            print(f"  ⚠ 清理后内容太短 (<50字符): {file_path.name}")
            return None

        return {
            "file_name": file_path.name,
            "category": category,
            "content": content,
            "file_path": str(file_path),
            "file_size": file_path.stat().st_size
        }

    def extract_all(self):
        """提取所有数据"""
        print(f"扫描目录: {self.base_dir}")

        # 检查目录是否存在
        if not self.base_dir.exists():
            print(f"错误: 目录不存在: {self.base_dir}")
            print(f"请创建目录: {self.base_dir}")
            print(f"或使用 --input_dir 参数指定正确目录")
            return

        # 获取所有文件和子目录
        all_items = list(self.base_dir.iterdir())

        if not all_items:
            print(f"错误: 目录为空: {self.base_dir}")
            return

        # 判断目录结构
        subdirs = [item for item in all_items if item.is_dir()]
        files = [item for item in all_items if item.is_file()]

        # 如果有子目录，检查是否是标准结构
        if subdirs:
            has_case_studies = any('case' in d.name.lower() or '案例' in d.name for d in subdirs)
            has_scenarios = any('scen' in d.name.lower() or '情景' in d.name for d in subdirs)
            has_qa = any('qa' in d.name.lower() or '问答' in d.name for d in subdirs)

            if has_case_studies or has_scenarios or has_qa:
                # 使用子目录结构
                for subdir in subdirs:
                    subdir_name = subdir.name.lower()
                    if 'case' in subdir_name or '案例' in subdir_name:
                        category = "case_studies"
                    elif 'scen' in subdir_name or '情景' in subdir_name:
                        category = "scenarios"
                    elif 'qa' in subdir_name or '问答' in subdir_name:
                        category = "qa_database"
                    else:
                        category = self.guess_category(subdir.name)

                    print(f"处理目录: {subdir.name} -> {category}")
                    self.process_directory(subdir, category)
            else:
                # 所有子目录作为独立的类别
                for subdir in subdirs:
                    category = self.guess_category(subdir.name)
                    print(f"处理目录: {subdir.name} -> {category}")
                    self.process_directory(subdir, category)

        # 处理根目录下的文件
        if files:
            print("处理根目录下的文件...")
            for file_path in tqdm(files, desc="处理文件"):
                category = self.guess_category(file_path.name)
                data = self.extract_file(file_path, category)
                if data:
                    self.extracted_data.append(data)

        print(f"总共提取了 {len(self.extracted_data)} 个文件的数据")

        if len(self.extracted_data) == 0:
            print("\n⚠ 警告: 没有提取到任何数据")
            print("可能的原因:")
            print("1. 目录中没有文件")
            print("2. 文件格式不支持")
            print("3. 文件内容为空或太短")
            print("4. 需要的库未安装 (python-docx, PyPDF2, openpyxl)")
            print("\n支持的格式:")
            print("  - .txt: 纯文本文件")
            print("  - .docx: Word文档 (需要 python-docx)")
            print("  - .pdf: PDF文件 (需要 PyPDF2)")
            print("  - .xlsx: Excel文件 (需要 openpyxl)")

    def process_directory(self, directory: Path, category: str):
        """处理目录中的文件"""
        files = list(directory.glob("*"))
        if not files:
            print(f"  ⚠ 目录为空: {directory}")
            return

        for file_path in tqdm(files, desc=f"处理 {directory.name}"):
            if file_path.is_file():
                data = self.extract_file(file_path, category)
                if data:
                    self.extracted_data.append(data)

    def save_to_json(self, output_path: str = "data/raw/extracted_data.json"):
        """保存提取的数据"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(self.extracted_data, f, ensure_ascii=False, indent=2)

        print(f"数据已保存到: {output_path}")

        # 保存统计信息
        stats = {
            "total_files": len(self.extracted_data),
            "by_category": {},
            "total_chars": 0,
            "avg_chars_per_file": 0
        }

        for item in self.extracted_data:
            category = item["category"]
            if category not in stats["by_category"]:
                stats["by_category"][category] = {
                    "count": 0,
                    "total_chars": 0
                }
            stats["by_category"][category]["count"] += 1
            stats["by_category"][category]["total_chars"] += len(item["content"])
            stats["total_chars"] += len(item["content"])

        if stats["total_files"] > 0:
            stats["avg_chars_per_file"] = stats["total_chars"] // stats["total_files"]

        stats_path = output_path.parent / "extraction_stats.json"
        with open(stats_path, 'w', encoding='utf-8') as f:
            json.dump(stats, f, ensure_ascii=False, indent=2)

        print(f"统计信息已保存到: {stats_path}")

        # 打印统计信息
        print("\n📊 提取统计:")
        print(f"  总文件数: {stats['total_files']}")
        print(f"  总字符数: {stats['total_chars']}")
        print(f"  平均每文件字符数: {stats['avg_chars_per_file']}")

        for category, cat_stats in stats['by_category'].items():
            print(f"  {category}: {cat_stats['count']} 文件, {cat_stats['total_chars']} 字符")

        return output_path


def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="提取文档数据")
    parser.add_argument("--input_dir", type=str, default="data/raw",
                        help="原始数据目录")
    parser.add_argument("--output_file", type=str,
                        default="data/raw/extracted_data.json",
                        help="输出JSON文件路径")
    parser.add_argument("--create_test_data", action="store_true",
                        help="创建测试数据")

    args = parser.parse_args()

    # 如果需要创建测试数据
    if args.create_test_data:
        from pathlib import Path
        data_dir = Path(args.input_dir)
        for subdir in ["case_studies", "scenarios", "qa_database"]:
            (data_dir / subdir).mkdir(parents=True, exist_ok=True)

        # 创建简单的测试文件
        test_content = "这是一个测试文件。包含一些示例内容用于验证数据提取功能。"
        (data_dir / "case_studies" / "test_case.txt").write_text(test_content, encoding='utf-8')
        (data_dir / "scenarios" / "test_scenario.txt").write_text(test_content, encoding='utf-8')
        (data_dir / "qa_database" / "test_qa.txt").write_text(test_content, encoding='utf-8')
        print(f"✅ 测试数据已创建在: {data_dir}")

    # 创建提取器
    extractor = DataExtractor(args.input_dir)

    # 提取数据
    extractor.extract_all()

    if len(extractor.extracted_data) == 0:
        print("\n❌ 没有提取到数据，请检查:")
        print(f"  1. 确保 {args.input_dir} 目录中有文件")
        print(f"  2. 文件格式支持: .txt, .docx, .pdf, .xlsx")
        print(f"  3. 对于 .docx/.pdf/.xlsx 文件，需要安装相应库")
        print(f"  4. 可以尝试运行: python scripts/extract_data.py --create_test_data")
        return

    # 保存数据
    extractor.save_to_json(args.output_file)


if __name__ == "__main__":
    main()