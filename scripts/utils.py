#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
增强版实用工具函数 - 支持混合格式文档处理
"""

import os
import json
import yaml
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import logging

logger = logging.getLogger(__name__)

def ensure_directory(path: str) -> Path:
    """确保目录存在"""
    path_obj = Path(path)
    path_obj.mkdir(parents=True, exist_ok=True)
    return path_obj

def load_config(config_path: str) -> Dict[str, Any]:
    """加载配置文件"""
    config_path = Path(config_path)

    if not config_path.exists():
        logger.warning(f"配置文件不存在: {config_path}")
        return {}

    with open(config_path, 'r', encoding='utf-8') as f:
        if config_path.suffix in ['.yaml', '.yml']:
            return yaml.safe_load(f)
        elif config_path.suffix == '.json':
            return json.load(f)
        else:
            raise ValueError(f"不支持的配置文件格式: {config_path.suffix}")

def save_json(data: Any, filepath: str, indent: int = 2):
    """保存JSON文件"""
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=indent)

def load_json(filepath: str) -> Any:
    """加载JSON文件"""
    filepath = Path(filepath)

    if not filepath.exists():
        logger.warning(f"JSON文件不存在: {filepath}")
        return None

    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)

def extract_document_content(file_path: Path) -> str:
    """提取文档内容（支持多种格式）"""
    suffix = file_path.suffix.lower()

    try:
        if suffix == '.docx':
            return extract_docx_content(file_path)
        elif suffix == '.pdf':
            return extract_pdf_content(file_path)
        elif suffix == '.doc':
            return extract_doc_content(file_path)
        elif suffix in ['.xlsx', '.xls']:
            return extract_excel_content(file_path)
        elif suffix == '.txt':
            return extract_txt_content(file_path)
        else:
            logger.warning(f"不支持的文件格式: {suffix}")
            return ""
    except Exception as e:
        logger.error(f"提取文件内容失败 {file_path}: {e}")
        return ""

def extract_docx_content(file_path: Path) -> str:
    """提取.docx文件内容"""
    try:
        from docx import Document
        doc = Document(file_path)
        text = []
        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                text.append(paragraph.text.strip())
        return "\n".join(text)
    except ImportError:
        logger.error("需要安装 python-docx: pip install python-docx")
        return ""
    except Exception as e:
        logger.error(f"提取docx内容失败: {e}")
        return ""

def extract_pdf_content(file_path: Path) -> str:
    """提取.pdf文件内容"""
    try:
        # 尝试使用pdfplumber
        import pdfplumber
        text = ""
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        return text
    except ImportError:
        try:
            # 回退到PyPDF2
            import PyPDF2
            text = ""
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                for page in pdf_reader.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
            return text
        except ImportError:
            logger.error("需要安装 pdfplumber 或 PyPDF2: pip install pdfplumber")
            return ""
    except Exception as e:
        logger.error(f"提取pdf内容失败: {e}")
        return ""

def extract_doc_content(file_path: Path) -> str:
    """提取.doc文件内容"""
    try:
        # .doc文件需要特殊处理
        # 尝试使用antiword或catdoc（需要系统安装）
        import subprocess
        result = subprocess.run(
            ['antiword', str(file_path)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore'
        )
        if result.returncode == 0:
            return result.stdout

        # 尝试使用catdoc
        result = subprocess.run(
            ['catdoc', str(file_path)],
            capture_output=True,
            text=True,
            encoding='utf-8',
            errors='ignore'
        )
        if result.returncode == 0:
            return result.stdout

        # 如果都没有，尝试用二进制读取
        with open(file_path, 'rb') as f:
            content = f.read()
            # 尝试解码
            try:
                return content.decode('utf-8', errors='ignore')
            except:
                return content.decode('gbk', errors='ignore')
    except Exception as e:
        logger.error(f"提取doc内容失败: {e}")
        return ""

def extract_excel_content(file_path: Path) -> str:
    """提取Excel文件内容"""
    try:
        import pandas as pd
        text_parts = []

        # 尝试读取所有sheet
        try:
            excel_file = pd.ExcelFile(file_path)
            for sheet_name in excel_file.sheet_names:
                df = pd.read_excel(file_path, sheet_name=sheet_name)
                text_parts.append(f"工作表: {sheet_name}")
                text_parts.append(str(df.to_string()))
                text_parts.append("")  # 空行分隔
        except:
            # 如果pandas失败，尝试openpyxl
            import openpyxl
            wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
            for sheet_name in wb.sheetnames:
                ws = wb[sheet_name]
                text_parts.append(f"工作表: {sheet_name}")
                for row in ws.iter_rows(values_only=True):
                    row_text = " | ".join([str(cell) if cell is not None else "" for cell in row])
                    text_parts.append(row_text)
                text_parts.append("")

        return "\n".join(text_parts)
    except ImportError:
        logger.error("需要安装 pandas 或 openpyxl")
        return ""
    except Exception as e:
        logger.error(f"提取Excel内容失败: {e}")
        return ""

def extract_txt_content(file_path: Path) -> str:
    """提取文本文件内容"""
    try:
        # 尝试多种编码
        encodings = ['utf-8', 'gbk', 'gb2312', 'utf-16', 'iso-8859-1']

        for encoding in encodings:
            try:
                with open(file_path, 'r', encoding=encoding) as f:
                    return f.read()
            except UnicodeDecodeError:
                continue

        # 如果所有编码都失败，使用二进制读取
        with open(file_path, 'rb') as f:
            return f.read().decode('utf-8', errors='ignore')
    except Exception as e:
        logger.error(f"提取txt内容失败: {e}")
        return ""

def count_tokens(text: str, tokenizer=None) -> int:
    """计算文本的token数量"""
    if tokenizer is None:
        # 简单估算：中文字符算1个token，英文单词平均算0.7个token
        chinese_chars = sum(1 for char in text if '\u4e00' <= char <= '\u9fff')
        other_chars = len(text) - chinese_chars
        return int(chinese_chars + other_chars * 0.7)
    else:
        return len(tokenizer.encode(text))

def format_time(seconds: float) -> str:
    """格式化时间"""
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        minutes = seconds / 60
        return f"{minutes:.1f}分钟"
    else:
        hours = seconds / 3600
        return f"{hours:.1f}小时"

def clean_text_for_training(text: str) -> str:
    """清理文本用于训练"""
    if not text:
        return ""

    # 移除多余的空格和换行
    text = re.sub(r'\s+', ' ', text)

    # 移除特殊字符（保留中文、英文、数字和常用标点）
    text = re.sub(r'[^\u4e00-\u9fa5a-zA-Z0-9\s，。！？；："\'《》【】、（）\-\.]', '', text)

    # 移除URL
    text = re.sub(r'https?://\S+', '', text)

    # 移除邮箱
    text = re.sub(r'\S+@\S+', '', text)

    return text.strip()