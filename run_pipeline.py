#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行完整训练管道 - Python版本（跨平台，已解决中文编码兼容问题）
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path
import logging

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('pipeline.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_command(cmd, description):
    """运行命令并处理输出（回归utf-8编码，解决脚本解析错误）"""
    logger.info(f"开始: {description}")
    logger.info(f"命令: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            # 改回：utf-8 编码，匹配 train_model.py 的编码格式
            encoding='utf-8',
            # 保留错误处理，避免个别特殊字节导致崩溃
            errors='ignore'
        )
        logger.info(f"完成: {description}")
        if result.stdout:
            logger.debug(f"输出:\n{result.stdout}")
        return True
    except subprocess.CalledProcessError as e:
        logger.error(f"失败: {description}")
        logger.error(f"错误输出:\n{e.stderr}")
        return False
    except Exception as e:
        logger.error(f"执行错误: {e}")
        return False

def check_data_files():
    """检查数据文件是否存在"""
    required_dirs = [
        "data/raw/case_studies",
        "data/raw/scenarios",
        "data/raw/qa_database"
    ]

    missing_dirs = []
    for dir_path in required_dirs:
        if not Path(dir_path).exists():
            missing_dirs.append(dir_path)

    if missing_dirs:
        logger.warning(f"以下目录不存在: {missing_dirs}")
        logger.info("请将您的文档文件放入对应目录:")
        logger.info("  - data/raw/case_studies/: 50个青少年心理案例")
        logger.info("  - data/raw/scenarios/: 青少年情景资料")
        logger.info("  - data/raw/qa_database/: 心理问答数据库")

        response = input("是否继续？(某些步骤可能会失败) (y/n): ")
        return response.lower() == 'y'

    return True

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="运行训练管道")
    parser.add_argument("--model", type=str,
                        default="Qwen/Qwen2.5-1.5B-Instruct",
                        help="模型名称")
    parser.add_argument("--epochs", type=int, default=3,
                        help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=2,
                        help="批次大小")
    parser.add_argument("--lr", type=float, default=2e-4,
                        help="学习率")
    parser.add_argument("--output", type=str,
                        default="./models/psych_counselor",
                        help="输出目录")
    parser.add_argument("--skip_extraction", action="store_true",
                        help="跳过数据提取步骤")
    parser.add_argument("--skip_preprocessing", action="store_true",
                        help="跳过数据预处理步骤")
    parser.add_argument("--skip_training", action="store_true",
                        help="跳过训练步骤")

    args = parser.parse_args()

    logger.info("=" * 60)
    logger.info("青少年心理辅导模型训练管道")
    logger.info("=" * 60)
    logger.info(f"模型: {args.model}")
    logger.info(f"训练轮数: {args.epochs}")
    logger.info(f"批次大小: {args.batch_size}")
    logger.info(f"学习率: {args.lr}")
    logger.info(f"输出目录: {args.output}")
    logger.info("=" * 60)

    # 检查数据文件
    if not check_data_files():
        logger.info("管道执行已取消")
        return

    # 获取脚本目录
    script_dir = Path(__file__).parent / "scripts"

    # 步骤1: 数据提取
    if not args.skip_extraction:
        success = run_command(
            [
                sys.executable, str(script_dir / "extract_data.py"),
                "--input_dir", "data/raw",
                "--output_file", "data/raw/extracted_data.json"
            ],
            "数据提取"
        )
        if not success:
            logger.error("数据提取失败，停止管道")
            return

    # 步骤2: 数据预处理
    if not args.skip_preprocessing:
        success = run_command(
            [
                sys.executable, str(script_dir / "preprocess_data.py"),
                "--input_file", "data/raw/extracted_data.json",
                "--output_dir", "data/processed"
            ],
            "数据预处理"
        )
        if not success:
            logger.error("数据预处理失败，停止管道")
            return

    # 步骤3: 训练数据准备
    success = run_command(
        [
            sys.executable, str(script_dir / "prepare_training_data.py"),
            "--processed_dir", "data/processed",
            "--output_dir", "data/processed"
        ],
        "训练数据准备"
    )
    if not success:
        logger.error("训练数据准备失败，停止管道")
        return

    # 步骤4: 模型训练
    if not args.skip_training:
        success = run_command(
            [
                sys.executable, str(script_dir / "train_model.py"),
                "--model_name", args.model,
                "--train_file", "data/processed/chat_train.jsonl",
                "--val_file", "data/processed/chat_valid.jsonl",
                "--output_dir", args.output,
                "--epochs", str(args.epochs),
                "--batch_size", str(args.batch_size),
                "--learning_rate", str(args.lr),
                "--lora"
            ],
            "模型训练"
        )
        if not success:
            logger.error("模型训练失败")
            return

    logger.info("=" * 60)
    logger.info("管道执行完成!")
    logger.info(f"模型保存在: {args.output}")
    logger.info("=" * 60)

if __name__ == "__main__":
    main()