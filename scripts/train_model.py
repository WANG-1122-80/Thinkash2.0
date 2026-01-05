#!/usr/bin/env python3
# -*- coding: utf-8 -*-  # 改回：Python 推荐编码，避免解析错误
"""
增强版训练脚本 - 适配IntelliJ IDEA环境
"""

import os
import sys
import logging
from pathlib import Path

# 添加项目根目录到Python路径
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

# 配置日志（日志文件写入指定 utf-8 编码，避免中文乱码）
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('training.log', encoding='utf-8', errors='ignore'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def setup_environment():
    """设置环境"""
    import torch
    import transformers

    logger.info(f"PyTorch版本: {torch.__version__}")
    logger.info(f"Transformers版本: {transformers.__version__}")
    logger.info(f"CUDA可用: {torch.cuda.is_available()}")

    if torch.cuda.is_available():
        logger.info(f"GPU设备: {torch.cuda.get_device_name(0)}")
        logger.info(f"GPU内存: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")

    return torch.cuda.is_available()

def check_dependencies():
    """检查依赖包（修复scikit-learn检测逻辑，解决明明安装却提示缺失的问题）"""
    # 核心：构建「pip包名: 实际导入模块名」的映射关系
    package_module_mapping = {
        'torch': 'torch',
        'transformers': 'transformers',
        'datasets': 'datasets',
        'peft': 'peft',
        'accelerate': 'accelerate',
        'wandb': 'wandb',
        'scikit-learn': 'sklearn'  # 关键：scikit-learn 对应导入模块 sklearn
    }

    missing_packages = []
    for package_name, module_name in package_module_mapping.items():
        try:
            __import__(module_name)
        except ImportError:
            missing_packages.append(package_name)

    if missing_packages:
        logger.error(f"缺少依赖包: {missing_packages}")
        logger.info("请运行: pip install -r requirements.txt")
        return False

    return True

# 主训练代码（保留所有原有功能）
def main():
    """主函数"""
    if not check_dependencies():
        sys.exit(1)

    has_gpu = setup_environment()

    if not has_gpu:
        logger.warning("未检测到GPU，训练可能会非常慢！")
        logger.warning("建议使用带GPU的机器或Google Colab")

        # 询问是否继续
        response = input("是否继续CPU训练？(y/n): ")
        if response.lower() != 'y':
            logger.info("训练已取消")
            sys.exit(0)

    # 导入训练模块
    try:
        from scripts.train_model_core import PsychologicalCounselorTrainer
        from scripts.config import ModelArguments, DataArguments, TrainingArguments

        import argparse

        parser = argparse.ArgumentParser(description="训练心理辅导模型")

        # 添加参数
        parser.add_argument("--model_name", type=str,
                            default="Qwen/Qwen2.5-1.5B-Instruct",
                            help="模型名称")
        parser.add_argument("--train_file", type=str,
                            default="data/processed/chat_train.jsonl",
                            help="训练文件")
        parser.add_argument("--val_file", type=str,
                            default="data/processed/chat_valid.jsonl",
                            help="验证文件")
        parser.add_argument("--output_dir", type=str,
                            default="./models/psych_counselor",
                            help="输出目录")
        parser.add_argument("--epochs", type=int, default=3,
                            help="训练轮数")
        parser.add_argument("--batch_size", type=int, default=2,
                            help="批次大小")
        parser.add_argument("--learning_rate", type=float, default=2e-4,
                            help="学习率")
        parser.add_argument("--lora", action="store_true", default=True,
                            help="使用LoRA")
        parser.add_argument("--no_wandb", action="store_true", default=False,
                            help="不使用W&B")
        parser.add_argument("--config", type=str, default=None,
                            help="配置文件路径")

        args = parser.parse_args()

        logger.info("=" * 60)
        logger.info("青少年心理辅导模型训练")
        logger.info("=" * 60)
        logger.info(f"模型: {args.model_name}")
        logger.info(f"训练轮数: {args.epochs}")
        logger.info(f"批次大小: {args.batch_size}")
        logger.info(f"学习率: {args.learning_rate}")
        logger.info(f"LoRA: {'是' if args.lora else '否'}")
        logger.info(f"W&B: {'否' if args.no_wandb else '是'}")
        logger.info("=" * 60)

        # 创建参数对象
        model_args = ModelArguments(
            model_name_or_path=args.model_name,
            use_lora=args.lora
        )

        data_args = DataArguments(
            train_file=args.train_file,
            validation_file=args.val_file
        )

        training_args = TrainingArguments(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            report_to="wandb" if not args.no_wandb else "none",
            run_name="psych-counselor-v1"
        )

        # 创建训练器
        trainer = PsychologicalCounselorTrainer(
            model_args=model_args,
            data_args=data_args,
            training_args=training_args
        )

        # 开始训练
        trainer.train()

        logger.info("训练完成！")

    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    main()