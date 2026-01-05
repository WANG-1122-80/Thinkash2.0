"""
核心训练模块 - 分离核心逻辑以便复用
"""

import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    set_seed,
)
from transformers.trainer_utils import get_last_checkpoint
from peft import LoraConfig, get_peft_model, TaskType
from datasets import load_dataset
import logging
from dataclasses import dataclass, field
from typing import Optional, List

logger = logging.getLogger(__name__)

@dataclass
class ModelArguments:
    """模型参数"""
    model_name_or_path: str = field(
        default="Qwen/Qwen2.5-1.5B-Instruct",
        metadata={"help": "模型名称或路径"}
    )
    tokenizer_name_or_path: Optional[str] = field(
        default=None,
        metadata={"help": "Tokenizer名称或路径"}
    )
    use_lora: bool = field(
        default=True,
        metadata={"help": "是否使用LoRA"}
    )
    lora_r: int = field(
        default=16,
        metadata={"help": "LoRA秩"}
    )
    lora_alpha: int = field(
        default=32,
        metadata={"help": "LoRA alpha"}
    )
    lora_dropout: float = field(
        default=0.1,
        metadata={"help": "LoRA dropout"}
    )
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"],
        metadata={"help": "LoRA目标模块"}
    )
    cache_dir: Optional[str] = field(
        default=None,
        metadata={"help": "缓存目录"}
    )
    model_max_length: int = field(
        default=1024,
        metadata={"help": "模型最大长度"}
    )

@dataclass
class DataArguments:
    """数据参数"""
    train_file: str = field(
        default="data/processed/chat_train.jsonl",
        metadata={"help": "训练文件路径"}
    )
    validation_file: str = field(
        default="data/processed/chat_valid.jsonl",
        metadata={"help": "验证文件路径"}
    )
    test_file: Optional[str] = field(
        default=None,
        metadata={"help": "测试文件路径"}
    )
    max_train_samples: Optional[int] = field(
        default=None,
        metadata={"help": "最大训练样本数"}
    )
    max_eval_samples: Optional[int] = field(
        default=None,
        metadata={"help": "最大验证样本数"}
    )
    preprocessing_num_workers: Optional[int] = field(
        default=None,
        metadata={"help": "预处理工作线程数"}
    )
    overwrite_cache: bool = field(
        default=False,
        metadata={"help": "是否覆盖缓存"}
    )

class PsychologicalCounselorTrainer:
    """心理辅导模型训练器"""

    def __init__(self, model_args, data_args, training_args):
        self.model_args = model_args
        self.data_args = data_args
        self.training_args = training_args

        # 设置设备
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info(f"使用设备: {self.device}")

        # 设置随机种子
        set_seed(training_args.seed)

    def load_tokenizer(self):
        """加载tokenizer"""
        tokenizer_path = self.model_args.tokenizer_name_or_path or self.model_args.model_name_or_path

        logger.info(f"加载tokenizer: {tokenizer_path}")

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_path,
                cache_dir=self.model_args.cache_dir,
                model_max_length=self.model_args.model_max_length,
                padding_side="right",
                use_fast=True,
                trust_remote_code=True
            )

            # 设置pad token
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token

            return tokenizer
        except Exception as e:
            logger.error(f"加载tokenizer失败: {e}")
            raise

    def load_model(self):
        """加载模型"""
        logger.info(f"加载模型: {self.model_args.model_name_or_path}")

        try:
            # 根据设备选择torch_dtype
            if self.training_args.fp16:
                torch_dtype = torch.float16
            elif self.training_args.bf16:
                torch_dtype = torch.bfloat16
            else:
                torch_dtype = torch.float32

            model = AutoModelForCausalLM.from_pretrained(
                self.model_args.model_name_or_path,
                cache_dir=self.model_args.cache_dir,
                torch_dtype=torch_dtype,
                trust_remote_code=True,
                device_map="auto" if torch.cuda.is_available() else None
            )

            # 应用LoRA
            if self.model_args.use_lora:
                logger.info("应用LoRA适配器...")
                lora_config = LoraConfig(
                    task_type=TaskType.CAUSAL_LM,
                    r=self.model_args.lora_r,
                    lora_alpha=self.model_args.lora_alpha,
                    lora_dropout=self.model_args.lora_dropout,
                    target_modules=self.model_args.lora_target_modules,
                    bias="none"
                )
                model = get_peft_model(model, lora_config)

                # 打印可训练参数
                trainable_params = 0
                all_params = 0
                for _, param in model.named_parameters():
                    all_params += param.numel()
                    if param.requires_grad:
                        trainable_params += param.numel()

                logger.info(f"总参数量: {all_params:,}")
                logger.info(f"可训练参数量: {trainable_params:,}")
                logger.info(f"可训练参数比例: {100 * trainable_params / all_params:.2f}%")

            return model
        except Exception as e:
            logger.error(f"加载模型失败: {e}")
            raise

    def preprocess_function(self, examples, tokenizer):
        """预处理函数"""
        # 构建对话文本
        messages = examples.get("messages", [])

        if not messages:
            # 如果是instruction格式
            instruction = examples.get("instruction", "")
            output = examples.get("output", "")
            text = f"Instruction: {instruction}\n\nResponse: {output}"
        else:
            # 构建对话格式
            text = ""
            for msg in messages:
                role = msg.get("role", "")
                content = msg.get("content", "")
                if role == "system":
                    text += f"<|system|>\n{content}</s>\n"
                elif role == "user":
                    text += f"<|user|>\n{content}</s>\n"
                elif role == "assistant":
                    text += f"<|assistant|>\n{content}</s>\n"

        # Tokenize
        result = tokenizer(
            text,
            truncation=True,
            max_length=self.model_args.model_max_length,
            padding=False,
            return_tensors=None
        )

        # 设置标签
        result["labels"] = result["input_ids"].copy()

        return result

    def load_datasets(self, tokenizer):
        """加载数据集"""
        data_files = {}

        if self.data_args.train_file is not None:
            data_files["train"] = self.data_args.train_file
        if self.data_args.validation_file is not None:
            data_files["validation"] = self.data_args.validation_file
        if self.data_args.test_file is not None:
            data_files["test"] = self.data_args.test_file

        logger.info(f"加载数据文件: {data_files}")

        try:
            raw_datasets = load_dataset(
                "json",
                data_files=data_files,
                cache_dir=self.model_args.cache_dir
            )

            # 预处理函数（使用偏函数传递tokenizer）
            from functools import partial
            preprocess_func = partial(self.preprocess_function, tokenizer=tokenizer)

            # 预处理数据集
            tokenized_datasets = raw_datasets.map(
                preprocess_func,
                batched=True,
                num_proc=self.data_args.preprocessing_num_workers or 1,
                remove_columns=raw_datasets["train"].column_names,
                load_from_cache_file=not self.data_args.overwrite_cache,
                desc="预处理数据集"
            )

            # 限制样本数
            train_dataset = tokenized_datasets["train"]
            if self.data_args.max_train_samples is not None:
                train_dataset = train_dataset.select(
                    range(min(len(train_dataset), self.data_args.max_train_samples))
                )

            eval_dataset = None
            if "validation" in tokenized_datasets:
                eval_dataset = tokenized_datasets["validation"]
                if self.data_args.max_eval_samples is not None:
                    eval_dataset = eval_dataset.select(
                        range(min(len(eval_dataset), self.data_args.max_eval_samples))
                    )

            logger.info(f"训练集大小: {len(train_dataset)}")
            if eval_dataset:
                logger.info(f"验证集大小: {len(eval_dataset)}")

            return train_dataset, eval_dataset

        except Exception as e:
            logger.error(f"加载数据集失败: {e}")
            raise

    def train(self):
        """训练模型"""
        try:
            # 加载tokenizer和模型
            tokenizer = self.load_tokenizer()
            model = self.load_model()

            # 加载数据集
            train_dataset, eval_dataset = self.load_datasets(tokenizer)

            # 数据收集器
            data_collator = DataCollatorForLanguageModeling(
                tokenizer=tokenizer,
                mlm=False
            )

            # 创建Trainer
            trainer = Trainer(
                model=model,
                args=self.training_args,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                tokenizer=tokenizer,
                data_collator=data_collator,
            )

            # 检查是否有检查点
            checkpoint = None
            import os
            if os.path.isdir(self.training_args.output_dir):
                checkpoint = get_last_checkpoint(self.training_args.output_dir)
                if checkpoint:
                    logger.info(f"从检查点恢复: {checkpoint}")

            # 训练
            logger.info("开始训练...")
            train_result = trainer.train(resume_from_checkpoint=checkpoint)

            # 保存模型
            logger.info("保存模型...")
            trainer.save_model()
            trainer.save_state()

            # 保存训练结果
            metrics = train_result.metrics
            trainer.log_metrics("train", metrics)
            trainer.save_metrics("train", metrics)

            if eval_dataset is not None:
                logger.info("评估模型...")
                eval_metrics = trainer.evaluate()
                trainer.log_metrics("eval", eval_metrics)
                trainer.save_metrics("eval", eval_metrics)

            logger.info("训练完成！")
            return trainer

        except Exception as e:
            logger.error(f"训练失败: {e}")
            raise