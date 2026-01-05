"""
数据验证器 - 检查数据质量和格式
"""

import json
from pathlib import Path
from typing import List, Dict, Any
import logging

logger = logging.getLogger(__name__)

class DataValidator:
    """数据验证器"""

    def __init__(self, min_content_length: int = 50):
        self.min_content_length = min_content_length

    def validate_jsonl_file(self, filepath: Path) -> Dict[str, Any]:
        """验证JSONL文件"""
        stats = {
            "total_lines": 0,
            "valid_lines": 0,
            "invalid_lines": 0,
            "errors": []
        }

        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                for i, line in enumerate(f, 1):
                    stats["total_lines"] += 1

                    try:
                        data = json.loads(line.strip())

                        # 检查必需字段
                        if "messages" in data:
                            # 对话格式验证
                            if not isinstance(data["messages"], list):
                                stats["errors"].append(f"第{i}行: messages不是列表")
                                stats["invalid_lines"] += 1
                                continue

                            if len(data["messages"]) == 0:
                                stats["errors"].append(f"第{i}行: messages为空")
                                stats["invalid_lines"] += 1
                                continue

                            # 检查每个消息
                            valid_messages = True
                            for msg in data["messages"]:
                                if "role" not in msg or "content" not in msg:
                                    stats["errors"].append(f"第{i}行: 消息缺少role或content")
                                    valid_messages = False
                                    break

                                if not isinstance(msg["content"], str) or len(msg["content"].strip()) < 10:
                                    stats["errors"].append(f"第{i}行: 消息内容太短或不是字符串")
                                    valid_messages = False
                                    break

                            if not valid_messages:
                                stats["invalid_lines"] += 1
                                continue

                        elif "instruction" in data:
                            # 指令格式验证
                            if not data.get("output") or len(data["output"].strip()) < 20:
                                stats["errors"].append(f"第{i}行: output太短或缺失")
                                stats["invalid_lines"] += 1
                                continue

                        stats["valid_lines"] += 1

                    except json.JSONDecodeError as e:
                        stats["errors"].append(f"第{i}行: JSON解析错误 - {e}")
                        stats["invalid_lines"] += 1

        except Exception as e:
            stats["errors"].append(f"文件读取错误: {e}")

        return stats

    def validate_dataset(self, data_dir: str) -> Dict[str, Any]:
        """验证整个数据集"""
        data_dir = Path(data_dir)

        if not data_dir.exists():
            return {"error": f"目录不存在: {data_dir}"}

        results = {}

        for file_path in data_dir.glob("*.jsonl"):
            logger.info(f"验证文件: {file_path.name}")
            stats = self.validate_jsonl_file(file_path)
            results[file_path.name] = stats

            logger.info(f"  - 总行数: {stats['total_lines']}")
            logger.info(f"  - 有效行数: {stats['valid_lines']}")
            logger.info(f"  - 无效行数: {stats['invalid_lines']}")

            if stats['invalid_lines'] > 0:
                logger.warning(f"  - 错误数: {len(stats['errors'])}")

        return results