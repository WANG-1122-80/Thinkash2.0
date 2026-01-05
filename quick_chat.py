# quick_chat.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速启动聊天测试
"""

import sys
from pathlib import Path

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent))

from scripts.chat_test import RealTimeChatTester
import torch

def quick_test():
    """快速测试"""
    print("="*60)
    print("快速聊天测试")
    print("="*60)

    # 检查GPU
    if torch.cuda.is_available():
        print(f"✅ GPU可用: {torch.cuda.get_device_name(0)}")
    else:
        print("⚠  GPU不可用，使用CPU（可能会慢）")

    # 查找模型
    model_paths = [
        "./models/psych_counselor",
        "./models/psych_counselor_v1",
        "./models",
        "models"
    ]

    selected_path = None
    for path in model_paths:
        p = Path(path)
        if p.exists():
            selected_path = path
            print(f"✅ 找到模型: {path}")
            break

    if not selected_path:
        print("❌ 没有找到训练好的模型")
        print("请先训练模型: python scripts/train_model.py")
        return

    # 创建测试器
    tester = RealTimeChatTester(selected_path)

    # 加载模型
    print("\n📥 加载模型中...")
    if not tester.load_model():
        print("❌ 模型加载失败")
        return

    print("\n✅ 准备就绪！开始对话吧！")
    print("   输入 '/help' 查看可用命令")
    print("="*60)

    # 启动交互式聊天
    tester.start_interactive_chat()

if __name__ == "__main__":
    quick_test()