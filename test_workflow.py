# test_workflow.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整测试工作流
"""

import sys
from pathlib import Path
import subprocess
import json
import time

sys.path.insert(0, str(Path(__file__).parent))

def run_complete_test_workflow():
    """运行完整的测试工作流"""
    print("="*70)
    print("🤖 青少年心理辅导AI - 完整测试工作流")
    print("="*70)

    steps = [
        ("1. 检查模型文件", check_model_files),
        ("2. 快速交互测试", run_quick_interactive_test),
        ("3. 样本问题测试", run_sample_test),
        ("4. 批量性能测试", run_batch_performance_test),
        ("5. 生成测试报告", generate_test_report)
    ]

    results = {}

    for step_name, step_func in steps:
        print(f"\n{'='*70}")
        print(f"{step_name}")
        print(f"{'='*70}")

        try:
            result = step_func()
            results[step_name] = {"status": "✅ 成功", "result": result}
            print(f"✅ {step_name} 完成")
        except Exception as e:
            results[step_name] = {"status": "❌ 失败", "error": str(e)}
            print(f"❌ {step_name} 失败: {e}")

            # 询问是否继续
            continue_choice = input("\n是否继续下一项测试？(y/n): ")
            if continue_choice.lower() != 'y':
                break

    # 显示总结
    print_summary(results)

def check_model_files():
    """检查模型文件"""
    import torch
    from pathlib import Path

    print("检查模型文件...")

    model_paths = [
        Path("./models/psych_counselor"),
        Path("./models/psych_counselor_v1"),
        Path("./models")
    ]

    found_models = []
    for path in model_paths:
        if path.exists():
            # 检查是否有模型文件
            model_files = list(path.glob("*.bin")) + list(path.glob("*.safetensors"))
            if model_files:
                found_models.append({
                    "path": str(path),
                    "files": len(model_files),
                    "size": sum(f.stat().st_size for f in model_files if f.exists())
                })

    if not found_models:
        print("❌ 没有找到模型文件")
        print("请先训练模型: python scripts/train_model.py")
        return {"status": "no_model"}

    print(f"✅ 找到 {len(found_models)} 个模型")
    for model in found_models:
        size_mb = model["size"] / (1024 * 1024)
        print(f"  路径: {model['path']}")
        print(f"  文件数: {model['files']}")
        print(f"  大小: {size_mb:.1f} MB")

    # 检查GPU
    if torch.cuda.is_available():
        gpu_info = {
            "name": torch.cuda.get_device_name(0),
            "memory": torch.cuda.get_device_properties(0).total_memory / (1024**3)
        }
        print(f"✅ GPU: {gpu_info['name']} ({gpu_info['memory']:.1f} GB)")
    else:
        print("⚠  GPU不可用，将使用CPU")
        gpu_info = None

    return {
        "models": found_models,
        "gpu": gpu_info,
        "status": "ready"
    }

def run_quick_interactive_test():
    """运行快速交互测试"""
    print("\n启动快速交互测试...")
    print("（输入几个问题测试模型的基本功能）")

    # 这里可以调用之前的chat_test模块
    from scripts.chat_test import RealTimeChatTester

    tester = RealTimeChatTester()
    if not tester.load_model():
        return {"status": "model_load_failed"}

    # 测试几个预设问题
    test_questions = [
        "你好，你是谁？",
        "我最近学习压力很大，怎么办？",
        "谢谢你的帮助！"
    ]

    responses = []

    for question in test_questions:
        print(f"\n👤 测试问题: {question}")
        result = tester.generate_response(question)

        if result["success"]:
            print(f"🤖 回答: {result['response'][:100]}...")
            responses.append({
                "question": question,
                "response_length": len(result["response"]),
                "time_cost": result["time_cost"],
                "success": True
            })
        else:
            print(f"❌ 失败: {result['response']}")
            responses.append({
                "question": question,
                "error": result["response"],
                "success": False
            })

    return {
        "status": "completed",
        "responses": responses,
        "total_tests": len(test_questions),
        "successful_tests": sum(1 for r in responses if r["success"])
    }

def run_sample_test():
    """运行样本问题测试"""
    print("\n运行样本问题测试...")

    # 使用chat_test中的测试功能
    from scripts.chat_test import RealTimeChatTester

    tester = RealTimeChatTester()
    if not tester.load_model():
        return {"status": "model_load_failed"}

    tester.test_with_sample_questions()

    return {"status": "completed"}

def run_batch_performance_test():
    """运行批量性能测试"""
    print("\n运行批量性能测试...")

    # 使用batch_test模块
    from batch_test import run_batch_test
    run_batch_test()

    return {"status": "completed"}

def generate_test_report():
    """生成测试报告"""
    print("\n生成测试报告...")

    from datetime import datetime
    import json

    # 收集所有测试结果
    test_dir = Path("test_results")
    if not test_dir.exists():
        print("没有找到测试结果")
        return {"status": "no_results"}

    # 找到最新的测试结果
    test_files = list(test_dir.glob("*.json"))
    if not test_files:
        print("没有测试结果文件")
        return {"status": "no_files"}

    latest_file = max(test_files, key=lambda f: f.stat().st_mtime)

    # 读取结果
    with open(latest_file, 'r', encoding='utf-8') as f:
        test_results = json.load(f)

    # 生成报告
    report = {
        "generated_at": datetime.now().isoformat(),
        "test_file": str(latest_file),
        "summary": {
            "total_questions": test_results.get("total_questions", 0),
            "successful_answers": test_results.get("successful_answers", 0),
            "success_rate": test_results.get("successful_answers", 0) / max(test_results.get("total_questions", 1), 1) * 100
        }
    }

    # 保存报告
    report_dir = Path("reports")
    report_dir.mkdir(exist_ok=True)

    report_file = report_dir / f"test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(report_file, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f"✅ 测试报告已生成: {report_file}")

    # 显示报告摘要
    print("\n📋 报告摘要:")
    print(f"   测试问题总数: {report['summary']['total_questions']}")
    print(f"   成功回答数: {report['summary']['successful_answers']}")
    print(f"   成功率: {report['summary']['success_rate']:.1f}%")

    return report

def print_summary(results: dict):
    """打印测试总结"""
    print("\n" + "="*70)
    print("📋 测试工作流总结")
    print("="*70)

    total_steps = len(results)
    successful_steps = sum(1 for r in results.values() if r["status"].startswith("✅"))

    print(f"总步骤数: {total_steps}")
    print(f"成功步骤: {successful_steps}")
    print(f"成功率: {successful_steps/total_steps*100:.1f}%")

    print("\n详细结果:")
    for step_name, result in results.items():
        status = result["status"]
        print(f"  {step_name}: {status}")

        if "error" in result:
            print(f"    错误: {result['error'][:50]}...")

    print("\n" + "="*70)
    print("🎉 测试工作流完成！")
    print("="*70)

def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="测试工作流")
    parser.add_argument("--quick", action="store_true",
                        help="快速测试（仅交互测试）")
    parser.add_argument("--full", action="store_true", default=True,
                        help="完整测试工作流（默认）")

    args = parser.parse_args()

    if args.quick:
        # 只运行快速测试
        from scripts.chat_test import RealTimeChatTester
        tester = RealTimeChatTester()
        if tester.load_model():
            tester.start_interactive_chat()
    else:
        # 运行完整工作流
        run_complete_test_workflow()

if __name__ == "__main__":
    main()