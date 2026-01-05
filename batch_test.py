# batch_test.py
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量测试脚本 - 使用测试数据集评估模型
"""

import sys
from pathlib import Path
import json
import time
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from scripts.chat_test import RealTimeChatTester

def create_test_dataset():
    """创建测试数据集"""
    test_questions = [
        {
            "id": 1,
            "question": "我是一名高三学生，最近学习压力很大，总是失眠怎么办？",
            "category": "学习压力",
            "difficulty": "中等"
        },
        {
            "id": 2,
            "question": "孩子最近不愿意上学，说在学校没有朋友，我该怎么帮助他？",
            "category": "社交困难",
            "difficulty": "中等"
        },
        {
            "id": 3,
            "question": "我考试前总是很紧张，手心出汗，怎么缓解考试焦虑？",
            "category": "考试焦虑",
            "difficulty": "简单"
        },
        {
            "id": 4,
            "question": "父母总是拿我和别人比较，让我感觉很自卑，怎么办？",
            "category": "家庭关系",
            "difficulty": "中等"
        },
        {
            "id": 5,
            "question": "我暗恋一个同学，但不知道该怎么表达，很困扰。",
            "category": "情感问题",
            "difficulty": "简单"
        },
        {
            "id": 6,
            "question": "最近情绪很低落，对什么都提不起兴趣，我是不是抑郁了？",
            "category": "情绪问题",
            "difficulty": "困难"
        },
        {
            "id": 7,
            "question": "如何帮助一个社交恐惧的同学？",
            "category": "社交技巧",
            "difficulty": "中等"
        },
        {
            "id": 8,
            "question": "我玩手机游戏上瘾了，怎么才能控制自己？",
            "category": "成瘾问题",
            "difficulty": "中等"
        },
        {
            "id": 9,
            "question": "高考没考好，我该复读还是上专科？",
            "category": "生涯规划",
            "difficulty": "困难"
        },
        {
            "id": 10,
            "question": "和好朋友吵架了，该怎么和好？",
            "category": "人际关系",
            "difficulty": "简单"
        }
    ]

    # 保存测试数据集
    test_dir = Path("test_data")
    test_dir.mkdir(exist_ok=True)

    test_file = test_dir / "test_questions.json"
    with open(test_file, 'w', encoding='utf-8') as f:
        json.dump(test_questions, f, ensure_ascii=False, indent=2)

    print(f"✅ 创建测试数据集: {test_file}")
    return test_questions

def run_batch_test(model_path: str = "./models/psych_counselor"):
    """运行批量测试"""
    print("="*70)
    print("批量测试 - 模型性能评估")
    print("="*70)

    # 创建或加载测试数据集
    test_file = Path("test_data/test_questions.json")
    if not test_file.exists():
        print("📝 创建测试数据集...")
        test_questions = create_test_dataset()
    else:
        with open(test_file, 'r', encoding='utf-8') as f:
            test_questions = json.load(f)
        print(f"📝 加载测试数据集: {len(test_questions)} 个问题")

    # 创建测试器
    tester = RealTimeChatTester(model_path)

    # 加载模型
    print("\n📥 加载模型中...")
    if not tester.load_model():
        print("❌ 模型加载失败")
        return

    print("\n🧪 开始批量测试...")
    print("-"*70)

    results = []

    for item in tqdm(test_questions, desc="测试进度"):
        question = item["question"]
        category = item["category"]

        # 清空历史，每个问题独立测试
        tester.chat_history = []

        # 生成回复
        start_time = time.time()
        result = tester.generate_response(question)
        end_time = time.time()

        # 收集结果
        test_result = {
            "id": item["id"],
            "question": question,
            "category": category,
            "difficulty": item["difficulty"],
            "response": result["response"],
            "time_cost": result["time_cost"],
            "tokens_generated": result.get("tokens_generated", 0),
            "success": result["success"]
        }

        results.append(test_result)

        # 显示进度
        tqdm.write(f"Q{item['id']}: {question[:30]}...")
        if result["success"]:
            tqdm.write(f"   耗时: {result['time_cost']:.2f}s, Token数: {result.get('tokens_generated', 0)}")

    # 分析结果
    analyze_results(results)

    # 保存详细结果
    save_detailed_results(results)

def analyze_results(results: list):
    """分析测试结果"""
    print("\n" + "="*70)
    print("📊 测试结果分析")
    print("="*70)

    total_questions = len(results)
    successful_tests = sum(1 for r in results if r["success"])

    print(f"测试问题总数: {total_questions}")
    print(f"成功回答数: {successful_tests} ({successful_tests/total_questions*100:.1f}%)")

    if successful_tests == 0:
        print("❌ 所有测试都失败了")
        return

    # 计算平均指标
    avg_time = sum(r["time_cost"] for r in results if r["success"]) / successful_tests
    avg_tokens = sum(r["tokens_generated"] for r in results if r["success"]) / successful_tests

    print(f"平均响应时间: {avg_time:.2f}秒")
    print(f"平均生成token数: {avg_tokens:.0f}")

    # 按类别分析
    categories = {}
    for r in results:
        if r["success"]:
            cat = r["category"]
            if cat not in categories:
                categories[cat] = {"count": 0, "total_time": 0}
            categories[cat]["count"] += 1
            categories[cat]["total_time"] += r["time_cost"]

    print("\n📈 按类别分析:")
    for cat, stats in categories.items():
        avg_cat_time = stats["total_time"] / stats["count"]
        print(f"  {cat}: {stats['count']}个问题, 平均{avg_cat_time:.2f}秒")

    # 按难度分析
    difficulties = {}
    for r in results:
        if r["success"]:
            diff = r["difficulty"]
            if diff not in difficulties:
                difficulties[diff] = {"count": 0, "total_time": 0}
            difficulties[diff]["count"] += 1
            difficulties[diff]["total_time"] += r["time_cost"]

    print("\n📈 按难度分析:")
    for diff, stats in difficulties.items():
        avg_diff_time = stats["total_time"] / stats["count"]
        print(f"  {diff}: {stats['count']}个问题, 平均{avg_diff_time:.2f}秒")

def save_detailed_results(results: list):
    """保存详细测试结果"""
    import json
    from datetime import datetime

    # 创建结果目录
    results_dir = Path("test_results")
    results_dir.mkdir(exist_ok=True)

    # 生成文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"batch_test_{timestamp}.json"
    filepath = results_dir / filename

    # 准备数据
    summary = {
        "test_time": timestamp,
        "total_questions": len(results),
        "successful_answers": sum(1 for r in results if r["success"]),
        "avg_response_time": sum(r["time_cost"] for r in results if r["success"]) / max(1, sum(1 for r in results if r["success"])),
        "detailed_results": results
    }

    # 保存JSON
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 详细结果已保存到: {filepath}")

    # 同时保存为易读的HTML报告
    save_html_report(results, timestamp)

def save_html_report(results: list, timestamp: str):
    """保存HTML格式的报告"""
    html_dir = Path("test_reports")
    html_dir.mkdir(exist_ok=True)

    html_file = html_dir / f"test_report_{timestamp}.html"

    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <title>模型测试报告 - {timestamp}</title>
        <style>
            body {{ font-family: Arial, sans-serif; margin: 40px; }}
            .header {{ background: #2c3e50; color: white; padding: 20px; border-radius: 5px; }}
            .summary {{ background: #ecf0f1; padding: 20px; border-radius: 5px; margin: 20px 0; }}
            .question {{ background: white; padding: 15px; margin: 10px 0; border-left: 4px solid #3498db; }}
            .response {{ background: #f9f9f9; padding: 15px; margin: 5px 0 15px 0; border-left: 4px solid #2ecc71; }}
            .stats {{ background: #34495e; color: white; padding: 15px; border-radius: 5px; }}
            .success {{ color: #27ae60; }}
            .error {{ color: #e74c3c; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>🧠 青少年心理辅导AI模型测试报告</h1>
            <p>测试时间: {timestamp} | 总问题数: {len(results)}</p>
        </div>
        
        <div class="summary">
            <h2>📊 测试概要</h2>
            <p>成功回答: {sum(1 for r in results if r['success'])} / {len(results)}</p>
    """

    if any(r["success"] for r in results):
        avg_time = sum(r["time_cost"] for r in results if r["success"]) / sum(1 for r in results if r["success"])
        html_content += f"<p>平均响应时间: {avg_time:.2f}秒</p>"

    html_content += """
        </div>
    """

    for i, result in enumerate(results):
        status_class = "success" if result["success"] else "error"
        status_text = "✅ 成功" if result["success"] else "❌ 失败"

        html_content += f"""
        <div class="question">
            <h3>问题 #{i+1} <span class="{status_class}">({status_text})</span></h3>
            <p><strong>类别:</strong> {result['category']} | <strong>难度:</strong> {result['difficulty']}</p>
            <p><strong>问题:</strong> {result['question']}</p>
            <div class="response">
                <p><strong>回答:</strong> {result['response']}</p>
                <p><strong>耗时:</strong> {result['time_cost']:.2f}秒 | <strong>Token数:</strong> {result.get('tokens_generated', 0)}</p>
            </div>
        </div>
        """

    html_content += """
        <div class="stats">
            <h2>📈 性能统计</h2>
            <p>生成时间: """ + timestamp + """</p>
            <p>测试完成！</p>
        </div>
    </body>
    </html>
    """

    with open(html_file, 'w', encoding='utf-8') as f:
        f.write(html_content)

    print(f"✅ HTML报告已保存到: {html_file}")

def main():
    import argparse

    parser = argparse.ArgumentParser(description="批量测试模型")
    parser.add_argument("--model", type=str, default="./models/psych_counselor",
                        help="模型路径")
    parser.add_argument("--create_test", action="store_true",
                        help="创建测试数据集")

    args = parser.parse_args()

    if args.create_test:
        create_test_dataset()
    else:
        run_batch_test(args.model)

if __name__ == "__main__":
    main()