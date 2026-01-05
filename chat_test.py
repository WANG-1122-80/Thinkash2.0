#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
实时对话测试脚本 - 检验模型训练效果
"""

import sys
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import logging
import time
import json
from typing import List, Dict, Any
import os

# 添加项目根目录到Python路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.utils import ensure_directory

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class RealTimeChatTester:
    """实时对话测试器"""

    def __init__(self, model_path: str = "./models/psych_counselor"):
        self.model_path = Path(model_path)
        self.model = None
        self.tokenizer = None
        self.chat_history = []
        self.session_id = f"session_{int(time.time())}"

        # 系统提示词
        self.system_prompt = """你是一名专业的青少年心理咨询师，具有丰富的实践经验。
请以温暖、共情、专业的态度回答来访者的问题。

你的回答应该：
1. 体现理解和共情
2. 提供专业建议
3. 给出具体可行的步骤
4. 保持积极和鼓励的态度
5. 必要时建议寻求专业帮助

请用中文回答，保持对话的自然和流畅。"""

    def load_model(self):
        """加载训练好的模型"""
        if not self.model_path.exists():
            logger.error(f"模型路径不存在: {self.model_path}")

            # 尝试查找其他可能的模型路径
            possible_paths = [
                self.model_path,
                Path("./models/psych_counselor_v1"),
                Path("./models/psych_counselor"),
                Path("models"),
            ]

            for path in possible_paths:
                if path.exists():
                    logger.info(f"找到模型路径: {path}")
                    self.model_path = path
                    break
            else:
                logger.error("没有找到训练好的模型")
                logger.info("请先运行训练脚本: python scripts/train_model.py")
                return False

        try:
            logger.info(f"加载模型: {self.model_path}")

            # 加载tokenizer
            self.tokenizer = AutoTokenizer.from_pretrained(
                str(self.model_path),
                trust_remote_code=True
            )

            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            # 加载模型
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"使用设备: {device}")

            self.model = AutoModelForCausalLM.from_pretrained(
                str(self.model_path),
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
                trust_remote_code=True
            )

            # 设置为评估模式
            self.model.eval()

            logger.info("✅ 模型加载成功!")

            # 显示模型信息
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            logger.info(f"模型参数: 总计 {total_params:,}, 可训练 {trainable_params:,}")

            return True

        except Exception as e:
            logger.error(f"❌ 加载模型失败: {e}")
            logger.info("\n如果这是第一次运行，请先训练模型:")
            logger.info("1. 确保有训练数据")
            logger.info("2. 运行: python scripts/train_model.py")
            return False

    def build_prompt(self, user_input: str) -> str:
        """构建完整的提示词"""
        # 添加系统提示
        prompt = f"<|system|>\n{self.system_prompt}</s>\n"

        # 添加历史对话（最近的5轮）
        for msg in self.chat_history[-10:]:  # 保留最近10条消息
            role = msg["role"]
            content = msg["content"]
            if role == "user":
                prompt += f"<|user|>\n{content}</s>\n"
            elif role == "assistant":
                prompt += f"<|assistant|>\n{content}</s>\n"

        # 添加当前用户输入
        prompt += f"<|user|>\n{user_input}</s>\n<|assistant|>\n"

        return prompt

    def generate_response(self,
                          user_input: str,
                          max_new_tokens: int = 500,
                          temperature: float = 0.7,
                          top_p: float = 0.9,
                          repetition_penalty: float = 1.1) -> Dict[str, Any]:
        """生成回复"""
        if not self.model or not self.tokenizer:
            return {
                "response": "模型未加载，请先加载模型。",
                "time_cost": 0,
                "tokens_generated": 0
            }

        start_time = time.time()

        try:
            # 构建提示词
            prompt = self.build_prompt(user_input)

            # Tokenize输入
            inputs = self.tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=2048  # 增加最大长度
            )

            # 移动到正确的设备
            if torch.cuda.is_available():
                inputs = {k: v.to("cuda") for k, v in inputs.items()}

            # 生成回复
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.pad_token_id,
                    eos_token_id=self.tokenizer.eos_token_id,
                    repetition_penalty=repetition_penalty,
                    no_repeat_ngram_size=3
                )

            # 解码回复
            response_ids = outputs[0][inputs['input_ids'].shape[1]:]
            response = self.tokenizer.decode(
                response_ids,
                skip_special_tokens=True
            ).strip()

            # 清理回复
            response = self._clean_response(response)

            time_cost = time.time() - start_time
            tokens_generated = len(response_ids)

            # 更新聊天历史
            self.chat_history.append({
                "role": "user",
                "content": user_input,
                "timestamp": time.time()
            })
            self.chat_history.append({
                "role": "assistant",
                "content": response,
                "timestamp": time.time(),
                "generation_info": {
                    "time_cost": time_cost,
                    "tokens_generated": tokens_generated,
                    "temperature": temperature
                }
            })

            return {
                "response": response,
                "time_cost": time_cost,
                "tokens_generated": tokens_generated,
                "success": True
            }

        except Exception as e:
            logger.error(f"生成回复失败: {e}")
            return {
                "response": f"生成回复时出错: {str(e)[:100]}",
                "time_cost": time.time() - start_time,
                "tokens_generated": 0,
                "success": False
            }

    def _clean_response(self, response: str) -> str:
        """清理回复文本"""
        # 移除可能的多余标记
        stop_phrases = [
            "<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>",
            "用户:", "助手:", "系统:", "\n用户", "\n助手", "\n系统"
        ]

        for phrase in stop_phrases:
            if phrase in response:
                response = response.split(phrase)[0]

        # 移除首尾空白
        response = response.strip()

        return response

    def start_interactive_chat(self):
        """启动交互式对话"""
        print("\n" + "="*70)
        print("🧠 青少年心理辅导AI - 实时对话测试系统")
        print("="*70)
        print("💡 系统提示: " + self.system_prompt[:80] + "...")
        print("-"*70)
        print("📝 可用命令:")
        print("  • /help 或 /h    - 显示帮助")
        print("  • /clear 或 /c   - 清空对话历史")
        print("  • /history 或 /his - 查看对话历史")
        print("  • /save 或 /s    - 保存当前对话")
        print("  • /stats 或 /st  - 显示统计信息")
        print("  • /exit 或 /quit - 退出")
        print("  • /setting 或 /set - 调整生成参数")
        print("="*70 + "\n")

        # 初始化聊天历史
        self.chat_history = []

        conversation_count = 0

        while True:
            try:
                # 获取用户输入
                user_input = input("\n👤 你: ").strip()

                if not user_input:
                    continue

                # 处理命令
                if user_input.startswith('/'):
                    self._handle_command(user_input)
                    continue

                # 生成回复
                print("🤖 AI: 思考中...", end="", flush=True)

                result = self.generate_response(user_input)

                # 清除"思考中..."提示
                print("\r" + " " * 30 + "\r", end="")

                # 显示回复
                if result["success"]:
                    print(f"🤖 AI ({result['time_cost']:.2f}s):")
                    print(f"   {result['response']}")

                    # 每5轮对话后显示统计
                    conversation_count += 1
                    if conversation_count % 5 == 0:
                        print(f"\n📊 已进行 {conversation_count} 轮对话")
                else:
                    print(f"❌ 错误: {result['response']}")

            except KeyboardInterrupt:
                print("\n\n⚠ 对话被中断")
                save = input("是否保存当前对话？(y/n): ")
                if save.lower() == 'y':
                    self.save_chat_history()
                break
            except Exception as e:
                print(f"\n❌ 发生错误: {e}")

    def _handle_command(self, command: str):
        """处理命令"""
        cmd = command.lower().strip()

        if cmd in ['/help', '/h']:
            self._show_help()
        elif cmd in ['/clear', '/c']:
            self.chat_history = []
            print("✅ 对话历史已清空")
        elif cmd in ['/history', '/his']:
            self._show_history()
        elif cmd in ['/save', '/s']:
            self.save_chat_history()
        elif cmd in ['/stats', '/st']:
            self._show_stats()
        elif cmd in ['/setting', '/set']:
            self._adjust_settings()
        elif cmd in ['/exit', '/quit']:
            print("👋 再见！")
            raise SystemExit
        else:
            print(f"❌ 未知命令: {command}")
            self._show_help()

    def _show_help(self):
        """显示帮助信息"""
        print("\n📋 命令帮助:")
        print("  /help, /h      - 显示此帮助")
        print("  /clear, /c     - 清空对话历史")
        print("  /history, /his - 查看对话历史")
        print("  /save, /s      - 保存当前对话")
        print("  /stats, /st    - 显示统计信息")
        print("  /setting, /set - 调整生成参数")
        print("  /exit, /quit   - 退出程序")

    def _show_history(self):
        """显示对话历史"""
        if not self.chat_history:
            print("📭 对话历史为空")
            return

        print("\n📜 对话历史:")
        print("-"*60)

        for i, msg in enumerate(self.chat_history):
            role_icon = "👤" if msg["role"] == "user" else "🤖"
            role_name = "你" if msg["role"] == "user" else "AI"

            # 格式化时间
            if "timestamp" in msg:
                from datetime import datetime
                time_str = datetime.fromtimestamp(msg["timestamp"]).strftime("%H:%M:%S")
            else:
                time_str = ""

            # 显示消息
            content = msg["content"]
            if len(content) > 80:
                content = content[:77] + "..."

            print(f"{i+1:2d}. {role_icon} {role_name} ({time_str}): {content}")

        print("-"*60)

    def _show_stats(self):
        """显示统计信息"""
        if not self.chat_history:
            print("📭 没有对话数据")
            return

        total_turns = len([m for m in self.chat_history if m["role"] == "user"])
        total_tokens = sum(
            m.get("generation_info", {}).get("tokens_generated", 0)
            for m in self.chat_history if m["role"] == "assistant"
        )
        total_time = sum(
            m.get("generation_info", {}).get("time_cost", 0)
            for m in self.chat_history if m["role"] == "assistant"
        )

        print("\n📊 对话统计:")
        print(f"  对话轮数: {total_turns}")
        print(f"  生成总token数: {total_tokens}")
        print(f"  总生成时间: {total_time:.2f}秒")
        print(f"  平均响应时间: {total_time/max(total_turns, 1):.2f}秒/轮")

        # 显示最近5次生成时间
        recent_gens = [
            m.get("generation_info", {}).get("time_cost", 0)
            for m in self.chat_history[-10:] if m["role"] == "assistant"
        ][-5:]

        if recent_gens:
            print(f"  最近5次生成时间: {', '.join(f'{t:.2f}s' for t in recent_gens)}")

    def _adjust_settings(self):
        """调整生成参数"""
        # 这里可以扩展为动态调整参数
        print("\n⚙ 当前生成参数:")
        print("  • temperature: 0.7")
        print("  • top_p: 0.9")
        print("  • max_tokens: 500")
        print("\n（参数调整功能开发中...）")

    def save_chat_history(self, filename: str = None):
        """保存聊天历史"""
        if not self.chat_history:
            print("📭 没有对话历史可保存")
            return

        # 创建保存目录
        save_dir = Path("chat_logs")
        save_dir.mkdir(exist_ok=True)

        # 生成文件名
        if not filename:
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            filename = f"chat_{self.session_id}_{timestamp}.json"

        save_path = save_dir / filename

        # 准备保存数据
        save_data = {
            "session_id": self.session_id,
            "start_time": self.chat_history[0]["timestamp"] if self.chat_history else time.time(),
            "end_time": time.time(),
            "system_prompt": self.system_prompt,
            "chat_history": self.chat_history,
            "summary": {
                "total_turns": len([m for m in self.chat_history if m["role"] == "user"]),
                "total_tokens": sum(
                    m.get("generation_info", {}).get("tokens_generated", 0)
                    for m in self.chat_history if m["role"] == "assistant"
                )
            }
        }

        # 保存为JSON
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(save_data, f, ensure_ascii=False, indent=2)

        print(f"✅ 对话已保存到: {save_path}")

        # 同时保存为易读的文本格式
        txt_path = save_path.with_suffix('.txt')
        with open(txt_path, 'w', encoding='utf-8') as f:
            f.write(f"对话记录 - {filename}\n")
            f.write("="*60 + "\n\n")

            for msg in self.chat_history:
                if msg["role"] == "system":
                    continue

                role = "用户" if msg["role"] == "user" else "AI助手"
                timestamp = msg.get("timestamp", "")
                if timestamp:
                    from datetime import datetime
                    time_str = datetime.fromtimestamp(timestamp).strftime("%H:%M:%S")
                    f.write(f"[{time_str}] {role}:\n")
                else:
                    f.write(f"{role}:\n")

                f.write(f"{msg['content']}\n")
                f.write("-"*40 + "\n")

        print(f"✅ 文本格式已保存到: {txt_path}")

    def test_with_sample_questions(self):
        """用样本问题测试模型"""
        sample_questions = [
            "我是一名高三学生，最近学习压力很大，总是失眠怎么办？",
            "孩子最近不愿意上学，说在学校没有朋友，我该怎么帮助他？",
            "我考试前总是很紧张，手心出汗，怎么缓解考试焦虑？",
            "父母总是拿我和别人比较，让我感觉很自卑，怎么办？",
            "我暗恋一个同学，但不知道该怎么表达，很困扰。",
            "最近情绪很低落，对什么都提不起兴趣，我是不是抑郁了？",
            "如何帮助一个社交恐惧的同学？",
            "我玩手机游戏上瘾了，怎么才能控制自己？",
            "高考没考好，我该复读还是上专科？",
            "和好朋友吵架了，该怎么和好？"
        ]

        print("\n" + "="*70)
        print("🧪 模型测试 - 样本问题评估")
        print("="*70)

        results = []

        for i, question in enumerate(sample_questions, 1):
            print(f"\n[{i}/{len(sample_questions)}] 问题: {question}")

            # 清空历史，每个问题独立
            original_history = self.chat_history.copy()
            self.chat_history = []

            # 生成回复
            start_time = time.time()
            result = self.generate_response(question)
            time_cost = time.time() - start_time

            # 恢复历史
            self.chat_history = original_history

            # 评估回复质量
            quality_score = self._evaluate_response(question, result["response"])

            results.append({
                "question": question,
                "response": result["response"],
                "time_cost": time_cost,
                "tokens_generated": result.get("tokens_generated", 0),
                "quality_score": quality_score
            })

            print(f"   响应时间: {time_cost:.2f}s")
            print(f"   生成token数: {result.get('tokens_generated', 0)}")
            print(f"   质量评分: {quality_score}/10")
            print(f"   回复预览: {result['response'][:100]}...")

        # 保存测试结果
        self._save_test_results(results)

        # 显示统计
        self._show_test_statistics(results)

    def _evaluate_response(self, question: str, response: str) -> float:
        """简单评估回复质量"""
        score = 5.0  # 基础分

        # 检查回复长度
        if len(response) < 50:
            score -= 2
        elif len(response) > 300:
            score += 1

        # 检查是否包含关键词
        counseling_keywords = ['建议', '可以', '尝试', '帮助', '理解', '支持', '方法']
        keyword_count = sum(1 for kw in counseling_keywords if kw in response)
        score += min(keyword_count * 0.5, 2)

        # 检查是否回答了问题
        if any(q_word in response for q_word in question[:10]):
            score += 1

        # 限制在0-10分之间
        return max(0, min(10, score))

    def _save_test_results(self, results: List[Dict]):
        """保存测试结果"""
        save_dir = Path("test_results")
        save_dir.mkdir(exist_ok=True)

        timestamp = time.strftime("%Y%m%d_%H%M%S")
        filename = f"model_test_{timestamp}.json"
        save_path = save_dir / filename

        test_summary = {
            "test_time": timestamp,
            "model_path": str(self.model_path),
            "total_questions": len(results),
            "avg_time_cost": sum(r["time_cost"] for r in results) / len(results),
            "avg_quality_score": sum(r["quality_score"] for r in results) / len(results),
            "detailed_results": results
        }

        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(test_summary, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 测试结果已保存到: {save_path}")

    def _show_test_statistics(self, results: List[Dict]):
        """显示测试统计"""
        avg_time = sum(r["time_cost"] for r in results) / len(results)
        avg_score = sum(r["quality_score"] for r in results) / len(results)
        avg_tokens = sum(r["tokens_generated"] for r in results) / len(results)

        print("\n" + "="*70)
        print("📈 测试统计")
        print("="*70)
        print(f"   测试问题数: {len(results)}")
        print(f"   平均响应时间: {avg_time:.2f}秒")
        print(f"   平均生成token数: {avg_tokens:.0f}")
        print(f"   平均质量评分: {avg_score:.2f}/10")

        # 质量分布
        score_distribution = {i: 0 for i in range(11)}
        for r in results:
            score = int(round(r["quality_score"]))
            score_distribution[score] = score_distribution.get(score, 0) + 1

        print(f"   质量分布:")
        for score, count in sorted(score_distribution.items()):
            if count > 0:
                bar = "█" * (count * 20 // len(results))
                print(f"     {score:2d}分: {bar} ({count}个)")

        print("="*70)

def main():
    """主函数"""
    import argparse

    parser = argparse.ArgumentParser(description="实时对话测试系统")
    parser.add_argument("--model_path", type=str,
                        default="./models/psych_counselor",
                        help="模型路径")
    parser.add_argument("--test_mode", action="store_true",
                        help="运行测试模式（使用样本问题）")
    parser.add_argument("--interactive", action="store_true", default=True,
                        help="运行交互模式（默认）")
    parser.add_argument("--load_chat", type=str,
                        help="加载之前的对话记录")

    args = parser.parse_args()

    print("🚀 启动实时对话测试系统...")

    # 创建测试器
    tester = RealTimeChatTester(args.model_path)

    # 加载模型
    if not tester.load_model():
        print("❌ 模型加载失败，退出程序")
        sys.exit(1)

    # 运行测试模式
    if args.test_mode:
        tester.test_with_sample_questions()

    # 运行交互模式
    if args.interactive:
        tester.start_interactive_chat()

if __name__ == "__main__":
    main()