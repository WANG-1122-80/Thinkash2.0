"""
测试数据提取功能
"""

import pytest
from pathlib import Path
import tempfile
import json
from scripts.extract_data import DataExtractor

class TestDataExtractor:
    """测试数据提取器"""

    def setup_method(self):
        """测试前设置"""
        self.temp_dir = tempfile.mkdtemp()
        self.extractor = DataExtractor(self.temp_dir)

    def test_clean_text(self):
        """测试文本清理"""
        text = "   Hello   World!  \n\n\nTest.  "
        cleaned = self.extractor.clean_text(text)
        assert cleaned == "Hello World! Test."

        # 测试中文文本
        chinese_text = "你好，世界！  这是一段测试文本。"
        cleaned_chinese = self.extractor.clean_text(chinese_text)
        assert "你好，世界！" in cleaned_chinese

    def test_extract_from_txt(self):
        """测试从文本文件提取"""
        # 创建测试文本文件
        test_file = Path(self.temp_dir) / "test.txt"
        test_content = "这是一段测试文本。\n包含多行内容。\n用于测试提取功能。"
        test_file.write_text(test_content, encoding='utf-8')

        result = self.extractor.extract_file(test_file, "test")
        assert result is not None
        assert "测试文本" in result["content"]

    def teardown_method(self):
        """测试后清理"""
        import shutil
        shutil.rmtree(self.temp_dir)