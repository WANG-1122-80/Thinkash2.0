"""
测试数据预处理功能
"""

import pytest
import json
from scripts.preprocess_data import DataPreprocessor

class TestDataPreprocessor:
    """测试数据预处理器"""

    def setup_method(self):
        self.preprocessor = DataPreprocessor()

    def test_clean_content(self):
        """测试内容清理"""
        content = """
        文件路径：C:\\test\\file.docx
        日期：2023-12-31
        
        这是一段测试内容。
        
        包含多个空行。
        """

        cleaned = self.preprocessor.clean_content(content)
        assert "文件路径" not in cleaned
        assert "C:\\test\\file.docx" not in cleaned
        assert "2023-12-31" not in cleaned
        assert "    " not in cleaned  # 不应该有多个空格

    def test_categorize_content(self):
        """测试内容分类"""
        content = "学生考试焦虑问题分析与辅导"
        result = self.preprocessor.categorize_content(
            content, "case_studies", "test.doc"
        )

        assert result["title"] == "学生考试焦虑问题分析与辅导"
        assert result["content_type"] == "exam_related"