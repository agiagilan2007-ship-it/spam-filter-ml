"""Tests for text preprocessing"""

import pytest
import sys
sys.path.insert(0, '..')

from src.preprocessor import TextPreprocessor


class TestTextPreprocessor:
    """Test TextPreprocessor class"""
    
    @pytest.fixture
    def preprocessor(self):
        return TextPreprocessor()
    
    def test_lowercase(self, preprocessor):
        text = "HELLO World"
        result = preprocessor.preprocess(text)
        assert result.islower()
    
    def test_punctuation_removal(self, preprocessor):
        text = "Hello! World?"
        result = preprocessor.preprocess(text)
        assert '!' not in result
        assert '?' not in result
    
    def test_url_removal(self, preprocessor):
        text = "Check out https://example.com for more info"
        result = preprocessor.preprocess(text)
        assert 'https' not in result
        assert 'example.com' not in result
    
    def test_email_removal(self, preprocessor):
        text = "Contact me at test@example.com"
        result = preprocessor.preprocess(text)
        assert '@' not in result
        assert 'example.com' not in result
