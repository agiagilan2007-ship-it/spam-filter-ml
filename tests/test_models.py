"""Tests for ML models"""

import pytest
import numpy as np
import sys
sys.path.insert(0, '..')

from src.models import SpamClassifier


class TestSpamClassifier:
    """Test SpamClassifier class"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data"""
        X_train = np.random.rand(100, 50)
        y_train = np.random.randint(0, 2, 100)
        X_test = np.random.rand(20, 50)
        y_test = np.random.randint(0, 2, 20)
        return X_train, X_test, y_train, y_test
    
    def test_naive_bayes_training(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        classifier = SpamClassifier(model_type='naive_bayes')
        classifier.train(X_train, y_train)
        predictions = classifier.predict(X_test)
        assert predictions.shape == y_test.shape
    
    def test_random_forest_training(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        classifier = SpamClassifier(model_type='random_forest')
        classifier.train(X_train, y_train)
        predictions = classifier.predict(X_test)
        assert predictions.shape == y_test.shape
    
    def test_model_evaluation(self, sample_data):
        X_train, X_test, y_train, y_test = sample_data
        classifier = SpamClassifier(model_type='random_forest')
        classifier.train(X_train, y_train)
        metrics = classifier.evaluate(X_test, y_test)
        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
