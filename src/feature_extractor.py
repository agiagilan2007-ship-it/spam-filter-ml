"""Feature extraction module"""

from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import StandardScaler
import numpy as np
from typing import Union


class FeatureExtractor:
    """Extract features from text data"""
    
    def __init__(self, method: str = 'tfidf', max_features: int = 5000, ngram_range: tuple = (1, 2)):
        """
        Initialize feature extractor
        
        Args:
            method: Feature extraction method ('tfidf' or 'count')
            max_features: Maximum number of features to extract
            ngram_range: Range of n-grams to consider
        """
        self.method = method
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer = None
    
    def fit(self, texts):
        """
        Fit the vectorizer on texts
        
        Args:
            texts: List of text samples
            
        Returns:
            self
        """
        if self.method == 'tfidf':
            self.vectorizer = TfidfVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=2,
                max_df=0.8
            )
        else:
            self.vectorizer = CountVectorizer(
                max_features=self.max_features,
                ngram_range=self.ngram_range,
                min_df=2,
                max_df=0.8
            )
        
        self.vectorizer.fit(texts)
        return self
    
    def transform(self, texts):
        """
        Transform texts to feature vectors
        
        Args:
            texts: List of text samples
            
        Returns:
            Feature matrix
        """
        if self.vectorizer is None:
            raise ValueError("Vectorizer not fitted. Call fit() first.")
        
        return self.vectorizer.transform(texts)
    
    def fit_transform(self, texts):
        """
        Fit and transform in one step
        
        Args:
            texts: List of text samples
            
        Returns:
            Feature matrix
        """
        self.fit(texts)
        return self.transform(texts)
