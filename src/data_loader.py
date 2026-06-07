"""Data loading module for spam filter ML project"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from typing import Tuple


class DataLoader:
    """Load and prepare data for ML models"""
    
    def __init__(self, test_size: float = 0.2, random_state: int = 42):
        """
        Initialize DataLoader
        
        Args:
            test_size: Proportion of data to use for testing
            random_state: Random seed for reproducibility
        """
        self.test_size = test_size
        self.random_state = random_state
    
    def load_data(self, filepath: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Load and split data into train/test sets
        
        Args:
            filepath: Path to CSV file containing email data
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        df = pd.read_csv(filepath)
        
        # Assuming columns: 'text' and 'label' (0=ham, 1=spam)
        X = df['text'].values
        y = df['label'].values
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=y
        )
        
        return X_train, X_test, y_train, y_test
    
    def load_raw_data(self, filepath: str) -> pd.DataFrame:
        """
        Load raw data without splitting
        
        Args:
            filepath: Path to CSV file
            
        Returns:
            DataFrame with raw data
        """
        return pd.read_csv(filepath)
