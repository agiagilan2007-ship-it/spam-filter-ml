"""ML models for spam classification"""

from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.optimizers import Adam
import numpy as np
import joblib


class SpamClassifier:
    """Unified interface for spam classification models"""
    
    def __init__(self, model_type: str = 'random_forest', **kwargs):
        """
        Initialize spam classifier
        
        Args:
            model_type: Type of model ('naive_bayes', 'logistic_regression', 'random_forest', 'svm', 'neural_network')
            **kwargs: Additional arguments for the model
        """
        self.model_type = model_type
        self.model = self._create_model(model_type, **kwargs)
    
    def _create_model(self, model_type: str, **kwargs):
        """Create appropriate model based on type"""
        if model_type == 'naive_bayes':
            return MultinomialNB()
        elif model_type == 'logistic_regression':
            return LogisticRegression(max_iter=1000, random_state=42)
        elif model_type == 'random_forest':
            return RandomForestClassifier(
                n_estimators=kwargs.get('n_estimators', 100),
                max_depth=kwargs.get('max_depth', 20),
                random_state=42
            )
        elif model_type == 'svm':
            return SVC(kernel='rbf', probability=True, random_state=42)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
    
    def train(self, X_train, y_train):
        """Train the model"""
        self.model.fit(X_train, y_train)
    
    def predict(self, X):
        """Make predictions"""
        return self.model.predict(X)
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        if hasattr(self.model, 'predict_proba'):
            return self.model.predict_proba(X)
        else:
            raise ValueError("Model does not support probability predictions")
    
    def evaluate(self, X_test, y_test):
        """Evaluate model performance"""
        predictions = self.predict(X_test)
        
        metrics = {
            'accuracy': accuracy_score(y_test, predictions),
            'precision': precision_score(y_test, predictions),
            'recall': recall_score(y_test, predictions),
            'f1_score': f1_score(y_test, predictions),
        }
        
        try:
            proba = self.predict_proba(X_test)[:, 1]
            metrics['roc_auc'] = roc_auc_score(y_test, proba)
        except:
            pass
        
        return metrics
    
    def save(self, filepath: str):
        """Save model to file"""
        joblib.dump(self.model, filepath)
    
    def load(self, filepath: str):
        """Load model from file"""
        self.model = joblib.load(filepath)


class NeuralNetworkClassifier:
    """Neural network classifier for spam detection"""
    
    def __init__(self, input_dim: int, hidden_units: list = None):
        """
        Initialize neural network
        
        Args:
            input_dim: Input dimension (number of features)
            hidden_units: List of hidden layer units
        """
        if hidden_units is None:
            hidden_units = [128, 64]
        
        self.model = self._build_model(input_dim, hidden_units)
    
    def _build_model(self, input_dim: int, hidden_units: list):
        """Build neural network architecture"""
        model = Sequential()
        model.add(Dense(hidden_units[0], activation='relu', input_dim=input_dim))
        model.add(Dropout(0.3))
        
        for units in hidden_units[1:]:
            model.add(Dense(units, activation='relu'))
            model.add(Dropout(0.3))
        
        model.add(Dense(1, activation='sigmoid'))
        
        model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        
        return model
    
    def train(self, X_train, y_train, epochs: int = 50, batch_size: int = 32, validation_split: float = 0.2):
        """Train the neural network"""
        self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            verbose=1
        )
    
    def predict(self, X):
        """Make predictions"""
        predictions = self.model.predict(X)
        return (predictions > 0.5).astype(int).flatten()
    
    def predict_proba(self, X):
        """Get prediction probabilities"""
        predictions = self.model.predict(X)
        return np.column_stack([1 - predictions, predictions])
