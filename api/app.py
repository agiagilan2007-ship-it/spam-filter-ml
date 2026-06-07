"""Flask application for spam filter API"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import sys
sys.path.insert(0, '..')

from src.preprocessor import TextPreprocessor
from src.feature_extractor import FeatureExtractor
from src.models import SpamClassifier
import yaml

app = Flask(__name__)
CORS(app)

# Load config
with open('../config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# Initialize components
preprocessor = TextPreprocessor(
    lowercase=config['preprocessing']['lowercase'],
    remove_punctuation=config['preprocessing']['remove_punctuation'],
    remove_stopwords=config['preprocessing']['remove_stopwords'],
    lemmatization=config['preprocessing']['lemmatization']
)

feature_extractor = FeatureExtractor(
    method=config['feature_extraction']['method'],
    max_features=config['feature_extraction']['max_features']
)

classifier = SpamClassifier(model_type=config['model']['type'])


@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint"""
    return jsonify({'status': 'healthy'})


@app.route('/predict', methods=['POST'])
def predict():
    """
    Predict if a message is spam
    
    Expected JSON: {"text": "message content"}
    """
    try:
        data = request.get_json()
        
        if not data or 'text' not in data:
            return jsonify({'error': 'Missing "text" field'}), 400
        
        text = data['text']
        
        # Preprocess
        preprocessed = preprocessor.preprocess(text)
        
        # Extract features
        features = feature_extractor.transform([preprocessed])
        
        # Predict
        prediction = classifier.predict(features)[0]
        
        try:
            probabilities = classifier.predict_proba(features)[0]
            ham_prob = float(probabilities[0])
            spam_prob = float(probabilities[1])
        except:
            ham_prob = 1.0 - float(prediction)
            spam_prob = float(prediction)
        
        return jsonify({
            'prediction': int(prediction),
            'label': 'spam' if prediction == 1 else 'ham',
            'confidence': max(ham_prob, spam_prob),
            'probabilities': {
                'ham': ham_prob,
                'spam': spam_prob
            }
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


@app.route('/batch_predict', methods=['POST'])
def batch_predict():
    """
    Predict for multiple messages
    
    Expected JSON: {"texts": ["message1", "message2", ...]}
    """
    try:
        data = request.get_json()
        
        if not data or 'texts' not in data:
            return jsonify({'error': 'Missing "texts" field'}), 400
        
        texts = data['texts']
        
        if not isinstance(texts, list):
            return jsonify({'error': '"texts" must be a list'}), 400
        
        # Preprocess all texts
        preprocessed = [preprocessor.preprocess(text) for text in texts]
        
        # Extract features
        features = feature_extractor.transform(preprocessed)
        
        # Predict
        predictions = classifier.predict(features)
        
        results = []
        try:
            probabilities = classifier.predict_proba(features)
            for pred, probs in zip(predictions, probabilities):
                results.append({
                    'prediction': int(pred),
                    'label': 'spam' if pred == 1 else 'ham',
                    'confidence': float(max(probs)),
                    'probabilities': {'ham': float(probs[0]), 'spam': float(probs[1])}
                })
        except:
            for pred in predictions:
                results.append({
                    'prediction': int(pred),
                    'label': 'spam' if pred == 1 else 'ham'
                })
        
        return jsonify({'results': results})
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    host = config['api'].get('host', '0.0.0.0')
    port = config['api'].get('port', 5000)
    debug = config['api'].get('debug', False)
    
    app.run(host=host, port=port, debug=debug)
