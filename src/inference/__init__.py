"""
Inference Module for Resume Classification
"""

import os
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from .preprocessing import ResumePreprocessor


class ResumeClassifier:
    """
    Inference class for Resume Classification.
    
    Provides easy-to-use interface for making predictions
    on new resume texts.
    """
    
    def __init__(self,
                 model: nn.Module,
                 preprocessor: ResumePreprocessor,
                 device: torch.device = None):
        """
        Initialize the classifier.
        
        Args:
            model: Trained PyTorch model
            preprocessor: ResumePreprocessor instance
            device: Inference device
        """
        self.model = model
        self.preprocessor = preprocessor
        self.device = device or torch.device('cpu')
        
        # Move model to device and set to eval mode
        self.model.to(self.device)
        self.model.eval()
        
    @classmethod
    def load_from_checkpoint(cls,
                             checkpoint_path: str,
                             preprocessor_path: str,
                             model_class: type,
                             model_kwargs: Dict,
                             device: torch.device = None) -> 'ResumeClassifier':
        """
        Load classifier from checkpoint.
        
        Args:
            checkpoint_path: Path to model checkpoint
            preprocessor_path: Path to preprocessor pickle file
            model_class: Model class to instantiate
            model_kwargs: Keyword arguments for model
            device: Inference device
            
        Returns:
            ResumeClassifier instance
        """
        # Load preprocessor
        preprocessor = ResumePreprocessor()
        preprocessor.load_vocabulary(preprocessor_path)
        
        # Create model
        model = model_class(**model_kwargs)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        return cls(model, preprocessor, device)
    
    def predict(self, text: str, 
               return_probs: bool = False,
               top_k: int = 5) -> Dict:
        """
        Predict category for a single resume text.
        
        Args:
            text: Resume text
            return_probs: Return probabilities
            top_k: Number of top predictions to return
            
        Returns:
            Dictionary with prediction results
        """
        # Preprocess text
        encoded = self.preprocessor.encode_text(text)
        
        # Convert to tensor
        text_tensor = torch.tensor([encoded], dtype=torch.long).to(self.device)
        
        # Get prediction
        with torch.no_grad():
            logits, _ = self.model(text_tensor)
            probs = torch.softmax(logits, dim=-1)
            
        # Get top-k predictions
        top_probs, top_indices = torch.topk(probs[0], k=min(top_k, len(probs[0])))
        
        predictions = []
        for i in range(len(top_probs)):
            idx = top_indices[i].item()
            predictions.append({
                'label': self.preprocessor.decode_label(idx),
                'confidence': top_probs[i].item()
            })
        
        result = {
            'prediction': predictions[0]['label'],
            'confidence': predictions[0]['confidence'],
            'top_predictions': predictions
        }
        
        if return_probs:
            result['all_probabilities'] = {
                self.preprocessor.decode_label(i): probs[0][i].item()
                for i in range(len(probs[0]))
            }
        
        return result
    
    def predict_batch(self, texts: List[str],
                     batch_size: int = 32) -> List[Dict]:
        """
        Predict categories for a batch of resume texts.
        
        Args:
            texts: List of resume texts
            batch_size: Batch size for inference
            
        Returns:
            List of prediction dictionaries
        """
        # Encode all texts
        encoded_texts = [self.preprocessor.encode_text(text) for text in texts]
        
        # Create dataset and dataloader
        dataset = TensorDataset(
            torch.tensor(encoded_texts, dtype=torch.long)
        )
        loader = DataLoader(dataset, batch_size=batch_size)
        
        results = []
        
        for batch in loader:
            texts_batch = batch[0].to(self.device)
            
            with torch.no_grad():
                logits, _ = self.model(texts_batch)
                probs = torch.softmax(logits, dim=-1)
                
            # Process each sample in batch
            for i in range(len(texts_batch)):
                top_probs, top_indices = torch.topk(probs[i], k=5)
                
                predictions = []
                for j in range(len(top_probs)):
                    idx = top_indices[j].item()
                    predictions.append({
                        'label': self.preprocessor.decode_label(idx),
                        'confidence': top_probs[j].item()
                    })
                
                results.append({
                    'prediction': predictions[0]['label'],
                    'confidence': predictions[0]['confidence'],
                    'top_predictions': predictions
                })
        
        return results
    
    def explain_prediction(self, text: str) -> Dict:
        """
        Get detailed explanation of prediction.
        
        Args:
            text: Resume text
            
        Returns:
            Dictionary with prediction and attention analysis
        """
        # Preprocess text
        encoded = self.preprocessor.encode_text(text)
        tokens = self.preprocessor.tokenize(text)[:self.preprocessor.max_seq_len]
        
        # Convert to tensor
        text_tensor = torch.tensor([encoded], dtype=torch.long).to(self.device)
        
        # Get prediction with attention
        self.model.eval()
        with torch.no_grad():
            logits, attention_weights = self.model(text_tensor)
            probs = torch.softmax(logits, dim=-1)
            
        # Get top prediction
        pred_idx = torch.argmax(probs[0]).item()
        pred_label = self.preprocessor.decode_label(pred_idx)
        confidence = probs[0][pred_idx].item()
        
        # Get attention weights if available
        attention_info = None
        if attention_weights is not None:
            attn = attention_weights[0].cpu().numpy()
            # Map attention to tokens
            token_attention = list(zip(tokens, attn[:len(tokens)]))
            token_attention.sort(key=lambda x: -x[1])
            
            attention_info = {
                'top_attention_tokens': token_attention[:20],
                'attention_weights': attn.tolist()
            }
        
        # Get class probabilities
        class_probs = {
            self.preprocessor.decode_label(i): probs[0][i].item()
            for i in range(len(probs[0]))
        }
        
        return {
            'text': text[:500] + '...' if len(text) > 500 else text,
            'prediction': pred_label,
            'confidence': confidence,
            'all_probabilities': class_probs,
            'attention': attention_info
        }
    
    def analyze_category_distribution(self, texts: List[str]) -> Dict:
        """
        Analyze predicted category distribution for a list of texts.
        
        Args:
            texts: List of resume texts
            
        Returns:
            Dictionary with category distribution
        """
        predictions = self.predict_batch(texts)
        
        distribution = {}
        for pred in predictions:
            label = pred['prediction']
            if label not in distribution:
                distribution[label] = {'count': 0, 'total_confidence': 0}
            distribution[label]['count'] += 1
            distribution[label]['total_confidence'] += pred['confidence']
        
        # Calculate average confidence
        for label in distribution:
            distribution[label]['avg_confidence'] = (
                distribution[label]['total_confidence'] / distribution[label]['count']
            )
            del distribution[label]['total_confidence']
        
        return distribution


if __name__ == "__main__":
    # Test inference
    print("Testing Resume Classifier Inference...")
    
    import torch.nn as nn
    from src.data.preprocessing import ResumePreprocessor
    from src.models.rnn_classifier import RNNClassifier
    
    # Create sample preprocessor
    preprocessor = ResumePreprocessor(max_seq_len=100, min_freq=2)
    
    # Create dummy vocabulary
    sample_data = [
        ("Experienced software engineer with Python skills.", "Software Engineer"),
        ("Data scientist with machine learning expertise.", "Data Scientist"),
    ]
    preprocessor.process_dataset(sample_data)
    
    # Create model
    model = RNNClassifier(
        vocab_size=preprocessor.vocab_size,
        embed_dim=128,
        hidden_dim=256,
        num_classes=len(preprocessor.label_to_idx),
        num_layers=2,
        bidirectional=True,
        use_attention=True
    )
    
    # Create classifier
    classifier = ResumeClassifier(model, preprocessor)
    
    # Test prediction
    test_resume = """
    John Doe
    Software Engineer
    
    Summary:
    Experienced software engineer with 5 years of experience in Python, Django, and React.
    Strong background in building scalable web applications and microservices.
    
    Experience:
    - Senior Software Engineer at Tech Corp (2020-Present)
    - Software Engineer at Startup Inc (2018-2020)
    
    Skills: Python, Django, React, PostgreSQL, AWS, Docker
    """
    
    result = classifier.predict(test_resume, return_probs=True)
    print(f"\nPrediction: {result['prediction']}")
    print(f"Confidence: {result['confidence']:.4f}")
    print(f"Top Predictions:")
    for pred in result['top_predictions']:
        print(f"  {pred['label']}: {pred['confidence']:.4f}")
    
    # Test batch prediction
    test_resumes = [
        test_resume,
        "Data scientist with expertise in machine learning and deep learning.",
        "Project manager with agile methodology experience."
    ]
    
    batch_results = classifier.predict_batch(test_resumes)
    print(f"\nBatch Predictions:")
    for i, res in enumerate(batch_results):
        print(f"  Resume {i+1}: {res['prediction']} ({res['confidence']:.4f})")
    
    print("\nInference test completed!")
