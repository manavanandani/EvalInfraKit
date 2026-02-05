import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, calibration_curve
from typing import Dict, Any, List

class QualityMetrics:
    """
    Standardized metrics engine for evaluating integrity signals.
    
    Provides foundational and advanced metrics for assessing model 
    precision, recall, and probability calibration.
    """
    
    @staticmethod
    def calculate_signal_quality(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5) -> Dict[str, Any]:
        """
        Computes standardized precision, recall, and AUC.
        
        Handles zero-division edge cases gracefully.
        
        Args:
            y_true (np.ndarray): Binary ground truth labels.
            y_score (np.ndarray): Model confidence scores or probabilities.
            threshold (float): Classification threshold.
            
        Returns:
            Dict[str, Any]: Mapping of metric names to calculated values.
        """
        y_pred = (y_score >= threshold).astype(int)
        
        # Calculate precision, recall, f1 with zero_division handling
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average='binary', zero_division=0
        )
        
        try:
            auc = roc_auc_score(y_true, y_score)
        except ValueError:
            # Handles cases where only one class is present in the batch
            auc = 0.5 
            
        return {
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "auc": float(auc),
            "threshold": float(threshold)
        }

    @staticmethod
    def get_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> Dict[str, Any]:
        """
        Measures the Expected Calibration Error (ECE).
        
        Assesses how well the model's confidence corresponds to empirical probability.
        
        Args:
            y_true (np.ndarray): Binary ground truth labels.
            y_prob (np.ndarray): Predicted probabilities.
            n_bins (int): Number of bins for the calibration curve.
            
        Returns:
            Dict[str, Any]: ECE and curve coordinates.
        """
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
        
        # Calculate ECE: mean absolute difference between prob_true and prob_pred
        ece = np.mean(np.abs(prob_true - prob_pred))
        
        return {
            "ece": float(ece),
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist(),
            "n_bins": n_bins
        }
