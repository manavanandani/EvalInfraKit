import numpy as np
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, calibration_curve

class QualityMetrics:
    """Standardized metrics for evaluating integrity signals."""
    
    @staticmethod
    def calculate_signal_quality(y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5):
        """Standardizes precision, recall, and F1 reporting."""
        y_pred = (y_score >= threshold).astype(int)
        precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average='binary')
        
        auc = roc_auc_score(y_true, y_score)
        
        return {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "auc": auc,
            "threshold": threshold
        }

    @staticmethod
    def get_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10):
        """Measures how well the integrity scores represent true probabilities."""
        prob_true, prob_pred = calibration_curve(y_true, y_prob, n_bins=n_bins)
        # Expected Calibration Error (simplified)
        ece = np.mean(np.abs(prob_true - prob_pred))
        return {
            "ece": ece,
            "prob_true": prob_true.tolist(),
            "prob_pred": prob_pred.tolist()
        }
