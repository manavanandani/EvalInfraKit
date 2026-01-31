import pandas as pd
import json
from datetime import datetime
from src.metrics.quality_metrics import QualityMetrics

class BenchmarkingEngine:
    """Orchestrates model evaluation against golden datasets."""
    
    def __init__(self, platform_name: str = "IntegrityBench"):
        self.platform_name = platform_name
        self.metrics_calculator = QualityMetrics()

    def run_benchmark(self, model_id: str, dataset_path: str, y_true, y_score):
        """Runs a standard evaluation and generates a run artifact."""
        print(f"Running benchmark for Model: {model_id} on Dataset: {dataset_path}")
        
        # 1. Main Quality Metrics
        quality = self.metrics_calculator.calculate_signal_quality(y_true, y_score)
        
        # 2. Calibration Analysis
        calibration = self.metrics_calculator.get_calibration_error(y_true, y_score)
        
        # 3. Compile Report
        report = {
            "metadata": {
                "platform": self.platform_name,
                "timestamp": datetime.now().isoformat(),
                "model_id": model_id,
                "dataset": dataset_path
            },
            "metrics": quality,
            "calibration": calibration
        }
        
        return report

    def save_report(self, report: dict, output_path: str):
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=4)
        print(f"Report saved to {output_path}")
