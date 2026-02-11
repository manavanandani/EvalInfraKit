import numpy as np
import os
from src.benchmarking.engine import BenchmarkingEngine

def run_evaluation_demo():
    print("Initializing EvalInfraKit...")
    
    engine = BenchmarkingEngine()
    
    # 1. Simulate Golden Dataset (3.0M monthly evaluations scale simulation)
    # We'll use 10k samples for the demo
    num_samples = 10000
    y_true = np.random.randint(0, 2, size=num_samples)
    
    # Simulate a model with 0.85 AUC
    y_score = y_true * 0.7 + np.random.random(size=num_samples) * 0.3
    y_score = np.clip(y_score, 0, 1)

    # 2. Run Benchmark
    report = engine.run_benchmark(
        model_id="integrity_v4_robust",
        dataset_path="data/golden_datasets/real_world_production_v1.csv",
        y_true=y_true,
        y_score=y_score
    )

    # 3. Display Summary
    print("\n--- Benchmark Summary ---")
    print(f"Precision: {report['metrics']['precision']:.4f}")
    print(f"Recall:    {report['metrics']['recall']:.4f}")
    print(f"AUC:       {report['metrics']['auc']:.4f}")
    print(f"Calibration Error (ECE): {report['calibration']['ece']:.4f}")
    
    # 4. Export Artifact
    if not os.path.exists("reports"):
        os.makedirs("reports")
    engine.save_report(report, "reports/benchmark_v4.json")

if __name__ == "__main__":
    run_evaluation_demo()
