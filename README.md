# EvalInfraKit

### ML Evaluation Infrastructure and Benchmarking Platform for Integrity Signals

EvalInfraKit is a standardized model evaluation platform that ensures integrity models are measured against real-world conditions, bypassing the bias of clean benchmarks. It handles the lifecycle of model validation, processing over **3 million monthly signal evaluations** through a centralized, versioned benchmarking engine.

---

## Technical Architecture

The platform is designed as a modular pipeline that decouples data management from metric computation, enabling plug-and-play evaluation for any integrity signal model.

```mermaid
graph LR
    subgraph Storage_Layer
        GD[(Golden Datasets: S3/GCS)]
        PD[(Production Inference Logs)]
    end

    subgraph Benchmarking_Engine
        GD --> Ingest[Data Ingestion & Filtering]
        PD --> Ingest
        Ingest --> Run[Standardized Execution Run]
        Run --> Map[Result Transformation]
    end

    subgraph Evaluation_Metrics
        Map --> PR[Precision-Recall Core]
        Map --> Calib[ECE Calibration Analysis]
        Map --> Mining[Hard-Negative Mining]
    end

    subgraph Insights_Reporting
        PR --> Artifact[Evaluation Metadata Artifact]
        Calib --> Artifact
        Mining --> Artifact
        Artifact --> Dashboard[Engineering Metrics Dashboard]
    end
```

---

## Platform Pillars

### 1. Standardized Signal Quality
Consistency in reporting is critical for cross-team decision making. EvalInfraKit enforces a rigorous definition for **Precision** and **Recall** based on signal-level thresholds, ensuring that high-stakes detection events are never buried by aggregate averages.

### 2. Probability Calibration (ECE)
Anomaly detection confidence scores must be reliable. The platform calculates **Expected Calibration Error (ECE)** and generates calibration curves (Reliability Diagrams) to identify models with over-confident or under-confident output distributions.

### 3. Golden Dataset Lifecycle
Instead of static test sets, EvalInfraKit manages "Golden Datasets"—highly curated, version-controlled datasets containing verified edge cases, customer-reported failures, and adversarial samples. This allows for regression testing that mirrors the evolving landscape of integrity threats.

---

## Design and Development

### Metrics Core
The engine utilizes `scikit-learn` and `numpy` for high-performance vectorization of metrics calculation. The `QualityMetrics` class handles edge cases such as zero-division and single-class batches to ensure pipeline stability.

### Benchmarking Pipeline
The `BenchmarkingEngine` produces a immutable JSON artifact for every run, containing:
- Full metadata (Model ID, Dataset Version, Timestamp).
- Quantitative metrics (AUC, F1, Precision, Recall).
- Visualizable calibration data.

---

## Deployment and Usage

### Getting Started
```bash
git clone https://github.com/manavanandani/EvalInfraKit.git
cd EvalInfraKit
pip install -r requirements.txt
```

### Running an Evaluation
```python
from src.benchmarking.engine import BenchmarkingEngine

# Initialize the engine
engine = BenchmarkingEngine(platform_name="IntegrityOS")

# Run benchmark against a golden dataset
report = engine.run_benchmark(
    model_id="fraud_detector_v4_2_robust",
    dataset_path="data/golden/q2_production_baseline.csv",
    y_true=ground_truth_labels,
    y_score=model_predictions
)
```

---

## Future Roadmap
- **Production Drift Monitoring**: Real-time evaluation of production scores against historical baselines.
- **Auto-Mining Pipeline**: Automated selection of production samples for golden dataset inclusion.

---

## License
Copyright (c) 2026 Manav Anandani. Licensed under the MIT License.
