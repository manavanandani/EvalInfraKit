# EvalInfraKit 📊

### ML Evaluation Infrastructure and Benchmarking Platform for Integrity Signals

EvalInfraKit is a standardized model evaluation platform built in Python. It provides the infrastructure to benchmark ML model quality (precision, recall, and signal-level quality) against real-world production conditions rather than clean, academic datasets.

---

## 🌟 Key Capabilities

- **Standardized Benchmarking**: Consistent definitions for precision, recall, and F1 across all integrity products.
- **Golden Dataset Curation**: Tools for constructing and versioning "Golden Datasets" that reflect production edge cases.
- **Probability Calibration**: Built-in analysis to ensure model confidence scores match real-world failure rates.
- **High Throughput**: Designed to process and report on 3M+ monthly signal evaluations reliably.
- **Production Monitoring Integration**: Utilities to move from offline benchmarking to production monitoring.

---

## 🏗️ Core Modules

- `src.metrics`: Mathematical definitions for signal quality.
- `src.benchmarking`: The engine that executes model evaluation runs.
- `src.reporting`: Standardized JSON/Dashboard reporting for internal teams and stakeholders.

---

## 🛠️ Installation

```bash
git clone https://github.com/yourusername/EvalInfraKit.git
cd EvalInfraKit
pip install -r requirements.txt
```

---

## 📈 Usage

### Running a Model Benchmark

```python
from src.benchmarking.engine import BenchmarkingEngine

engine = BenchmarkingEngine()

# Pass model predictions and ground truth labels
report = engine.run_benchmark(
    model_id="fraud_detector_v2",
    dataset_path="data/golden/real_world_signals.csv",
    y_true=ground_truth_labels,
    y_score=model_outputs
)

# Export results for stakeholders
engine.save_report(report, "reports/integrity_run_001.json")
```

---

## 🛡️ Why EvalInfraKit?

In the domain of Integrity and Fraud, traditional metrics on clean datasets are misleading. EvalInfraKit enforces a rigorous methodology that includes **Edge Case Mining** and **Adversarial Pattern Matching**, giving teams genuine confidence in what ships to production.

---

## 📄 License
MIT License. Created by Manav Anandani.
