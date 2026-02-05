# DaskWrapper (Analyzer Platform)

**DaskWrapper** is a high-level abstraction layer and intelligent orchestration platform built on top of [Dask](https://dask.org/). It is designed to simplify distributed data processing while enforcing best practices, automatic memory optimization, and safety guardrails. This was inspired by NeMo Data Curator, NVIDIA's Data Preprocessing Platform for cleaning and sanitizing data before feeding into the AI Models for Training. 

The goal is to provide a "production-ready" interface for building data pipelines that hides the complexity of raw Dask partition management and ensures that users don't shoot themselves in the foot with expensive operations.

## 🚀 Key Features

*   **Smart Wrapper (`AnalyzerDataset`)**: automatically handles partition sizing (target 128MB) and tracks metadata.
*   **Auto-Optimization**:
    *   **Auto-Repartitioning**: Dynamically adjusts partitions during pipeline execution to maintain optimal size.
    *   **Auto-Categorization**: Automatically converts high-cardinality string columns to categories to save memory.
*   **Safety Guardrails**:
    *   **Safe `MethodOp`**: Wraps standard Dask methods (`head`, `fillna`, `drop_duplicates`) but forbids dangerous ones like `compute` or `persist` inside the pipeline.
    *   **Strict Time-Series Logic**: Enforces global sorting (`set_index`) before allowing operations like `ffill` or `bfill`, preventing common bugs with unsorted partitions.
*   **Modular Pipeline (`AnalyzerPipeline`)**: A fluent API to chain operations (`FilterOp`, `JoinOp`, `GroupByOp`, etc.) that orchestrates state and optimization checks between steps.

## 📦 Architecture

### 1. `AnalyzerDataset`
The core data structure. It wraps a `dask.dataframe` and provides:
*   `optimize()`: The "secret sauce" that checks partition sizes and formats.
*   `read_parquet()`: smart reader with auto-optimization.

### 2. `AnalyzerPipeline`
The orchestrator that runs a sequence of operations. It ensures that after every operation, the dataset is checked for optimization opportunities.

### 3. Operations
*   **`FilterOp(condition)`**: Filters rows.
*   **`JoinOp(other_dataset, on, how)`**: Joins with another dataset.
*   **`GroupByOp(by, aggregations)`**: Performs aggregations.
*   **`AssignOp(**kwargs)`**: Creates or updates columns.
*   **`MapPartitionsOp(func)`**: Applies custom logic to each partition.
*   **`MethodOp(method_name, ...)`**: A universal wrapper for standard Dask dataframe methods.

## 🛠 Usage

### Basic Example

```python
import pandas as pd
import dask.dataframe as dd
from analyzer_platform import AnalyzerDataset, AnalyzerPipeline, MethodOp, AssignOp

# 1. Create a Dataset
# (In production, use AnalyzerDataset.read_parquet("s3://..."))
pdf = pd.DataFrame({'id': range(1000), 'value': range(1000)})
ddf = dd.from_pandas(pdf, npartitions=2)
dataset = AnalyzerDataset(ddf, name="MyData")

# 2. Define a Pipeline
pipeline = AnalyzerPipeline("My First Pipeline")

pipeline\
    .add(MethodOp("sort_values", by="id")) \
    .add(AssignOp(high_value=lambda df: df['value'] > 500))\
    .add(MethodOp("fillna", value=0))

# 3. Run safely
result = pipeline.run(dataset)

print(result.head())
```

### Advanced Scenarios

See `run_sample_analyzers.py` for comprehensive examples covering:
1.  **Financial Time-Series**: Using strict `ffill` with auto-sorting.
2.  **E-Commerce Segmentation**: Handling large joins and complex filters.
3.  **IoT Sensor Anomalies**: Using Custom `MapPartitionsOp` logic.
4.  **Log Analysis**: Leveraging auto-categorization for memory efficiency.
5.  **Multi-Source ETL**: merging disparate data sources.

## 🛡️ Guardrails in Action

The platform actively prevents bad patterns. For example, if you try to forward-fill without sorting:

```python
# This will raise a safe ValueError explaining WHY you can't do this
pipeline.add(MethodOp("ffill")) 
```

**Correction**: You must sort first:
```python
pipeline\
    .add(MethodOp("sort_values", by="timestamp")) \
    .add(MethodOp("ffill"))
```

## 🔧 Installation

Dependencies:
*   `dask[complete]`
*   `pandas`
*   `numpy`

```bash
pip install "dask[complete]" pandas numpy
```
