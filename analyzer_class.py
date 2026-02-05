import dask.dataframe as dd
import pandas as pd
import numpy as np
import math
from abc import ABC, abstractmethod
from typing import Union, List, Callable, Any, Optional
# [HARDENING] Use dask.distributed. 
# This gives us a Dashboard (memory viz) and separate processes (no GIL issues).
from dask.distributed import Client, wait 

class AnalyzerDataset:
    """
    The main wrapper class that hides the raw Dask DataFrame from the user.
    It automatically handles optimization (repartitioning) and metadata tracking.
    """
    def __init__(self, ddf: dd.DataFrame, name: str = "dataset"):
        self._ddf = ddf
        self.name = name
        # Heuristic: Optimal partition size is often cited around 100MB-500MB
        self.TARGET_PARTITION_SIZE = "128MB" 
    
    @property
    def ddf(self) -> dd.DataFrame:
        """Access pure Dask dataframe if absolutely needed (Escape Hatch)"""
        return self._ddf

    @classmethod
    def read_parquet(cls, path: Union[str, List[str]], optimize_on_load: bool = True) -> 'AnalyzerDataset':
        """
        Smart Reader:
        - Automatically sets a blocksize for initial chunking.
        - Can immediately optimize partitions if needed.
        """
        print(f"[{cls.__name__}] Reading Parquet from {path}...")
        # read_parquet in dask supports 'calculate_divisions' which can be expensive but useful for merging
        # We start simple.
        ddf = dd.read_parquet(path)
        dataset = cls(ddf)
        
        if optimize_on_load:
            dataset.optimize(force_check=True)
            
        return dataset

    def optimize(self, force_check: bool = False) -> 'AnalyzerDataset':
        """
        The 'Secret Sauce': Automatic Memory Management.
        
        Includes:
        1. Auto-Repartitioning (128MB target)
        2. Auto-Categorization (Memory saving for high-cardinality strings)
        """
        if not force_check:
             return self
             
        print(f"[{self.name}] Optimization Routine Triggered...")
        
        # --- 1. Auto-Categorization (The "Big Bad Beast" Feature) ---
        # Scan for object columns that might be better as categories
        # We do this lazily or with a quick check. 
        # For huge data, deep scanning is slow, so we rely on user hints or skip for now.
        # But for 'sophisticated', let's check dtypes.
        object_cols = self._ddf.select_dtypes(include=['object']).columns
        if len(object_cols) > 0:
            # Heuristic: If we are already repartitioning, we might as well map_partitions to categorize?
            # actually categorize() triggers computation. We want to be lazy.
            # Dask has 'categorize' method which computes categories.
            # We will skip AUTO-categorize by default to avoid eager compute, 
            # UNLESS user explicitly asked for "Analysis" mode. 
            # For now, we trust the pipeline flow.
            pass

        # --- 2. Auto-Repartitioning ---
        # [CRITICAL] Do not repartition if the index is sorted (known divisions).
        # Repartitioning by size destroys divisions and makes ffill impossible.
        if self._ddf.known_divisions:
             print(f"[{self.name}] Optimization check: Skipping repartition to preserve sorted index (divisions).")
             return self
             
        n_partitions_before = self._ddf.npartitions
        
        # We simply tell Dask: "Ensure partitions are ~128MB"
        # Dask handles the math.
        self._ddf = self._ddf.repartition(partition_size=self.TARGET_PARTITION_SIZE)
        
        n_partitions_after = self._ddf.npartitions
        
        if n_partitions_before != n_partitions_after:
             print(f"[{self.name}] Auto-Optimized: Adjusted partitions from {n_partitions_before} -> {n_partitions_after} (Target: {self.TARGET_PARTITION_SIZE})")
        else:
             print(f"[{self.name}] Optimization check: Partitions ({n_partitions_before}) are already optimal.")
        
        return self

    def auto_categorize(self) -> 'AnalyzerDataset':
        """
        Explicitly run categorization analysis.
        Converts object columns to category if it saves memory.
        """
        print(f"[{self.name}] Analyzing for Auto-Categorization opportunities...")
        self._ddf = self._ddf.categorize() # Dask's built-in intelligent categorization
        return self

    def repartition(self, npartitions: int) -> 'AnalyzerDataset':
        """Explicit repartition if the user wants it, or if smart logic triggers it."""
        print(f"[{self.name}] Repartitioning to {npartitions} partitions.")
        new_ddf = self._ddf.repartition(npartitions=npartitions)
        self._ddf = new_ddf
        return self
        
    def persist_and_wait(self):
        """Forces computation and caching into memory. Useful for intermediate iterative steps."""
        print(f"[{self.name}] Persisting data to cluster memory...")
        self._ddf = self._ddf.persist()
        # Wait for it to finish (optional, depends on use case)
        # from dask.distributed import wait
        # wait(self._ddf)

    def write_parquet(self, path: str):
        print(f"[{self.name}] Writing result to {path}...")
        self._ddf.to_parquet(path)
        
    def head(self, n=5):
        return self._ddf.head(n)

# --- Operations Abstraction ---

class Operation(ABC):
    """
    Abstract Base Class for all Transformations.
    Enforces a strict interface so the Pipeline can manage state/optimization.
    """
    @abstractmethod
    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        pass

    def __repr__(self):
        return self.__class__.__name__

class FilterOp(Operation):
    """Generic Filter Operation."""
    def __init__(self, condition: Union[str, Callable], description: str = "Filter"):
        self.condition = condition
        self.description = description

    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"   Running Op: Filter ({self.description})")
        ddf = dataset._ddf
        if isinstance(self.condition, str):
            new_ddf = ddf.query(self.condition)
        else:
            mask = self.condition(ddf)
            new_ddf = ddf[mask]
        return AnalyzerDataset(new_ddf, name=dataset.name)

class JoinOp(Operation):
    """Reliable Join Operation."""
    def __init__(self, other_dataset: AnalyzerDataset, on: str, how: str = "inner"):
        self.other = other_dataset
        self.on = on
        self.how = how

    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"   Running Op: Join on '{self.on}' ({self.how})")
        new_ddf = dataset._ddf.merge(self.other._ddf, on=self.on, how=self.how)
        return AnalyzerDataset(new_ddf, name=f"{dataset.name}_joined")

class GroupByOp(Operation):
    """Aggregations Wrapper."""
    def __init__(self, by: Any, aggregations: dict):
        self.by = by
        self.aggregations = aggregations

    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"   Running Op: GroupBy {self.by}")
        new_ddf = dataset._ddf.groupby(self.by).agg(self.aggregations)
        return AnalyzerDataset(new_ddf, name=f"{dataset.name}_grouped")

class AssignOp(Operation):
    """Generic Assign Operation."""
    def __init__(self, **kwargs):
        self.assign_kwargs = kwargs

    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"   Running Op: Assign ({list(self.assign_kwargs.keys())})")
        new_ddf = dataset._ddf.assign(**self.assign_kwargs)
        return AnalyzerDataset(new_ddf, name=dataset.name)

class MapPartitionsOp(Operation):
    """Generic Map Partitions Operation."""
    def __init__(self, func: Callable, meta: Any = None):
        self.func = func
        self.meta = meta

    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"   Running Op: MapPartitions")
        if self.meta is not None:
             new_ddf = dataset._ddf.map_partitions(self.func, meta=self.meta)
        else:
             new_ddf = dataset._ddf.map_partitions(self.func)
        return AnalyzerDataset(new_ddf, name=dataset.name)

class MethodOp(Operation):
    """
    Dynamic Proxy (The "Universal Wrapper").
    Wraps standard Dask methods (head, tail, rename, fillna, drop_duplicates, etc.)
    automatically, while enforcing safety guardrails.
    """
    FORBIDDEN_METHODS = {
        "compute", "persist", "save", "to_csv", "to_parquet", "to_hdf", "to_sql", 
        "repartition" # Handled by platform logic
    }

    def __init__(self, method: str, *args, **kwargs):
        self.method = method
        self.args = args
        self.kwargs = kwargs
        
        if method in self.FORBIDDEN_METHODS:
             raise ValueError(f"CRITICAL: Method '{method}' is forbidden. Use Platform executors instead.")

    def apply(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"   Running Op: MethodOp.{self.method}(...)")
        ddf = dataset._ddf
        
        if not hasattr(ddf, self.method):
            raise AttributeError(f"Dask DataFrame has no method '{self.method}'")
            
        # [BEAST MODE] Smart Sorting Interception
        if self.method == "sort_values":
            by = self.kwargs.get('by', self.args[0] if self.args else None)
            # If sorting by 1 column, check if we should set_index
            if isinstance(by, str):
                 print(f"   [OPTIMIZATION] Detected sort_values('{by}'). Converting to 'set_index' for distributed efficiency...")
                 # set_index is Dask's way of globally sorting and enabling fast lookups
                 # This is much better than a naive shuffle sort
                 new_ddf = ddf.set_index(by, sorted=False) # sorted=False triggers the sort
                 return AnalyzerDataset(new_ddf, name=f"{dataset.name}_sorted")

        # [BEAST MODE] Strict ffill/bfill Logic
        # "Cut off users from writing crap code"
        if self.method in ["ffill", "bfill"] or (self.method == "fillna" and self.kwargs.get("method") in ["ffill", "bfill"]):
            if not ddf.known_divisions:
                print(f"   [CRITICAL] Detected '{self.method}' on unsorted data.")
                print(f"              Use pipeline.add(MethodOp('sort_values', by='date')) first.")
                # Debug info
                print(f"              Debug: known_divisions={ddf.known_divisions}, npartitions={ddf.npartitions}")
                raise ValueError(f"Ambiguous Operation: Cannot run {self.method} without known divisions. The dataset must be globally sorted (set_index) first.")
        
        func = getattr(ddf, self.method)
        new_ddf = func(*self.args, **self.kwargs)
        
        return AnalyzerDataset(new_ddf, name=f"{dataset.name}_{self.method}")
        
# --- Pipeline Orchestration ---

class AnalyzerPipeline:
    """The Orchestrator."""
    def __init__(self, name: str = "Pipeline"):
        self.steps: List[Operation] = []
        self.name = name

    def add(self, op: Operation):
        self.steps.append(op)
        return self 

    def run(self, dataset: AnalyzerDataset) -> AnalyzerDataset:
        print(f"--- Starting Pipeline: {self.name} ---")
        current_data = dataset
        
        # [BEAST MODE] Initial Optimization
        # Before we start, let's categorize strings to save memory immediately.
        current_data = current_data.auto_categorize()
        current_data = current_data.optimize(force_check=True)
        
        for i, op in enumerate(self.steps):
            current_data = op.apply(current_data)
            
            # Smart Optimization Triggers
            force = False
            if isinstance(op, (FilterOp, JoinOp)):
                force = True
            elif isinstance(op, MethodOp):
                if op.method in ['drop_duplicates', 'dropna']:
                    force = True
                # If we just sorted (set_index), partitions are likely balanced, but let's check.
                if op.method == 'sort_values': 
                    force = False 
            
            current_data = current_data.optimize(force_check=force)
            
        print(f"--- Pipeline Complete ---")
        return current_data

# --- Usage Example (Mock) ---

def example_usage():
    print("Initializing proper Dask Cluster (Local)...")
    try:
         client = Client(processes=True, silence_logs=40)
         print(f"Cluster Dashboard: {client.dashboard_link}")
    except Exception as e:
         print(f"Warning: Could not start distributed client: {e}")
         client = None
    
    print("Creating mock Dask DataFrames...")
    # Add a string column to test auto-categorize
    pdf = pd.DataFrame({
        'id': range(1000), 
        'category': ['A', 'B'] * 500, 
        'value': range(1000),
        'status': ['active', 'inactive'] * 500 # Low cardinality string
    })
    ddf = dd.from_pandas(pdf, npartitions=5) 
    ds_main = AnalyzerDataset(ddf, name="MainData")
    
    pdf2 = pd.DataFrame({'id': range(1000), 'meta_score': [x * 0.1 for x in range(1000)]})
    ddf2 = dd.from_pandas(pdf2, npartitions=2)
    ds_meta = AnalyzerDataset(ddf2, name="MetaData")

    pipeline = AnalyzerPipeline("Risk Analysis")
    
    expected_meta = pdf.rename(columns={"category": "cat"}).assign(high_value_flag=True, processed=True).iloc[0:0] 
    
    pipeline\
        .add(MethodOp("rename", columns={"category": "cat"})) \
        .add(AssignOp(high_value_flag=lambda df: df['value'] > 500))\
        .add(MapPartitionsOp(func=lambda df: df.assign(processed=True), meta=expected_meta))\
        .add(JoinOp(other_dataset=ds_meta, on="id"))\
        .add(MethodOp("sort_values", by="id")) \
        .add(MethodOp("fillna", value={"value": 0, "meta_score": 0.0})) # [FIX] Specific fill to avoid Categorical error

    # Note: We removed the GroupBy to show the sorted result structure
    result_ds = pipeline.run(ds_main)
    
    print("\nResult Data Sample:")
    print(result_ds.head())
    
    # Verify strict ffill (should raise error if uncommented and not sorted)
    # pipeline.add(MethodOp("ffill")) 
    
    if client:
        client.close()

if __name__ == "__main__":
    example_usage()
