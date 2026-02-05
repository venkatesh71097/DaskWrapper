import pandas as pd
import dask.dataframe as dd
import numpy as np
import logging
from dask.distributed import Client
from analyzer_platform import (
    AnalyzerDataset, AnalyzerPipeline, 
    FilterOp, JoinOp, GroupByOp, AssignOp, MapPartitionsOp, MethodOp
)

# Setup Logging similar to 'Production'
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def setup_client():
    try:
        client = Client(processes=True, silence_logs=40)
        logging.info(f"Dask Distributed Client Active: {client.dashboard_link}")
        return client
    except Exception as e:
        logging.warning("Could not start distributed client. Utilizing default scheduler.")
        return None

# --- Scenario 1: Financial Time-Series (The "Strict FFit" Showcase) ---
def run_financial_analyzer():
    logging.info("\n=== Running Analyzer 1: Financial Time-Series ===")
    
    # Simulate trade data with gaps
    dates = pd.date_range("2024-01-01", periods=1000, freq="T") # Minute data
    pdf = pd.DataFrame({
        'timestamp': dates,
        'symbol': ['AAPL', 'GOOG'] * 500,
        'price': np.random.randn(1000).cumsum() + 100
    })
    # Introduce gaps (NaNs) to simulate missing ticks
    pdf.loc[::5, 'price'] = np.nan
    
    ddf = dd.from_pandas(pdf, npartitions=4)
    dataset = AnalyzerDataset(ddf, name="Trades")
    
    pipeline = AnalyzerPipeline("Financial Backfill")
    
    # 1. Sort by Time (Crucial! The Platform should auto-convert this to set_index)
    # 2. Forward Fill (The Platform should ALLOW this because we handled sorting)
    # 3. Calculate Rolling Mean
    pipeline\
        .add(MethodOp("sort_values", by="timestamp")) \
        .add(MethodOp("ffill")) \
        .add(AssignOp(ma_5=lambda df: df['price'].rolling(window=5).mean()))
        
    result = pipeline.run(dataset)
    logging.info(f"Result Head:\n{result.head()}")
    return result

# --- Scenario 2: E-Commerce Segmentation (The "Join Explosion" Showcase) ---
def run_ecommerce_analyzer():
    logging.info("\n=== Running Analyzer 2: E-Commerce Segmentation ===")
    
    # Users (Small-ish)
    users = pd.DataFrame({'user_id': range(1000), 'country': ['US', 'UK', 'DE'] * 333 + ['US']})
    ds_users = AnalyzerDataset(dd.from_pandas(users, npartitions=2), name="Users")
    
    # Clicks (Massive-ish) - Mismatched partitions
    clicks = pd.DataFrame({
        'click_id': range(10000),
        'user_id': np.random.randint(0, 1000, 10000),
        'spend': np.random.rand(10000) * 100
    })
    ds_clicks = AnalyzerDataset(dd.from_pandas(clicks, npartitions=10), name="Clicks")
    
    pipeline = AnalyzerPipeline("VIP Segmentation")
    
    # 1. Join (Triggers repartition because partitions explode/change)
    # 2. Filter High Value (Triggers repartition because data shrinks)
    # 3. GroupBy Country
    pipeline\
        .add(JoinOp(ds_users, on="user_id", how="inner"))\
        .add(FilterOp("spend > 50", description="High Spenders"))\
        .add(GroupByOp("country", {"spend": "sum", "click_id": "count"}))
        
    result = pipeline.run(ds_clicks)
    logging.info(f"Result Head:\n{result.head()}") 
    return result

# --- Scenario 3: IoT Sensor Anomaly (The "MapPartitions" Showcase) ---
def run_iot_analyzer():
    logging.info("\n=== Running Analyzer 3: IoT Sensor Anomalies ===")
    
    sensors = pd.DataFrame({
        'sensor_id': np.random.randint(0, 100, 2000),
        'voltage': np.random.normal(12, 0.5, 2000), # Normal 12V
        'temp': np.random.normal(40, 5, 2000)
    })
    # Inject spikes
    sensors.loc[::50, 'voltage'] = 24.0 
    
    ds = AnalyzerDataset(dd.from_pandas(sensors, npartitions=5), name="Sensors")

    # Complex custom logic that cannot be expressed in SQL
    def detect_spike(df, threshold=20):
        # Row-wise logic or complex window not fully supported by standard API
        return df.assign(is_spike=df['voltage'] > threshold)
    
    # We must define metadata for the new column
    meta_example = sensors.assign(is_spike=True).iloc[0:0]

    pipeline = AnalyzerPipeline("Anomaly Detector")
    
    pipeline\
        .add(MapPartitionsOp(func=lambda df: detect_spike(df), meta=meta_example))\
        .add(FilterOp("is_spike == True", description="Filter Anomalies"))\
        .add(MethodOp("drop_duplicates", subset=["sensor_id"])) # Keep one example per sensor
        
    result = pipeline.run(ds)
    logging.info(f"Result Head:\n{result.head()}")
    return result
    
# --- Scenario 4: Log Analysis (The "Auto-Categorization" Showcase) ---
def run_log_analyzer():
    logging.info("\n=== Running Analyzer 4: Log Analysis & Deduplication ===")
    
    # String-heavy data
    logs = pd.DataFrame({
        'trace_id': [f"trace_{i}" for i in range(5000)],
        'level': ['INFO', 'WARN', 'ERROR'] * 1666 + ['INFO', 'INFO'], # Low Cardinality
        'service': ['auth', 'payment', 'shipping'] * 1666 + ['auth', 'auth'], # Low Cardinality
        'msg': ['Operation X succeeded'] * 5000 # High Cardinality, redundant
    })
    
    ds = AnalyzerDataset(dd.from_pandas(logs, npartitions=8), name="ServerLogs")
    
    # Pipeline should auto-categorize 'level' and 'service' to save memory
    pipeline = AnalyzerPipeline("Log Cleaner")
    
    pipeline\
        .add(FilterOp("level == 'ERROR'", description="Keep Errors"))\
        .add(MethodOp("rename", columns={"service": "svc"}))\
        .add(GroupByOp("svc", {"trace_id": "count"}))
        
    result = pipeline.run(ds)
    logging.info(f"Result Head:\n{result.head()}")
    return result

# --- Scenario 5: ETL Merger (The "Complex Pipeline" Showcase) ---
def run_etl_analyzer():
    logging.info("\n=== Running Analyzer 5: Multi-Source ETL Merger ===")
    
    # Source A: Sales
    sales = AnalyzerDataset(dd.from_pandas(pd.DataFrame({'id': range(100), 'amt': range(100)}), npartitions=2), name="Sales")
    # Source B: Refunds
    refunds = AnalyzerDataset(dd.from_pandas(pd.DataFrame({'id': range(100), 'refund_amt': range(100)}), npartitions=2), name="Refunds")
    
    pipeline = AnalyzerPipeline("Global ETL")
    
    pipeline\
        .add(JoinOp(refunds, on="id", how="left"))\
        .add(MethodOp("fillna", value=0))\
        .add(AssignOp(net_revenue=lambda df: df['amt'] - df['refund_amt']))\
        .add(MethodOp("astype", {"net_revenue": "float32"})) # Optimize types by passing dict as positional arg
        
    result = pipeline.run(sales)
    logging.info(f"Result Head:\n{result.head()}")
    return result

def main():
    client = setup_client()
    
    run_financial_analyzer()
    run_ecommerce_analyzer()
    run_iot_analyzer()
    run_log_analyzer()
    run_etl_analyzer()
    
    if client:
        client.close()

if __name__ == "__main__":
    main()
