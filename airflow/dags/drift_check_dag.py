from airflow import DAG
from airflow.operators.python import PythonOperator
from airflow.exceptions import AirflowSkipException
from datetime import datetime, timedelta
import pandas as pd
import redis
import json
from io import StringIO
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset, TargetDriftPreset
from evidently import ColumnMapping

default_args = {
    'owner': 'airflow',
    'depends_on_past': False,
    'start_date': datetime(2023, 1, 1),
    'retries': 0,
}

REDIS_KEY_REF = 'preprocess'
REDIS_KEY_CURR = 'prediction_log'
REPORT_PATH = '/opt/airflow/data/drift_report.html'

def check_data_drift():
    print("Connecting to Redis...")
    r = redis.Redis(host='redis', port=6379, db=0, decode_responses=True)

    # 1. Fetch reference data
    raw_ref = r.get(REDIS_KEY_REF)
    if not raw_ref:
        raise ValueError(f"Reference data '{REDIS_KEY_REF}' not found in Redis.")
    
    print("Loading reference data...")
    ref_df = pd.read_json(StringIO(raw_ref), orient='records')
    print(f"Reference data shape: {ref_df.shape}")

    # 2. Fetch current data
    last_idx = int(r.get('prediction_log_last_idx') or 0)
    total_records = r.llen(REDIS_KEY_CURR)
    
    new_records_count = total_records - last_idx
    if new_records_count <= 0:
        raise AirflowSkipException(f"Not enough new prediction data. Found {new_records_count} new records, need at least 1. Skipping drift check.")
    
    raw_curr_list = r.lrange(REDIS_KEY_CURR, last_idx, total_records - 1)
    
    print("Loading current data...")
    curr_data = [json.loads(item) for item in raw_curr_list]
    curr_df = pd.DataFrame(curr_data)
    print(f"Current data shape: {curr_df.shape}")

    # 3. Clean up columns to only compare matching features
    cols_to_drop = ['probability_paid_back', 'probability_not_paid_back']
    curr_df_clean = curr_df.drop(columns=[c for c in cols_to_drop if c in curr_df.columns])
    
    # Standardize target column names before intersection
    if 'loan_paid_back' in ref_df.columns:
        ref_df.rename(columns={'loan_paid_back': 'target'}, inplace=True)
        # Use historical actuals as reference predictions to check Prediction Drift
        ref_df['prediction'] = ref_df['target']
    if 'ground_truth' in curr_df_clean.columns:
        curr_df_clean.rename(columns={'ground_truth': 'target'}, inplace=True)
        
    common_cols = list(set(ref_df.columns).intersection(set(curr_df_clean.columns)))
    
    if not common_cols:
        raise ValueError("No common columns found between reference and current data.")
        
    ref_df_eval = ref_df[common_cols].copy()
    curr_df_eval = curr_df_clean[common_cols].copy()

    if 'target' in common_cols:
        # Drop rows missing actual values so Concept Drift can be calculated
        curr_df_eval.dropna(subset=['target'], inplace=True)
        if curr_df_eval.empty:
            raise AirflowSkipException("No prediction records with 'ground_truth' found. Cannot compute Concept Drift. Skipping.")

    print(f"Evaluating drift on {len(common_cols)} features: {common_cols}")

    column_mapping = ColumnMapping()
    column_mapping.task = 'classification'
    if 'target' in common_cols:
        column_mapping.target = 'target'
        features = [c for c in common_cols if c != 'target']
        if 'prediction' in common_cols:
            column_mapping.prediction = 'prediction'
            features = [c for c in features if c != 'prediction']
        column_mapping.numerical_features = ref_df_eval[features].select_dtypes(include=['number']).columns.tolist()
        column_mapping.categorical_features = ref_df_eval[features].select_dtypes(exclude=['number']).columns.tolist()

    # 4. Generate Drift Report
    report = Report(metrics=[DataDriftPreset(), TargetDriftPreset()])
    report.run(reference_data=ref_df_eval, current_data=curr_df_eval, column_mapping=column_mapping)
    
    # 5. Save Report
    report.save_html(REPORT_PATH)
    print(f"Drift report saved successfully to {REPORT_PATH}")

    # 6. Update the last processed index to only check new data next time
    r.set('prediction_log_last_idx', total_records)
    print(f"Updated last processed index to {total_records}. Kept all items in '{REDIS_KEY_CURR}'.")

with DAG(
    'drift_check_dag',
    default_args=default_args,
    description='Check data drift using Evidently AI and save HTML report',
    schedule=timedelta(days=7),
    catchup=False,
) as dag:

    drift_task = PythonOperator(
        task_id='run_evidently_drift_check',
        python_callable=check_data_drift,
    )

    drift_task
