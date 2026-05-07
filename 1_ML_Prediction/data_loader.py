import pandas as pd
import numpy as np
from typing import Tuple

def load_and_split_data(filepath: str = "raw_data/merged_path_planning_data.csv") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Loads telemetry dataset, performs feature engineering, and splits into 
    Train, Validation, and Test sets based on unique session IDs.
    """
    print(f"Loading dataset from: {filepath} ...")
    df = pd.read_csv(filepath)
    
    # Sort chronologically by ID and timestamp
    df = df.sort_values(by=['ID', 'timestamp'])
    
    # Feature Engineering
    df['relative_speed_mps'] = df['vehicle_speed'] - df['preceding_vehicle_speed']
    df['TTC_s'] = np.where(
        df['relative_speed_mps'] > 0,
        df['distance'] / df['relative_speed_mps'],
        100.0
    )
    print("Features 'relative_speed_mps' and 'TTC_s' were successfully created.")
    
    features_for_ml = [
        'vehicle_speed', 'preceding_vehicle_speed', 'distance', 
        'relative_speed_mps', 'TTC_s', 
        'vehicle_weight', 
        'vehicle_length', 
        'preceding_vehicle_weight', 
        'preceding_vehicle_length',
        'lane', 
        'direction'
    ]
    target = 'y_risk'
    
    unique_ids = df['ID'].unique().tolist()
    np.random.seed(42)
    np.random.shuffle(unique_ids)
    
    n_ids = len(unique_ids)
    train_end = int(n_ids * 0.70)
    val_end = int(n_ids * 0.85)
    
    train_ids = unique_ids[:train_end]
    val_ids = unique_ids[train_end:val_end]
    test_ids = unique_ids[val_end:]
    
    df_train = df[df['ID'].isin(train_ids)]
    df_val = df[df['ID'].isin(val_ids)]
    df_test = df[df['ID'].isin(test_ids)]
    
    X_train = df_train[features_for_ml]
    y_train = df_train[target]
    X_val = df_val[features_for_ml]
    y_val = df_val[target]
    X_test = df_test[features_for_ml]
    y_test = df_test[target]
    
    print("\nDataset successfully split into Train, Validation, and Test sets by 'ID'.")
    print(f"Train split -> IDs: {len(train_ids)} | Rows: {len(df_train)}")
    print(f"Val split   -> IDs: {len(val_ids)} | Rows: {len(df_val)}")
    print(f"Test split  -> IDs: {len(test_ids)} | Rows: {len(df_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test
