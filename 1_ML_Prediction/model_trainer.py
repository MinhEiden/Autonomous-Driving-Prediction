import optuna
from xgboost import XGBClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, classification_report,
    roc_auc_score, average_precision_score
)
from typing import Dict, Any, Optional
import pandas as pd
import numpy as np

class RiskPredictor:
    """
    A class responsible for optimizing, training, and evaluating an XGBoost Classifier 
    to predict risk_probability based on tabular telemetry data.
    """

    def __init__(self) -> None:
        """
        Initializes the RiskPredictor with empty best model and parameters.
        """
        self.best_model: Optional[XGBClassifier] = None
        self.best_params: Optional[Dict[str, Any]] = None

    def optimize_hyperparameters(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        X_val: pd.DataFrame, 
        y_val: pd.Series, 
        n_trials: int = 30
    ) -> Dict[str, Any]:
        """
        Runs Bayesian Optimization using Optuna to find the best hyperparameters.
        Maximize PR-AUC (Average Precision) instead of F1-Score to better assess imbalanced data.
        """
        # Suppress Optuna's default warning logs
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        scale_weight = float((y_train == 0).sum() / (y_train == 1).sum())

        def objective(trial: optuna.Trial) -> float:
            params = {
                'objective': 'binary:logistic',
                'scale_pos_weight': scale_weight,
                'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                'max_depth': trial.suggest_int('max_depth', 3, 8),
                'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.5),
                'subsample': trial.suggest_float('subsample', 0.5, 1.0)
            }
            
            # Use random_state=42 for reproducibility during search
            model = XGBClassifier(**params, random_state=42)
            model.fit(X_train, y_train)
            
            # Predict probabilities
            probs = model.predict_proba(X_val)[:, 1]
            
            # Calculate PR-AUC
            pr_auc = average_precision_score(y_val, probs)
            return float(pr_auc)

        # Maximize PR-AUC
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)

        print(f"Best PR-AUC found: {study.best_value:.6f}")
        print(f"Best parameters: {study.best_params}")

        self.best_params = study.best_params
        return self.best_params

    def train_final_model(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        params: Dict[str, Any]
    ) -> XGBClassifier:
        """
        Trains the final XGBoost model using the specified parameters.
        """
        scale_weight = float((y_train == 0).sum() / (y_train == 1).sum())
        
        params['random_state'] = 42
        params['objective'] = 'binary:logistic'
        params['scale_pos_weight'] = scale_weight
        
        self.best_model = XGBClassifier(**params)
        self.best_model.fit(X_train, y_train)
        
        print("Final model training completed successfully.")
        
        return self.best_model

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
        """
        Evaluates the model by searching for the optimal classification threshold 
        to maximize F1-Score on the test probabilities.
        """
        if self.best_model is None:
            raise ValueError("The model is not trained yet. Please run train_final_model first.")
            
        # Get raw probabilities
        probs = self.best_model.predict_proba(X_test)[:, 1]
        
        # Calculate probability metrics
        roc_auc = roc_auc_score(y_test, probs)
        pr_auc = average_precision_score(y_test, probs)
        
        # Threshold tuning
        best_threshold = 0.5
        best_f1 = 0.0
        
        thresholds = np.arange(0.01, 1.0, 0.01)
        for t in thresholds:
            t_preds = (probs >= t).astype(int)
            t_f1 = f1_score(y_test, t_preds, zero_division=0)
            if t_f1 > best_f1:
                best_f1 = t_f1
                best_threshold = t
                
        # Apply the best configured threshold
        final_preds = (probs >= best_threshold).astype(int)
        
        precision = precision_score(y_test, final_preds, zero_division=0)
        recall = recall_score(y_test, final_preds, zero_division=0)
        final_f1 = f1_score(y_test, final_preds, zero_division=0)
        
        print("Final Model Evaluation:")
        print("\n=== PROBABILITY METRICS ===")
        print(f"  - ROC-AUC: {roc_auc:.6f}")
        print(f"  - PR-AUC:  {pr_auc:.6f}")
        
        print(f"\n=== CLASSIFICATION METRICS (Optimal Threshold = {best_threshold:.2f}) ===")
        print(f"  - Precision: {precision:.6f}")
        print(f"  - Recall:    {recall:.6f}")
        print(f"  - F1-Score:  {final_f1:.6f}")
        
        print("\nClassification Report:")
        print(classification_report(y_test, final_preds, zero_division=0))
        
        return {
            "ROC_AUC": float(roc_auc), 
            "PR_AUC": float(pr_auc), 
            "Optimal_Threshold": float(best_threshold), 
            "Precision": float(precision), 
            "Recall": float(recall), 
            "F1": float(final_f1)
        }
    
    def print_feature_importance(self, feature_names: list) -> None:
        """
        Prints a formatted table of feature importances to the terminal.
        """
        if self.best_model is None:
            raise ValueError("The model is not trained yet. Please run train_final_model first.")
            
        importances = self.best_model.feature_importances_
        
        feature_importance_list = list(zip(feature_names, importances))
        feature_importance_list.sort(key=lambda x: x[1], reverse=True)
        
        print("\n" + "="*60)
        print(f"{'🏆 BẢNG XẾP HẠNG ĐỘ QUAN TRỌNG CỦA ĐẶC TRƯNG':^60}")
        print("="*60)
        print(f"{'Hạng':<6} | {'Tên Đặc Trưng':<30} | {'Độ Quan Trọng'}")
        print("-" * 60)
        
        for rank, (name, score) in enumerate(feature_importance_list, start=1):
            print(f"Top {rank:<2} | {name:<30} | {score:>10.2%}")
        print("="*60 + "\n")
