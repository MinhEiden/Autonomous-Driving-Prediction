import os
import joblib
from data_loader import load_and_split_data
from model_trainer import RiskPredictor

def save_model(model, file_path: str):
    """
    Lưu trữ (cache) mô hình xuống file.
    """
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    joblib.dump(model, file_path)
    print(f"✅ Đã lưu mô hình thành công tại: {file_path}")

def main():
    # Đường dẫn đến file dataset
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Sửa lại đường dẫn tìm file csv nằm trong thư mục raw_data
    dataset_path = os.path.join(current_dir, "..", "raw_data", "merged_path_planning_data.csv")
    
    print("=== BƯỚC 1: TẢI VÀ CHIA DỮ LIỆU ===")
    if not os.path.exists(dataset_path):
        print(f"Không tìm thấy file tại {dataset_path}, đang thử tìm ở thư mục cha...")
        dataset_path = "raw_data/merged_path_planning_data.csv"
        
    X_train, X_val, X_test, y_train, y_val, y_test = load_and_split_data(dataset_path)

    print("\n=== BƯỚC 2: TỐI ƯU SIÊU THAM SỐ (OPTUNA) ===")
    predictor = RiskPredictor()
    best_params = predictor.optimize_hyperparameters(X_train, y_train, X_val, y_val, n_trials=100)
    
    print("\n=== BƯỚC 3: HUẤN LUYỆN MÔ HÌNH CUỐI CÙNG ===")
    model = predictor.train_final_model(X_train, y_train, best_params)
    
    print("\n=== BƯỚC 4: ĐÁNH GIÁ MÔ HÌNH TRÊN TẬP TEST ===")
    predictor.evaluate(X_test, y_test)
    
    features = [
        'vehicle_speed', 'preceding_vehicle_speed', 'distance',   
        'relative_speed_mps', 'TTC_s', 
        'vehicle_weight', 'vehicle_length', 'preceding_vehicle_weight', 
        'preceding_vehicle_length', 
        'lane', 
        'direction'
    ]
    predictor.print_feature_importance(feature_names=features)
    
    print("\n=== BƯỚC 5: CACHE MÔ HÌNH ===")
    model_save_path = os.path.join(current_dir, "saved_models", "xgb_risk_model.pkl")
    save_model(model, model_save_path)

if __name__ == "__main__":
    main()
