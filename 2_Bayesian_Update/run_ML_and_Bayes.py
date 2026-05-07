import os
import sys
import joblib
import pandas as pd


current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(os.path.join(parent_dir, '1_ML_Prediction'))
sys.path.append(os.path.join(parent_dir, '2_Bayesian_Update'))

from bayesian_risk import BayesianRiskUpdater

_bayes_updater = BayesianRiskUpdater()

def predict_risk(model, sensor_data: pd.DataFrame, env_data: dict) -> dict:
    """
    Dự đoán rủi ro kết hợp giữa mô hình học máy (XGBoost) và định lý Bayes.
    """
    base_risk = float(model.predict_proba(sensor_data)[0, 1])
    
    final_risk = _bayes_updater.update_risk(
        base_risk=base_risk, 
        env_data=env_data
    )
    
    return {
        'base_risk': base_risk,
        'final_risk': final_risk
    }


def main():
    model_path = os.path.join(parent_dir, "1_ML_Prediction", "saved_models", "xgb_risk_model.pkl")
    print(f"Loading ML Model from: {model_path} ...")
    loaded_model = joblib.load(model_path)
    
    
    current_sensor_data_1 = pd.DataFrame([{
        'vehicle_speed': 95.0,             
        'preceding_vehicle_speed': 50.0,   
        'distance': 5.5,                  
        'relative_speed_mps': 4.17,        
        'TTC_s': 1.0,                     
        'vehicle_weight': 1500.0,          
        'vehicle_length': 450.0,           
        'preceding_vehicle_weight': 2000.0,
        'preceding_vehicle_length': 500.0, 
        'lane': 2,                         
        'direction': 1                    
    }])
    
    current_env_data_1 = {
        'road_condition': 'snow covered',
        'precipitation_type': 'snow',
        'lighting_condition': 'twilight',
        'air_temperature': 20.0,
        'relative_humidity': 92.0,
        'wind_speed': 12.0,
        'precipitation_intensity': 6.5
    }
    
    # Chạy hệ thống
    result = predict_risk(
        model=loaded_model,
        sensor_data=current_sensor_data_1,
        env_data=current_env_data_1
    )
    
    print("\n" + "="*50)
    print(f"{'🚗 BÁO CÁO RỦI RO THỜI GIAN THỰC 🚗':^50}")
    print("="*50)
    print(f"Khoảng cách: {current_sensor_data_1['distance'][0]}m | TTC: {current_sensor_data_1['TTC_s'][0]}s")
    print(f"Mặt đường: {current_env_data_1['road_condition']} | Ánh sáng: {current_env_data_1['lighting_condition']}")
    print("-" * 50)
    print(f"1. Nhận định từ Cảm Biến (ML):     {result['base_risk']:.2%}")
    print(f"2. Cập nhật từ Môi trường (Bayes): {result['final_risk']:.2%}")
    
    if result['final_risk'] > 0.7:
        print("\n⚠️ CẢNH BÁO ĐỎ: Rủi ro cực cao, yêu cầu hệ thống Path Planning phanh khẩn cấp!")
    elif result['final_risk'] > 0.3:
        print("\n🚸 CẢNH BÁO VÀNG: Rủi ro tiềm ẩn, kích hoạt thuật toán tìm đường (A*) tránh vật cản.")
    else:
        print("\n✅ AN TOÀN: Tiếp tục duy trì quỹ đạo hiện tại.")
    print("="*50 + "\n")

if __name__ == "__main__":
    main()