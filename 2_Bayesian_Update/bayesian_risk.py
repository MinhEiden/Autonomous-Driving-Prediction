class BayesianRiskUpdater:
    """
    Lớp 2: Sử dụng Định lý Bayes (dạng Tỷ lệ cược - Odds) để cập nhật rủi ro cơ sở
    từ Machine Learning dựa trên Đa Biến Môi Trường chuẩn xác từ file CSV.
    """
    def __init__(self):
        self.precip_lr = {
            'clear': 1.0,     
            'rain': 1.5,      
            'snow': 2.0
        }

        self.road_lr = {
            'dry': 1.0,       
            'wet': 1.5,       
            'visible tracks': 1.5, 
            'snow covered': 2.5    
        }
        
    
        self.light_lr = {
            'daylight': 1.0,
            'twilight': 1.2,
            'night': 1.5
        }

    def update_risk(self, base_risk: float, env_data: dict) -> float:
        """
        Cập nhật rủi ro sử dụng công thức Bayes.
        """
       
        base_risk = max(0.01, min(0.99, base_risk))

        road_cond = str(env_data.get('road_condition', 'dry')).lower()
        precip_type = str(env_data.get('precipitation_type', 'clear')).lower()
        lighting = str(env_data.get('lighting_condition', 'daylight')).lower()
        
        temp = float(env_data.get('air_temperature', 20.0))
        humidity = float(env_data.get('relative_humidity', 50.0))
        wind_speed = float(env_data.get('wind_speed', 0.0))

        multiplier = 1.0
        multiplier *= self.road_lr.get(road_cond, 1.0)
        multiplier *= self.precip_lr.get(precip_type, 1.0)
        multiplier *= self.light_lr.get(lighting, 1.0)

        if temp < 3.0 and road_cond != 'dry':
            multiplier *= 1.4 
            
        if humidity > 90.0 and temp < 15.0:
            multiplier *= 1.4
            
        if wind_speed > 10.0:
            multiplier *= 1.3

        multiplier = min(multiplier, 5.0)

        
        prior_odds = base_risk / (1.0 - base_risk)
        
        posterior_odds = prior_odds * multiplier
        
        final_risk = posterior_odds / (1.0 + posterior_odds)

        return float(final_risk)