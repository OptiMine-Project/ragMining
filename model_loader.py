"""
Model Loader for Mining AI Models
Loads all pre-trained models and encoders at startup
"""
import pickle
import json
import joblib
import os
from pathlib import Path

class ModelLoader:
    def __init__(self, models_path='Hasil Model'):
        self.models_path = Path(__file__).parent / models_path
        self.models_forecast = {}
        self.models_classification = {}
        self.efcap_model = None
        self.efcap_encoders = {}
        self.prodplan_model = None
        self.prodplan_encoders = {}
        self.feature_forecast = {}
        
    def load_all(self):
        """Load all models and encoders"""
        print("🔄 Loading AI models...")
        
        try:
            self._load_weather_forecast_models()
            self._load_weather_classification_models()
            self._load_effective_capacity_model()
            self._load_production_plan_model()
            self._load_feature_config()
            
            print("✅ All models loaded successfully!")
            return True
        except Exception as e:
            print(f"❌ Error loading models: {str(e)}")
            raise
    
    def _load_weather_forecast_models(self):
        """Load weather forecast models (4 XGBoost models)"""
        print("  → Loading weather forecast models...")
        
        forecast_files = [
            'forecast_weather_xgboost_rainfall_mm.pkl',
            'forecast_weather_xgboost_temperature_c.pkl',
            'forecast_weather_xgboost_humidity_pct.pkl',
            'forecast_weather_xgboost_wind_speed_kmh.pkl'
        ]
        
        for filename in forecast_files:
            file_path = self.models_path / filename
            if file_path.exists():
                with open(file_path, 'rb') as f:
                    model = pickle.load(f)
                # Extract target name from filename
                target = filename.replace('forecast_weather_xgboost_', '').replace('.pkl', '')
                self.models_forecast[target] = model
                print(f"    ✓ Loaded {target}")
            else:
                print(f"    ⚠ Model not found: {filename}")
        
        print(f"  ✅ Loaded {len(self.models_forecast)} forecast models")
    
    def _load_weather_classification_models(self):
        """Load weather classification model (CatBoost)"""
        print("  → Loading weather classification model...")
        
        model_file = self.models_path / 'xgb_weather_classification.pkl'
        if model_file.exists():
            with open(model_file, 'rb') as f:
                self.models_classification = pickle.load(f)
            print("  ✅ Loaded weather classification model")
        else:
            print("  ⚠ Weather classification model not found")
    
    def _load_effective_capacity_model(self):
        """Load effective capacity prediction model and encoders"""
        print("  → Loading effective capacity model...")
        
        # Load model
        model_file = self.models_path / 'effcap_ranfor_regression.pkl'
        if model_file.exists():
            with open(model_file, 'rb') as f:
                self.efcap_model = pickle.load(f)
            print("    ✓ Loaded capacity model")
        
        # Load encoders
        encoder_file = self.models_path / 'encoders_efcap.pkl'
        if encoder_file.exists():
            self.efcap_encoders = joblib.load(encoder_file)
            print(f"    ✓ Loaded {len(self.efcap_encoders)} encoders")
        
        print("  ✅ Loaded effective capacity model")
    
    def _load_production_plan_model(self):
        """Load production plan prediction model and encoders"""
        print("  → Loading production plan model...")
        
        # Load model
        model_file = self.models_path / 'model_production_plan.pkl'
        if model_file.exists():
            self.prodplan_model = joblib.load(model_file)
            print("    ✓ Loaded production model")
        
        # Load encoders
        encoder_file = self.models_path / 'encoders_prodplan.pkl'
        if encoder_file.exists():
            self.prodplan_encoders = joblib.load(encoder_file)
            print(f"    ✓ Loaded {len(self.prodplan_encoders)} encoders")
        
        print("  ✅ Loaded production plan model")
    
    def _load_feature_config(self):
        """Load feature configuration for forecasting"""
        print("  → Loading feature configuration...")
        
        config_file = self.models_path / 'feature_forecast.json'
        if config_file.exists():
            with open(config_file) as f:
                self.feature_forecast = json.load(f)
            print("  ✅ Loaded feature configuration")
        else:
            print("  ⚠ Feature config not found, using default features")
            # Set default features if config not found
            self.feature_forecast = {
                "rainfall_mm": ["mine_id_enc", "month", "week", "dayofyear"],
                "temperature_c": ["mine_id_enc", "month", "week", "dayofyear"],
                "humidity_pct": ["mine_id_enc", "month", "week", "dayofyear"],
                "wind_speed_kmh": ["mine_id_enc", "month", "week", "dayofyear"]
            }
    
    def get_model_info(self):
        """Get information about loaded models"""
        return {
            "weather_forecast_models": list(self.models_forecast.keys()),
            "weather_classification_loaded": self.models_classification is not None,
            "effective_capacity_loaded": self.efcap_model is not None,
            "production_plan_loaded": self.prodplan_model is not None,
            "total_models": len(self.models_forecast) + 3
        }

# Global model loader instance
model_loader = ModelLoader()
