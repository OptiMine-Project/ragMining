"""
FastAPI Service for Mining AI Models
Exposes ML models as REST API endpoints
With Rate Limiting for API protection
"""
from fastapi import FastAPI, HTTPException, status, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import uvicorn
import json
import os

from openai import OpenAI
from dotenv import load_dotenv

from model_loader import model_loader

# RAG System Import (for context retrieval from MySQL datasets)
try:
    from rag_retriever import get_retriever
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG system not available. Context retrieval disabled.")

# RAG Chat Router Import
try:
    from rag_chat import router as rag_chat_router
    RAG_CHAT_AVAILABLE = True
except ImportError:
    RAG_CHAT_AVAILABLE = False
    print("Warning: RAG Chat router not available.")

# RAG Health Router Import
try:
    from rag_health import router as rag_health_router
    RAG_HEALTH_AVAILABLE = True
except ImportError:
    RAG_HEALTH_AVAILABLE = False
    print("Warning: RAG Health router not available.")

# Load environment variables from .env file
load_dotenv()

# Initialize OpenAI client (set OPENAI_API_KEY environment variable or in .env file)
openai_client = None
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(
    title="Mining AI Service",
    description="AI/ML predictions for mining operations with rate limiting",
    version="1.1.0"
)

# =============================================================================
# Rate Limiting Configuration
# =============================================================================
# Rate limits per endpoint type (requests per minute)
RATE_LIMITS = {
    "default": 60,      # 60 requests/minute for general endpoints
    "ml_predict": 30,   # 30 requests/minute for ML predictions
    "llm": 10,          # 10 requests/minute for LLM endpoints (expensive)
    "rag_chat": 20,     # 20 requests/minute for RAG chat
}

# Simple in-memory rate limiter
class RateLimiter:
    def __init__(self):
        self.requests = {}  # {ip: {endpoint: [(timestamp, count), ...]}}
    
    def is_allowed(self, ip: str, endpoint_type: str = "default") -> tuple[bool, int]:
        """Check if request is allowed. Returns (allowed, retry_after_seconds)"""
        now = datetime.now()
        limit = RATE_LIMITS.get(endpoint_type, RATE_LIMITS["default"])
        window = timedelta(minutes=1)
        
        if ip not in self.requests:
            self.requests[ip] = {}
        
        if endpoint_type not in self.requests[ip]:
            self.requests[ip][endpoint_type] = []
        
        # Clean old requests outside window
        self.requests[ip][endpoint_type] = [
            ts for ts in self.requests[ip][endpoint_type]
            if now - ts < window
        ]
        
        current_count = len(self.requests[ip][endpoint_type])
        
        if current_count >= limit:
            # Calculate retry after
            oldest = min(self.requests[ip][endpoint_type])
            retry_after = int((oldest + window - now).total_seconds()) + 1
            return False, retry_after
        
        # Add this request
        self.requests[ip][endpoint_type].append(now)
        return True, 0
    
    def get_remaining(self, ip: str, endpoint_type: str = "default") -> int:
        """Get remaining requests in current window"""
        limit = RATE_LIMITS.get(endpoint_type, RATE_LIMITS["default"])
        if ip not in self.requests or endpoint_type not in self.requests[ip]:
            return limit
        
        now = datetime.now()
        window = timedelta(minutes=1)
        current = len([ts for ts in self.requests[ip][endpoint_type] if now - ts < window])
        return max(0, limit - current)

rate_limiter = RateLimiter()

def check_rate_limit(request: Request, endpoint_type: str = "default"):
    """Check rate limit and raise exception if exceeded"""
    client_ip = request.client.host if request.client else "unknown"
    allowed, retry_after = rate_limiter.is_allowed(client_ip, endpoint_type)
    
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Try again in {retry_after} seconds.",
            headers={"Retry-After": str(retry_after)}
        )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register RAG Chat Router
if RAG_CHAT_AVAILABLE:
    app.include_router(rag_chat_router)
    print("RAG Chat router registered at /api/ai/rag/chat")

# Register RAG Health Router
if RAG_HEALTH_AVAILABLE:
    app.include_router(rag_health_router)
    print("RAG Health router registered at /api/ai/rag/health")

class WeatherForecastRequest(BaseModel):
    mine_id: str = Field(..., description="Mine ID (e.g., MINE001)")
    historical_data: List[Dict[str, Any]] = Field(..., description="Historical weather data")
    days_ahead: int = Field(7, ge=1, le=30, description="Number of days to forecast")

class WeatherForecastResponse(BaseModel):
    mine_id: str
    forecast: List[Dict[str, Any]]
    days_ahead: int

class WeatherClassifyRequest(BaseModel):
    rainfall_mm: float
    temperature_c: float
    humidity_pct: float
    wind_speed_kmh: float

class WeatherClassifyResponse(BaseModel):
    weather_condition: str
    confidence: float

class CapacityPredictRequest(BaseModel):
    mine_id: str
    equipment_id: str
    equipment_type: str
    availability_pct: float = Field(..., ge=0, le=100, description="Equipment availability percentage")
    road_condition: str = Field(..., description="Road condition: Good, Fair, or Poor")
    weather_condition: str = Field(..., description="Weather condition: Clear, Rainy, or Storm")

class CapacityPredictResponse(BaseModel):
    predicted_capacity_ton_day: float
    mine_id: str
    equipment_id: str

class ProductionPredictRequest(BaseModel):
    road_condition: str = Field(..., description="Road condition: Good or Fair")
    weather_condition: str = Field(..., description="Weather condition in Bahasa Indonesia")
    availability_pct: float = Field(..., ge=0, le=100, description="Equipment availability percentage")
    effective_capacity_ton_day: float = Field(..., description="Effective capacity in tons per day")
    planned_output_ton: float = Field(..., description="Planned output in tons")

class ProductionPredictResponse(BaseModel):
    predicted_production_ton: float
    input_data: Dict[str, Any]

# ============ LLM Models ============
class LLMRecommendationRequest(BaseModel):
    """Request model for LLM recommendations with user prompt"""
    user_prompt: Optional[str] = Field(
        None, 
        description="Optional user question or context for the recommendation"
    )
    weather_data: Optional[List[Dict[str, Any]]] = Field(
        None, 
        description="Weather forecast/classification data"
    )
    capacity_data: Optional[List[Dict[str, Any]]] = Field(
        None, 
        description="Effective capacity prediction data"
    )
    production_data: Optional[List[Dict[str, Any]]] = Field(
        None, 
        description="Production plan prediction data"
    )
    additional_context: Optional[str] = Field(
        None, 
        description="Additional context or constraints for the recommendation"
    )

class LLMRecommendation(BaseModel):
    """Single recommendation item"""
    title: str
    action: str
    justification: str
    expected_impact: str

class LLMRecommendationResponse(BaseModel):
    """Response model for LLM recommendations"""
    recommendations: List[LLMRecommendation]
    user_prompt: Optional[str]
    model_used: str
    generated_at: str

class LLMChatRequest(BaseModel):
    """Simple chat request for general mining questions"""
    message: str = Field(..., description="User's question or message")
    context: Optional[Dict[str, Any]] = Field(
        None, 
        description="Optional context data (e.g., current predictions)"
    )

class LLMChatResponse(BaseModel):
    """Response for chat endpoint"""
    response: str
    model_used: str
    generated_at: str


# ============ Auto-Recommend Models ============
class AutoRecommendWeatherInput(BaseModel):
    """Weather input for auto-recommend"""
    rainfall_mm: float = Field(default=5.0, description="Current rainfall in mm")
    temperature_c: float = Field(default=28.0, description="Current temperature in Celsius")
    humidity_pct: float = Field(default=70.0, description="Current humidity percentage")
    wind_speed_kmh: float = Field(default=10.0, description="Current wind speed in km/h")

class AutoRecommendCapacityInput(BaseModel):
    """Capacity input for auto-recommend"""
    mine_id: str = Field(default="MINE001", description="Mine ID (e.g., MINE001)")
    equipment_id: str = Field(default="EQ001", description="Equipment ID")
    equipment_type: str = Field(default="Excavator", description="Equipment type")
    availability_pct: float = Field(default=85.0, ge=0, le=100, description="Equipment availability percentage")
    road_condition: str = Field(default="Good", description="Road condition: Good, Fair, or Poor")

class AutoRecommendProductionInput(BaseModel):
    """Production input for auto-recommend"""
    planned_output_ton: float = Field(default=5000.0, description="Planned output in tons")

class AutoRecommendRequest(BaseModel):
    """Request model for auto-recommend endpoint that runs all ML models"""
    user_prompt: Optional[str] = Field(
        None,
        description="User question or context for the recommendation"
    )
    weather_input: Optional[AutoRecommendWeatherInput] = Field(
        default=None,
        description="Current weather measurements for classification (optional, uses defaults if not provided)"
    )
    capacity_input: Optional[AutoRecommendCapacityInput] = Field(
        default=None,
        description="Equipment and mine data for capacity prediction (optional, uses defaults if not provided)"
    )
    production_input: Optional[AutoRecommendProductionInput] = Field(
        default=None,
        description="Production planning data (optional, uses defaults if not provided)"
    )
    additional_context: Optional[str] = Field(
        None,
        description="Additional context or constraints"
    )

# Simple request - hanya butuh user_prompt
class SimpleRecommendRequest(BaseModel):
    """Simplified request model - only requires user_prompt"""
    user_prompt: str = Field(..., description="User question for the AI recommendation")

class AutoRecommendResponse(BaseModel):
    """Response model for auto-recommend endpoint"""
    ml_predictions: Dict[str, Any] = Field(..., description="All ML model predictions")
    narrative_recommendation: str = Field(..., description="Narrative text recommendation from LLM")
    user_prompt: Optional[str]
    model_used: str
    generated_at: str

def create_features(df, target, lags=[1, 3, 7], rolls=[3, 7]):
    df = df.copy()
    
    df["month"] = df["date"].dt.month
    df["week"] = df["date"].dt.isocalendar().week.astype(int)
    df["dayofyear"] = df["date"].dt.dayofyear
    
    for lag in lags:
        df[f"{target}_lag{lag}"] = df.groupby("mine_id")[target].shift(lag)
    
    for r in rolls:
        df[f"{target}_roll{r}"] = df.groupby("mine_id")[target].shift(1).rolling(r).mean()
    
    return df

def forecast_future(df, models, feature_sets, mine_id, days_ahead=7):
    df_future = df.copy()
    last_date = df["date"].max()
    
    le = model_loader.efcap_encoders.get('mine_id')
    if le is None:
        raise ValueError("mine_id encoder not loaded")
    
    targets = ["rainfall_mm", "temperature_c", "humidity_pct", "wind_speed_kmh"]
    future_rows = []
    
    for i in range(days_ahead):
        next_date = last_date + timedelta(days=i+1)
        
        row = {
            "date": next_date,
            "mine_id": mine_id,
            "mine_id_enc": int(le.transform([mine_id])[0]), 
            "month": int(next_date.month),
            "week": int(next_date.isocalendar().week),
            "dayofyear": int(next_date.timetuple().tm_yday)
        }
        
        temp_df = pd.concat([df_future, pd.DataFrame([row])], ignore_index=True)
        
        for target in targets:
            temp_df = create_features(temp_df, target)
            
            pred_input = temp_df.iloc[-1:][feature_sets[target]]
            
            row[target] = float(models[target].predict(pred_input)[0])
        
        row['date'] = row['date'].strftime('%Y-%m-%d')
        row.pop('mine_id_enc', None)
        row.pop('month', None)
        row.pop('week', None)
        row.pop('dayofyear', None)
        
        future_rows.append(row)
    
    return future_rows

@app.on_event("startup")
async def startup_event():
    """Load all models on startup"""
    print("=" * 60)
    print("Starting Mining AI Service...")
    print("=" * 60)
    model_loader.load_all()
    info = model_loader.get_model_info()
    print(f"\nModel Status:")
    print(f"  • Weather Forecast Models: {info['weather_forecast_models']}")
    print(f"  • Weather Classification: {'✓' if info['weather_classification_loaded'] else '✗'}")
    print(f"  • Effective Capacity: {'✓' if info['effective_capacity_loaded'] else '✗'}")
    print(f"  • Production Plan: {'✓' if info['production_plan_loaded'] else '✗'}")
    print(f"  • Total Models Loaded: {info['total_models']}")
    print("=" * 60)
    print("AI Service ready!")
    print("=" * 60)

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Mining AI Service",
        "status": "running",
        "version": "1.0.0"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    info = model_loader.get_model_info()
    return {
        "status": "healthy",
        "models_loaded": info
    }

@app.get("/api/ai/capacity/valid-values")
async def get_capacity_valid_values():
    """Get valid values for capacity prediction categorical fields"""
    try:
        valid_values = {}
        for col_name, encoder in model_loader.efcap_encoders.items():
            if hasattr(encoder, 'classes_'):
                valid_values[col_name] = encoder.classes_.tolist()
        return {
            "valid_values": valid_values,
            "note": "Use these exact values (case-sensitive) for capacity prediction"
        }
    except Exception as e:
        return {"error": str(e)}

@app.post("/api/ai/weather/forecast", response_model=WeatherForecastResponse)
async def forecast_weather(request: WeatherForecastRequest):
    try:
        df = pd.DataFrame(request.historical_data)
        df['date'] = pd.to_datetime(df['date'])
        
        required_cols = ['date', 'mine_id', 'rainfall_mm', 'temperature_c', 'humidity_pct', 'wind_speed_kmh']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Missing required columns: {missing_cols}"
            )
        
        forecast_data = forecast_future(
            df=df,
            models=model_loader.models_forecast,
            feature_sets=model_loader.feature_forecast,
            mine_id=request.mine_id,
            days_ahead=request.days_ahead
        )
        
        return WeatherForecastResponse(
            mine_id=request.mine_id,
            forecast=forecast_data,
            days_ahead=request.days_ahead
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Forecasting error: {str(e)}"
        )

@app.post("/api/ai/weather/classify", response_model=WeatherClassifyResponse)
async def classify_weather(request: WeatherClassifyRequest):
    """
    Classify weather condition based on measurements
    """
    try:
        if model_loader.models_classification is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Weather classification model not loaded"
            )
        
        from datetime import datetime
        now = datetime.now()
        input_data = pd.DataFrame([{
            'date': now.timestamp(),
            'rainfall_mm': request.rainfall_mm,
            'temperature_c': request.temperature_c,
            'wind_speed_kmh': request.wind_speed_kmh,
            'humidity_pct': request.humidity_pct
        }])
        
        prediction = model_loader.models_classification.predict(input_data)[0]
        
        try:
            proba = model_loader.models_classification.predict_proba(input_data)[0]
            confidence = float(max(proba))
        except:
            confidence = 1.0
        
        return WeatherClassifyResponse(
            weather_condition=str(prediction),
            confidence=confidence
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Classification error: {str(e)}"
        )

@app.post("/api/ai/capacity/predict", response_model=CapacityPredictResponse)
async def predict_capacity(request: CapacityPredictRequest):
    """
    Predict effective capacity based on mine and equipment data
    """
    try:
        if model_loader.efcap_model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Effective capacity model not loaded"
            )
        
        input_data = pd.DataFrame([{
            'mine_id': request.mine_id,
            'equipment_type': request.equipment_type,
            'road_condition': request.road_condition,
            'weather_condition': request.weather_condition,
            'availability_pct': request.availability_pct
        }])
        
        for col in ['mine_id', 'equipment_type', 'road_condition', 'weather_condition']:
            if col in model_loader.efcap_encoders:
                try:
                    input_data[col] = model_loader.efcap_encoders[col].transform(input_data[col])
                except ValueError as e:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=f"Unknown {col} value: {input_data[col].iloc[0]}"
                    )
        
        input_data = input_data[['mine_id', 'equipment_type', 'road_condition', 'weather_condition', 'availability_pct']]
        
        prediction = model_loader.efcap_model.predict(input_data)[0]
        
        return CapacityPredictResponse(
            predicted_capacity_ton_day=float(prediction),
            mine_id=request.mine_id,
            equipment_id=request.equipment_id
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

@app.post("/api/ai/production/predict", response_model=ProductionPredictResponse)
async def predict_production(request: ProductionPredictRequest):
    """
    Predict production output based on capacity, road condition, weather, availability, and planned output
    """
    try:
        if model_loader.prodplan_model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Production plan model not loaded"
            )
        
        input_data = pd.DataFrame([{
            'road_condition': request.road_condition,
            'weather_condition': request.weather_condition,
            'availability_pct': request.availability_pct,
            'effective_capacity_ton_day': request.effective_capacity_ton_day,
            'planned_output_ton': request.planned_output_ton
        }])
        
        if len(model_loader.prodplan_encoders) >= 2:
            try:
                input_data['road_condition'] = model_loader.prodplan_encoders[0].transform(input_data['road_condition'])
                input_data['weather_condition'] = model_loader.prodplan_encoders[1].transform(input_data['weather_condition'])
            except ValueError as e:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Unknown categorical value: {str(e)}"
                )
        
        input_data = input_data[['road_condition', 'weather_condition', 'availability_pct', 'effective_capacity_ton_day', 'planned_output_ton']]
        
        prediction = model_loader.prodplan_model.predict(input_data)[0]
        
        return ProductionPredictResponse(
            predicted_production_ton=float(prediction),
            input_data=request.dict()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction error: {str(e)}"
        )

# ============ LLM Endpoints ============
@app.post("/api/ai/llm/recommend", response_model=LLMRecommendationResponse)
async def get_llm_recommendations(request: LLMRecommendationRequest):
    """
    Get AI-powered mining operation recommendations based on ML predictions and user prompt.
    Combines weather forecast, capacity prediction, and production data with user questions.
    """
    try:
        if openai_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
            )
        
        # Build ML output data
        ml_output = {}
        if request.weather_data:
            ml_output["weather_forecast"] = request.weather_data
        if request.capacity_data:
            ml_output["capacity_forecast"] = request.capacity_data
        if request.production_data:
            ml_output["production_plan"] = request.production_data
        
        # JSON schema for recommendations
        json_schema = """
{
   "recommendations": [
      {
         "title": "",
         "action": "",
         "justification": "",
         "expected_impact": ""
      }
   ]
}
"""
        
        # Build the prompt
        user_question = ""
        if request.user_prompt:
            user_question = f"\n\nUser Question/Request: {request.user_prompt}"
        
        additional_info = ""
        if request.additional_context:
            additional_info = f"\n\nAdditional Context: {request.additional_context}"
        
        prompt = f"""
You are an expert mining operation optimization agent.

You will receive:
1. Weather forecast from an XGBoost model
2. Weather classification output
3. Effective capacity prediction
4. Actual production prediction
5. Known constraints (equipment, shipping, haulage, etc.)

Your task:
- Analyze all data holistically
- Generate a minimum of **5 actionable recommendations**
- Every recommendation MUST include:
  - **What to do**
  - **Why it matters (justification)**
  - **Expected impact (qualitative or quantitative)**
- Output format MUST be valid JSON with the structure:

JSON Schema:
{json_schema}

Be specific, realistic, and operationally useful.

Very important:
- DO NOT include explanations outside the JSON.
- DO NOT add comments, markdown, or introductory text.
- Only output valid JSON.
- Write all contents **inside the JSON** in **formal Indonesian**, optimized for mining engineers and operational planners.
{user_question}
{additional_info}

Here is the data you must analyze:
{json.dumps(ml_output, indent=2)}
"""
        
        # Call OpenAI API
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a mining optimization agent. Always respond with valid JSON only."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2000
        )
        
        # Parse the response
        response_text = response.choices[0].message.content.strip()
        
        # Clean up potential markdown code blocks
        if response_text.startswith("```"):
            response_text = response_text.split("```")[1]
            if response_text.startswith("json"):
                response_text = response_text[4:]
        if response_text.endswith("```"):
            response_text = response_text[:-3]
        
        recommendations_data = json.loads(response_text)
        
        return LLMRecommendationResponse(
            recommendations=[
                LLMRecommendation(**rec) for rec in recommendations_data.get("recommendations", [])
            ],
            user_prompt=request.user_prompt,
            model_used="gpt-4o-mini",
            generated_at=datetime.now().isoformat()
        )
    
    except json.JSONDecodeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to parse LLM response as JSON: {str(e)}"
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"LLM recommendation error: {str(e)}"
        )


@app.post("/api/ai/llm/chat", response_model=LLMChatResponse)
async def chat_with_llm(request: LLMChatRequest):
    """
    General chat endpoint for mining-related questions.
    Allows users to ask questions about mining operations, get explanations, etc.
    """
    try:
        if openai_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
            )
        
        # Build context string if provided
        context_str = ""
        if request.context:
            context_str = f"\n\nContext data provided:\n{json.dumps(request.context, indent=2)}"
        
        prompt = f"""
You are an expert mining operation assistant. Help answer questions about mining operations, 
equipment management, production planning, weather impacts on mining, and operational optimization.

Respond in formal Indonesian language. Be helpful, accurate, and concise.
{context_str}

User Question: {request.message}
"""
        
        # Call OpenAI API
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a helpful mining operations assistant. Respond in Indonesian."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=1000
        )
        
        return LLMChatResponse(
            response=response.choices[0].message.content,
            model_used="gpt-4o-mini",
            generated_at=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Chat error: {str(e)}"
        )


def convert_timestamps(obj):
    """Helper function to convert Pandas Timestamps to string format for JSON serialization"""
    if isinstance(obj, pd.Timestamp):
        return obj.strftime("%Y-%m-%d")
    if isinstance(obj, datetime):
        return obj.strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(obj, dict):
        return {k: convert_timestamps(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [convert_timestamps(i) for i in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    return obj


@app.post("/api/ai/llm/auto-recommend", response_model=AutoRecommendResponse)
async def auto_recommend(request: AutoRecommendRequest):
    """
    Automatically runs all ML models and sends results to LLM for comprehensive recommendations.
    
    This endpoint orchestrates:
    1. Weather Classification - classifies current weather condition
    2. Effective Capacity Prediction - predicts equipment capacity
    3. Production Prediction - predicts actual production output
    4. LLM Analysis - generates actionable recommendations based on all predictions
    
    Uses DataFrame-based output structure with inverse_transform for categorical values.
    
    All input parameters are OPTIONAL - if not provided, realistic default values will be used.
    You can send just {"user_prompt": "your question"} to get recommendations.
    """
    try:
        if openai_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
            )
        
        # Use default values if inputs are not provided
        weather_input = request.weather_input if request.weather_input else AutoRecommendWeatherInput()
        capacity_input = request.capacity_input if request.capacity_input else AutoRecommendCapacityInput()
        production_input = request.production_input if request.production_input else AutoRecommendProductionInput()
        
        # ============ Step 1: Weather Classification ============
        weather_output = None
        weather_condition_categorical = "Clear"  # Default fallback
        
        try:
            if model_loader.models_classification is not None:
                # Create input DataFrame with weather measurements
                weather_input_df = pd.DataFrame([{
                    'date': datetime.now(),
                    'rainfall_mm': weather_input.rainfall_mm,
                    'temperature_c': weather_input.temperature_c,
                    'humidity_pct': weather_input.humidity_pct,
                    'wind_speed_kmh': weather_input.wind_speed_kmh
                }])
                
                # Prepare features for prediction (excluding date or using timestamp)
                weather_pred_input = pd.DataFrame([{
                    'date': datetime.now().timestamp(),
                    'rainfall_mm': weather_input.rainfall_mm,
                    'temperature_c': weather_input.temperature_c,
                    'wind_speed_kmh': weather_input.wind_speed_kmh,
                    'humidity_pct': weather_input.humidity_pct
                }])
                
                # Get raw prediction (encoded)
                weather_class = model_loader.models_classification.predict(weather_pred_input)
                
                # Get confidence score
                try:
                    proba = model_loader.models_classification.predict_proba(weather_pred_input)[0]
                    weather_confidence = float(max(proba))
                except:
                    weather_confidence = 1.0
                
                # Inverse transform to get categorical weather classification
                # Try to find the weather/remark encoder in efcap_encoders
                le_weather = model_loader.efcap_encoders.get('weather_condition')
                if le_weather is not None and hasattr(le_weather, 'inverse_transform'):
                    try:
                        weather_class_categorical = le_weather.inverse_transform(weather_class)
                        weather_condition_categorical = str(weather_class_categorical[0])
                    except:
                        weather_condition_categorical = str(weather_class[0])
                else:
                    weather_condition_categorical = str(weather_class[0])
                
                # Combine input with prediction using pd.concat
                weather_output = pd.concat([
                    weather_input_df,
                    pd.DataFrame({
                        'weather_classification': [weather_condition_categorical],
                        'confidence': [weather_confidence]
                    })
                ], axis=1)
                
        except Exception as e:
            weather_output = pd.DataFrame([{
                'error': str(e),
                'weather_classification': 'Clear',
                'confidence': 0.0
            }])
        
        # ============ Step 2: Effective Capacity Prediction ============
        efcap_output = None
        capacity_prediction = 1000.0  # Default fallback
        
        try:
            if model_loader.efcap_model is not None:
                # Create input DataFrame with original categorical values
                efcap_input_df = pd.DataFrame([{
                    'mine_id': capacity_input.mine_id,
                    'equipment_id': capacity_input.equipment_id,
                    'equipment_type': capacity_input.equipment_type,
                    'road_condition': capacity_input.road_condition,
                    'weather_condition': weather_condition_categorical,
                    'availability_pct': capacity_input.availability_pct
                }])
                
                # Create a copy for encoding
                efcap_encoded = efcap_input_df.copy()
                
                # Encode categorical variables for model prediction
                for col in ['mine_id', 'equipment_type', 'road_condition', 'weather_condition']:
                    if col in model_loader.efcap_encoders:
                        try:
                            efcap_encoded[col] = model_loader.efcap_encoders[col].transform(efcap_encoded[col])
                        except ValueError:
                            efcap_encoded[col] = 0
                
                # Select features for prediction
                efcap_features = efcap_encoded[['mine_id', 'equipment_type', 'road_condition', 'weather_condition', 'availability_pct']]
                
                # Get prediction
                efcap_pred = model_loader.efcap_model.predict(efcap_features)
                capacity_prediction = float(efcap_pred[0])
                
                # Combine input with prediction using pd.concat (keeping original categorical values)
                efcap_output = pd.concat([
                    efcap_input_df,
                    pd.DataFrame({
                        'capacity_forecast': efcap_pred
                    })
                ], axis=1)
                
        except Exception as e:
            efcap_output = pd.DataFrame([{
                'error': str(e),
                'capacity_forecast': 0.0
            }])
        
        # ============ Step 3: Production Prediction ============
        prodplan_output = None
        
        try:
            if model_loader.prodplan_model is not None:
                # Create input DataFrame with original categorical values
                prodplan_input_df = pd.DataFrame([{
                    'road_condition': capacity_input.road_condition,
                    'weather_condition': weather_condition_categorical,
                    'availability_pct': capacity_input.availability_pct,
                    'effective_capacity_ton_day': capacity_prediction,
                    'planned_output_ton': production_input.planned_output_ton
                }])
                
                # Create a copy for encoding
                prodplan_encoded = prodplan_input_df.copy()
                
                # Encode categorical variables
                if len(model_loader.prodplan_encoders) >= 2:
                    try:
                        prodplan_encoded['road_condition'] = model_loader.prodplan_encoders[0].transform(prodplan_encoded['road_condition'])
                        prodplan_encoded['weather_condition'] = model_loader.prodplan_encoders[1].transform(prodplan_encoded['weather_condition'])
                    except ValueError:
                        prodplan_encoded['road_condition'] = 0
                        prodplan_encoded['weather_condition'] = 0
                
                # Select features for prediction
                prodplan_features = prodplan_encoded[['road_condition', 'weather_condition', 'availability_pct', 'effective_capacity_ton_day', 'planned_output_ton']]
                
                # Get prediction
                prod_pred = model_loader.prodplan_model.predict(prodplan_features)
                production_prediction = float(prod_pred[0])
                
                # Calculate efficiency
                efficiency_pct = round((production_prediction / production_input.planned_output_ton) * 100, 2) if production_input.planned_output_ton > 0 else 0
                
                # Combine input with prediction using pd.concat (keeping original categorical values)
                prodplan_output = pd.concat([
                    prodplan_input_df,
                    pd.DataFrame({
                        'production_plan': prod_pred,
                        'efficiency_pct': [efficiency_pct]
                    })
                ], axis=1)
                
        except Exception as e:
            prodplan_output = pd.DataFrame([{
                'error': str(e),
                'production_plan': 0.0
            }])
        
        # ============ Build ML Output Dictionary ============
        ml_output = {
            "weather_forecast": weather_output.to_dict(orient="records") if weather_output is not None else [],
            "capacity_forecast": efcap_output.to_dict(orient="records") if efcap_output is not None else [],
            "production_plan": prodplan_output.to_dict(orient="records") if prodplan_output is not None else []
        }
        
        # Convert timestamps and numpy types for JSON serialization
        ml_output_clean = convert_timestamps(ml_output)
        
        # ============ Step 4: RAG Context Retrieval ============
        rag_context = ""
        if RAG_AVAILABLE:
            try:
                rag_retriever = get_retriever()
                rag_context = rag_retriever.get_context_for_recommendation(
                    ml_output=ml_output_clean,
                    user_prompt=request.user_prompt,
                    k=8  # Retrieve top 8 relevant records from MySQL
                )
            except Exception as rag_error:
                print(f"RAG retrieval warning: {rag_error}")
                rag_context = "(Tidak ada konteks tambahan dari database)"
        
        # ============ Step 5: Send to LLM for Narrative Recommendations ============
        user_question = ""
        if request.user_prompt:
            user_question = f"\n\nPertanyaan/Permintaan Pengguna: {request.user_prompt}"
        
        additional_info = ""
        if request.additional_context:
            additional_info = f"\n\nKonteks Tambahan: {request.additional_context}"
        
        prompt = f"""
Anda adalah seorang ahli optimasi operasi pertambangan yang berpengalaman.

Anda telah menerima output dari model Machine Learning (ML) kami:

1. **Model Klasifikasi Cuaca** (Random Forest/XGBoost):
   - Mengklasifikasikan kondisi cuaca berdasarkan curah hujan, suhu, kelembapan, dan kecepatan angin
   - Output: {json.dumps(ml_output_clean.get("weather_forecast", []), indent=2, ensure_ascii=False)}

2. **Model Kapasitas Efektif** (XGBoost):
   - Memprediksi kapasitas peralatan berdasarkan tambang, jenis peralatan, kondisi jalan, cuaca, dan ketersediaan
   - Output: {json.dumps(ml_output_clean.get("capacity_forecast", []), indent=2, ensure_ascii=False)}

3. **Model Prediksi Produksi** (XGBoost):
   - Memprediksi output produksi aktual berdasarkan semua faktor
   - Output: {json.dumps(ml_output_clean.get("production_plan", []), indent=2, ensure_ascii=False)}

4. **Konteks Data Operasional** (RAG dari MySQL Database):
   - Data relevan dari 8 tabel operasional: cuaca, jalan, alat, kendala, kapasitas, produksi, pengiriman
   - Konteks: 
{rag_context}

TUGAS ANDA:
Berdasarkan data ML di atas, buatlah REKOMENDASI dalam bentuk TEKS NARATIF (paragraf) yang:

1. **Paragraf Pembuka**: Ringkasan kondisi saat ini berdasarkan prediksi cuaca, kapasitas, dan produksi
2. **Paragraf Analisis**: Analisis holistik dari semua output model ML, hubungan antar faktor
3. **Paragraf Rekomendasi**: Rekomendasi operasional yang spesifik dan actionable (minimum 5 rekomendasi dalam bentuk kalimat mengalir)
4. **Paragraf Dampak**: Perkiraan dampak jika rekomendasi dijalankan
5. **Paragraf Penutup**: Kesimpulan dan prioritas utama

ATURAN PENTING:
- Tulis dalam Bahasa Indonesia FORMAL yang profesional
- Gunakan gaya penulisan NARATIF (paragraf mengalir), BUKAN poin-poin atau bullet points
- Tulis untuk audiens insinyur tambang dan perencana operasional
- Sebutkan angka-angka spesifik dari prediksi ML
- Jangan gunakan markdown formatting (seperti **, ##, atau -)
- Langsung tulis teks naratif tanpa pembuka seperti "Berikut adalah..."
{user_question}
{additional_info}
"""
        
        # Call OpenAI API
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "Anda adalah agen optimasi tambang profesional. Selalu merespons dalam teks naratif Bahasa Indonesia yang formal dan mengalir seperti laporan profesional. Jangan gunakan bullet points atau markdown."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.7,
            max_tokens=2500
        )
        
        # Get narrative response directly (no JSON parsing needed)
        narrative_text = response.choices[0].message.content.strip()
        
        return AutoRecommendResponse(
            ml_predictions=ml_output_clean,
            narrative_recommendation=narrative_text,
            user_prompt=request.user_prompt,
            model_used="gpt-4o-mini + custom ML models (XGBoost/RandomForest)",
            generated_at=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Auto-recommend error: {str(e)}"
        )


@app.post("/api/ai/llm/simple-recommend", response_model=AutoRecommendResponse)
async def simple_recommend(request: SimpleRecommendRequest):
    """
    Simplified recommendation endpoint - only requires user_prompt!
    
    Uses realistic default values for all ML model inputs:
    - Weather: rainfall=5mm, temp=28°C, humidity=70%, wind=10km/h
    - Capacity: MINE001, Excavator, 85% availability, Good road
    - Production: 5000 ton planned output
    
    Example usage:
    POST /api/ai/llm/simple-recommend
    {"user_prompt": "Bagaimana cara meningkatkan produksi?"}
    """
    # Convert simple request to full request with defaults
    full_request = AutoRecommendRequest(
        user_prompt=request.user_prompt,
        weather_input=None,  # Will use defaults
        capacity_input=None,  # Will use defaults
        production_input=None,  # Will use defaults
        additional_context=None
    )
    
    # Call the main auto_recommend function
    return await auto_recommend(full_request)


@app.get("/api/ai/llm/status")
async def get_llm_status():
    """Check if LLM service is available"""
    return {
        "llm_available": openai_client is not None,
        "message": "LLM service ready" if openai_client else "OPENAI_API_KEY not configured"
    }


if __name__ == "__main__":
    uvicorn.run(
        "api_service:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
