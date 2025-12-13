# Mining AI Backend Service

> **FastAPI-based AI/ML Service for Mining Operations**

Backend service untuk prediksi cuaca, kapasitas efektif, produksi, dan sistem RAG (Retrieval-Augmented Generation) untuk industri pertambangan.

---

## Daftar Isi

- [Fitur Utama](#fitur-utama)
- [Arsitektur](#arsitektur)
- [Instalasi](#instalasi)
- [Konfigurasi](#konfigurasi)
- [Menjalankan Service](#menjalankan-service)
- [API Endpoints](#api-endpoints)
- [Model ML](#model-ml)
- [Sistem RAG](#sistem-rag)
- [Docker Deployment](#docker-deployment)
- [Testing dengan Postman](#testing-dengan-postman)

---

## Fitur Utama

| Fitur | Deskripsi |
|-------|-----------|
| **Weather Forecast** | Prediksi cuaca 1-30 hari ke depan menggunakan XGBoost |
| **Weather Classification** | Klasifikasi kondisi cuaca (Cerah, Hujan Ringan, Hujan, Badai) |
| **Capacity Prediction** | Prediksi kapasitas efektif peralatan tambang |
| **Production Prediction** | Prediksi output produksi tambang |
| **LLM Integration** | Integrasi dengan OpenAI GPT untuk rekomendasi operasional |
| **RAG Chat** | Chat dengan konteks dari database MySQL |
| **Rate Limiting** | Proteksi API dengan rate limiting per endpoint |
| **Logging** | Structured logging dengan rotasi file |

---

## Arsitektur

```
┌─────────────────────────────────────────────────────────────────┐
│                         FastAPI Server                          │
│                        (Port: 8000)                             │
├─────────────────────────────────────────────────────────────────┤
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐     │
│  │ Weather  │  │ Capacity │  │Production│  │ LLM/RAG Chat │     │
│  │ Forecast │  │ Predict  │  │ Predict  │  │   Endpoints  │     │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘     │
│       │             │             │               │             │
│  ┌────┴─────────────┴─────────────┴───────────────┴───────┐     │
│  │                    Model Loader                        │     │
│  │  (XGBoost, Random Forest, CatBoost, Encoders)          │     │
│  └────────────────────────────────────────────────────────┘     │
│                              │                                  │
│  ┌───────────────────────────┴────────────────────────────┐     │
│  │                    RAG System                          │     │
│  │  - Embeddings (Sentence Transformers + OpenAI)         │     │
│  │  - Vector Store (MySQL)                                │     │
│  │  - Scheduler (APScheduler + SQLite)                    │     │
│  └────────────────────────────────────────────────────────┘     │
└─────────────────────────────────────────────────────────────────┘
```

---

## Instalasi

### Prerequisites

- Python 3.11+
- MySQL Server
- (Opsional) OpenAI API Key untuk fitur LLM

### Langkah Instalasi

```bash
# 1. Clone repository
cd Modelling

# 2. Buat virtual environment
python -m venv venv

# 3. Aktifkan virtual environment
# Windows:
venv\Scripts\activate
# Linux/Mac:
source venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
```

### Dependencies Utama

| Package | Versi | Fungsi |
|---------|-------|--------|
| `fastapi` | ≥0.110.0 | Web framework |
| `uvicorn` | ≥0.27.0 | ASGI server |
| `pandas` | ≥2.2.0 | Data processing |
| `scikit-learn` | ≥1.4.0 | ML framework |
| `xgboost` | ≥2.0.0 | Gradient boosting |
| `openai` | ≥1.0.0 | LLM integration |
| `sentence-transformers` | ≥2.2.2 | Text embeddings |
| `apscheduler` | ≥3.10.4 | Job scheduling |

---

## Konfigurasi

### Environment Variables

Buat file `.env` di root directory:

```env
# OpenAI Configuration
OPENAI_API_KEY=sk-your-api-key-here

# MySQL Database
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_USER=root
MYSQL_PASSWORD=your_password
MYSQL_DATABASE=miningv

# Server Configuration
API_PORT=7000
LOG_LEVEL=INFO

# RAG Configuration
UPDATE_INTERVAL_MINUTES=60
```

### Model Files

Pastikan folder `Hasil Model/` berisi file-file model berikut:

```
Hasil Model/
├── forecast_weather_xgboost_rainfall_mm.pkl
├── forecast_weather_xgboost_temperature_c.pkl
├── forecast_weather_xgboost_humidity_pct.pkl
├── forecast_weather_xgboost_wind_speed_kmh.pkl
├── xgb_weather_classification.pkl
├── effcap_ranfor_regression.pkl
├── encoders_efcap.pkl
├── model_production_plan.pkl
├── encoders_prodplan.pkl
└── feature_forecast.json
```

---

## Menjalankan Service

### Development Mode

```bash
# Dengan auto-reload
python api_service.py

# Atau menggunakan uvicorn langsung
uvicorn api_service:app --host 0.0.0.0 --port 8000 --reload
```

### Production Mode

```bash
uvicorn api_service:app --host 0.0.0.0 --port 8000 --workers 4
```

### Menjalankan RAG Ingestion (Initial Setup)

```bash
# Populate embeddings dari MySQL ke sistem RAG
python rag_ingest.py
```

---

## API Endpoints

### Health Check

| Method | Endpoint | Deskripsi |
|--------|----------|-----------|
| `GET` | `/health` | Status API utama |
| `GET` | `/api/ai/rag/health` | Status lengkap RAG |
| `GET` | `/api/ai/rag/health/quick` | Quick health check |
| `GET` | `/api/ai/rag/stats` | Statistik RAG |

### ML Predictions

#### Weather Forecast

```http
POST /api/ai/weather/forecast
Content-Type: application/json

{
  "mine_id": "MINE001",
  "days_ahead": 7,
  "historical_data": [
    {
      "date": "2025-12-11",
      "rainfall_mm": 5.0,
      "temperature_c": 28.0,
      "humidity_pct": 70,
      "wind_speed_kmh": 10.0
    }
  ]
}
```

#### Weather Classification

```http
POST /api/ai/weather/classify
Content-Type: application/json

{
  "rainfall_mm": 15.0,
  "temperature_c": 28.5,
  "humidity_pct": 75,
  "wind_speed_kmh": 12.0
}
```

**Response:**
```json
{
  "weather_condition": "Hujan Ringan",
  "confidence": 0.92
}
```

#### Capacity Prediction

```http
POST /api/ai/capacity/predict
Content-Type: application/json

{
  "mine_id": "MINE001",
  "equipment_id": "EQ001",
  "equipment_type": "Excavator",
  "road_condition": "Good",
  "weather_condition": "Clear",
  "availability_pct": 85.0
}
```

#### Production Prediction

```http
POST /api/ai/production/predict
Content-Type: application/json

{
  "mine_id": "MINE001",
  "planned_output_ton": 5000,
  "effective_capacity_ton_day": 1500,
  "availability_pct": 85.0,
  "road_condition": "Good",
  "weather_condition": "Cerah"
}
```

### LLM Endpoints

#### Auto Recommend (Full Pipeline)

```http
POST /api/ai/llm/auto-recommend
Content-Type: application/json

{
  "user_prompt": "Bagaimana cara meningkatkan efisiensi produksi?",
  "weather_input": {
    "rainfall_mm": 15.0,
    "temperature_c": 28.5,
    "humidity_pct": 75,
    "wind_speed_kmh": 12.0
  },
  "capacity_input": {
    "mine_id": "MINE001",
    "equipment_id": "EQ001",
    "equipment_type": "Excavator",
    "availability_pct": 85.0,
    "road_condition": "Good"
  },
  "production_input": {
    "planned_output_ton": 5000
  }
}
```

#### LLM Chat

```http
POST /api/ai/llm/chat
Content-Type: application/json

{
  "message": "Apa itu kapasitas efektif dalam operasi tambang?"
}
```

### RAG Chat Endpoints

#### Simple Chat

```http
POST /api/ai/rag/chat
Content-Type: application/json

{
  "message": "Bagaimana kondisi jalan di MINE001?",
  "include_rag_context": true
}
```

#### Chat with Conversation History

```http
POST /api/ai/rag/chat
Content-Type: application/json

{
  "message": "Jelaskan lebih detail tentang cuaca",
  "conversation_history": [
    {
      "role": "user",
      "content": "Bagaimana kondisi operasional hari ini?"
    },
    {
      "role": "assistant",
      "content": "Kondisi operasional saat ini cukup baik dengan cuaca cerah..."
    }
  ],
  "include_rag_context": true
}
```

#### Trigger RAG Refresh

```http
POST /api/ai/rag/refresh
```

---

## Model ML

### 1. Weather Forecast (XGBoost)

- **Input:** Historical weather data (rainfall, temperature, humidity, wind speed)
- **Output:** Forecast 1-30 hari ke depan
- **Model Files:** `forecast_weather_xgboost_*.pkl`

### 2. Weather Classification

- **Input:** Current weather metrics
- **Output:** Klasifikasi (Cerah, Hujan Ringan, Hujan, Badai)
- **Model File:** `xgb_weather_classification.pkl`

### 3. Effective Capacity (Random Forest)

- **Input:** Equipment info, road condition, weather
- **Output:** Predicted capacity (ton/day)
- **Model File:** `effcap_ranfor_regression.pkl`

### 4. Production Plan

- **Input:** Capacity, availability, conditions
- **Output:** Predicted production (ton)
- **Model File:** `model_production_plan.pkl`

---

## Sistem RAG

### Komponen RAG

| File | Fungsi |
|------|--------|
| `rag_chat.py` | Endpoint chat dengan konteks RAG |
| `rag_embeddings.py` | Hybrid embeddings (Local + OpenAI) |
| `rag_mysql_store.py` | Vector store di MySQL |
| `rag_ingest.py` | Script ingestion data |
| `rag_retriever.py` | Retrieval dari vector store |
| `rag_scheduler_persistent.py` | Scheduler untuk refresh embeddings |
| `rag_health.py` | Health monitoring endpoints |

### Tabel Database yang Di-index

- `weather_data` - Data cuaca
- `equipment` - Data peralatan
- `production_constraints` - Kendala produksi
- `effective_capacity` - Kapasitas efektif
- `production_plan` - Rencana produksi
- `road_condition` - Kondisi jalan
- `shipping_schedule` - Jadwal pengiriman

### Menjalankan Initial Ingestion

```bash
python rag_ingest.py
```

Output:
```
Starting RAG Ingestion...
  → Processing weather_data: 1000 records
  → Processing equipment: 50 records
  ...
Ingestion complete! Total: 2500 records
```

---

## Docker Deployment

### Build Image

```bash
docker build -t mining-ai-service .
```

### Run Container

```bash
docker run -d \
  --name mining-ai \
  -p 7000:8000 \
  -e OPENAI_API_KEY=sk-your-key \
  -e MYSQL_HOST=host.docker.internal \
  -e MYSQL_USER=root \
  -e MYSQL_PASSWORD=password \
  mining-ai-service
```

### Docker Compose (Opsional)

```yaml
version: '3.8'
services:
  mining-ai:
    build: .
    ports:
      - "7000:8000"
    environment:
      - OPENAI_API_KEY=${OPENAI_API_KEY}
      - MYSQL_HOST=mysql
      - MYSQL_USER=root
      - MYSQL_PASSWORD=password
    depends_on:
      - mysql
    healthcheck:
      test: ["CMD", "curl", "-f", "http://localhost:8000/health"]
      interval: 30s
      timeout: 10s
      retries: 3

  mysql:
    image: mysql:8.0
    environment:
      MYSQL_ROOT_PASSWORD: password
      MYSQL_DATABASE: miningv
    volumes:
      - mysql_data:/var/lib/mysql
      - ./miningv.sql:/docker-entrypoint-initdb.d/init.sql

volumes:
  mysql_data:
```

---

## Testing dengan Postman

Import file `postman_collection.json` ke Postman untuk testing lengkap.

### Collection Variables

| Variable | Default Value |
|----------|---------------|
| `baseUrl` | `http://localhost:7000` |

### Test Flow

1. **Health Check** - Verifikasi service running
2. **Weather Classify** - Test klasifikasi cuaca
3. **Capacity Predict** - Test prediksi kapasitas
4. **Production Predict** - Test prediksi produksi
5. **RAG Chat** - Test chat dengan konteks
6. **Auto Recommend** - Test rekomendasi penuh

---

## Struktur File

```
Modelling/
├── api_service.py           # Main FastAPI application
├── model_loader.py          # Load ML models at startup
├── input_validation.py      # Input sanitization & validation
├── logging_config.py        # Logging configuration
├── rag_chat.py             # RAG chat endpoint
├── rag_config.py           # RAG configuration
├── rag_embeddings.py       # Embedding generation
├── rag_health.py           # RAG health monitoring
├── rag_ingest.py           # Data ingestion script
├── rag_mysql_store.py      # MySQL vector store
├── rag_retriever.py        # Vector retrieval
├── rag_scheduler_persistent.py  # Persistent scheduler
├── requirements.txt        # Python dependencies
├── Dockerfile             # Docker configuration
├── .env                   # Environment variables (create manually)
├── postman_collection.json # Postman test collection
├── Hasil Model/           # Pre-trained ML models
└── logs/                  # Application logs
```

---

## Rate Limiting

| Endpoint Type | Limit |
|---------------|-------|
| Default | 60 requests/minute |
| ML Predictions | 30 requests/minute |
| LLM Endpoints | 10 requests/minute |
| RAG Chat | 20 requests/minute |

---

## Logging

Logs tersimpan di folder `logs/`:

- `mining_ai.log` - General application logs
- `errors.log` - Error logs (JSON format)

Format log:
```
2025-12-12 20:30:00 | INFO     | mining_ai.api | API Request: {"endpoint": "/api/ai/rag/chat", "status_code": 200}
```

---

## 🛠 Troubleshooting

### Model Not Found

```
⚠ Model not found: forecast_weather_xgboost_rainfall_mm.pkl
```

**Solusi:** Pastikan folder `Hasil Model/` berisi semua file model yang diperlukan.

### OpenAI API Error

```
OpenAI client not initialized. Set OPENAI_API_KEY environment variable.
```

**Solusi:** Set environment variable `OPENAI_API_KEY` di file `.env`.

### MySQL Connection Error

```
Failed to connect to MySQL
```

**Solusi:** Verifikasi konfigurasi MySQL di `.env` dan pastikan MySQL server running.

---

## Support

Untuk pertanyaan atau issue, hubungi tim development.
