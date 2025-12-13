# RAG Health Monitoring for Mining AI System
"""
Health monitoring endpoints for RAG system.
Provides real-time status of all RAG components.
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import Dict, Any, Optional, List
from datetime import datetime
import os
import json

# Create router
router = APIRouter(prefix="/api/ai/rag", tags=["RAG Health"])


# =============================================================================
# Response Models
# =============================================================================

class ComponentHealth(BaseModel):
    """Health status of a single component."""
    name: str
    status: str = Field(..., description="healthy, degraded, or unhealthy")
    message: Optional[str] = None
    details: Optional[Dict[str, Any]] = None


class RAGHealthResponse(BaseModel):
    """Complete RAG system health response."""
    overall_status: str = Field(..., description="healthy, degraded, or unhealthy")
    timestamp: str
    components: List[ComponentHealth]
    summary: Dict[str, Any]


# =============================================================================
# Health Check Functions
# =============================================================================

def check_mysql_health() -> ComponentHealth:
    """Check MySQL database connection."""
    try:
        from rag_config import MYSQL_CONFIG
        import mysql.connector
        
        conn = mysql.connector.connect(**MYSQL_CONFIG)
        if conn.is_connected():
            cursor = conn.cursor()
            cursor.execute("SELECT 1")
            cursor.fetchone()
            cursor.close()
            conn.close()
            return ComponentHealth(
                name="MySQL Database",
                status="healthy",
                message=f"Connected to {MYSQL_CONFIG['database']}",
                details={"host": MYSQL_CONFIG["host"], "database": MYSQL_CONFIG["database"]}
            )
    except Exception as e:
        return ComponentHealth(
            name="MySQL Database",
            status="unhealthy",
            message=str(e)
        )


def check_vector_store_health() -> ComponentHealth:
    """Check vector store status."""
    try:
        from rag_mysql_store import get_vector_store
        
        store = get_vector_store()
        stats = store.get_stats()
        
        return ComponentHealth(
            name="Vector Store",
            status="healthy",
            message=f"{stats['total']} embeddings stored",
            details=stats
        )
    except Exception as e:
        return ComponentHealth(
            name="Vector Store",
            status="unhealthy",
            message=str(e)
        )


def check_embedder_health() -> ComponentHealth:
    """Check embedding service status."""
    try:
        from rag_embeddings import get_embedder
        
        embedder = get_embedder()
        stats = embedder.get_stats()
        
        # Test embedding
        test_emb = embedder.embed_for_ingestion("test")
        
        return ComponentHealth(
            name="Embedder",
            status="healthy",
            message=f"Dimension: {len(test_emb)}, OpenAI: {embedder.use_openai}",
            details={
                "dimension": len(test_emb),
                "openai_enabled": embedder.use_openai,
                "api_calls_made": stats["api_calls_made"],
                "api_calls_saved": stats["api_calls_saved"],
                "cache_entries": stats["cache_stats"]["entries"]
            }
        )
    except Exception as e:
        return ComponentHealth(
            name="Embedder",
            status="unhealthy",
            message=str(e)
        )


def check_scheduler_health() -> ComponentHealth:
    """Check scheduler status."""
    try:
        status_file = os.path.join(os.path.dirname(__file__), "scheduler_status.json")
        
        if not os.path.exists(status_file):
            return ComponentHealth(
                name="Scheduler",
                status="degraded",
                message="Scheduler has never run"
            )
        
        with open(status_file) as f:
            status = json.load(f)
        
        last_run = datetime.fromisoformat(status["last_run"])
        age_minutes = (datetime.now() - last_run).total_seconds() / 60
        
        # Check if last run was recent (within 2x interval)
        if age_minutes > 30:
            return ComponentHealth(
                name="Scheduler",
                status="degraded",
                message=f"Last run {age_minutes:.0f} minutes ago",
                details=status
            )
        
        return ComponentHealth(
            name="Scheduler",
            status="healthy" if status["success"] else "degraded",
            message=f"Last: {status['last_run']}, Records: {status['record_count']}",
            details=status
        )
    except Exception as e:
        return ComponentHealth(
            name="Scheduler",
            status="unhealthy",
            message=str(e)
        )


def check_openai_health() -> ComponentHealth:
    """Check OpenAI API availability."""
    try:
        from rag_config import OPENAI_API_KEY
        from openai import OpenAI
        
        if not OPENAI_API_KEY:
            return ComponentHealth(
                name="OpenAI API",
                status="degraded",
                message="API key not configured"
            )
        
        client = OpenAI(api_key=OPENAI_API_KEY)
        # Quick test - list models
        models = client.models.list()
        
        return ComponentHealth(
            name="OpenAI API",
            status="healthy",
            message="API accessible"
        )
    except Exception as e:
        return ComponentHealth(
            name="OpenAI API",
            status="unhealthy",
            message=str(e)
        )


def check_retriever_health() -> ComponentHealth:
    """Check retriever functionality."""
    try:
        from rag_retriever import get_retriever
        
        retriever = get_retriever()
        
        # Quick test search
        results = retriever.search("test query", k=1)
        
        return ComponentHealth(
            name="Retriever",
            status="healthy",
            message=f"Search returned {len(results)} results"
        )
    except Exception as e:
        return ComponentHealth(
            name="Retriever",
            status="unhealthy",
            message=str(e)
        )


# =============================================================================
# Endpoints
# =============================================================================

@router.get("/health", response_model=RAGHealthResponse)
async def get_rag_health():
    """
    Comprehensive health check for all RAG components.
    
    Returns status of:
    - MySQL Database connection
    - Vector Store
    - Embedder service
    - Scheduler
    - OpenAI API
    - Retriever
    """
    components = [
        check_mysql_health(),
        check_vector_store_health(),
        check_embedder_health(),
        check_scheduler_health(),
        check_openai_health(),
        check_retriever_health()
    ]
    
    # Determine overall status
    statuses = [c.status for c in components]
    if all(s == "healthy" for s in statuses):
        overall = "healthy"
    elif any(s == "unhealthy" for s in statuses):
        overall = "unhealthy"
    else:
        overall = "degraded"
    
    # Summary
    summary = {
        "healthy_count": sum(1 for s in statuses if s == "healthy"),
        "degraded_count": sum(1 for s in statuses if s == "degraded"),
        "unhealthy_count": sum(1 for s in statuses if s == "unhealthy"),
        "total_components": len(components)
    }
    
    return RAGHealthResponse(
        overall_status=overall,
        timestamp=datetime.now().isoformat(),
        components=components,
        summary=summary
    )


@router.get("/health/quick")
async def get_rag_health_quick():
    """Quick health check - just returns overall status."""
    try:
        from rag_mysql_store import get_vector_store
        store = get_vector_store()
        count = store.count_embeddings()
        
        return {
            "status": "healthy",
            "embeddings_count": count,
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        return {
            "status": "unhealthy",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


@router.get("/stats")
async def get_rag_stats():
    """Get detailed RAG statistics."""
    stats = {}
    
    # Vector store stats
    try:
        from rag_mysql_store import get_vector_store
        store = get_vector_store()
        stats["vector_store"] = store.get_stats()
    except Exception as e:
        stats["vector_store"] = {"error": str(e)}
    
    # Embedder stats
    try:
        from rag_embeddings import get_embedder
        embedder = get_embedder()
        stats["embedder"] = embedder.get_stats()
    except Exception as e:
        stats["embedder"] = {"error": str(e)}
    
    # Scheduler stats
    try:
        status_file = os.path.join(os.path.dirname(__file__), "scheduler_status.json")
        if os.path.exists(status_file):
            with open(status_file) as f:
                stats["scheduler"] = json.load(f)
        else:
            stats["scheduler"] = {"status": "never_run"}
    except Exception as e:
        stats["scheduler"] = {"error": str(e)}
    
    return {
        "timestamp": datetime.now().isoformat(),
        "stats": stats
    }


@router.post("/refresh")
async def trigger_rag_refresh():
    """Manually trigger RAG embeddings refresh."""
    try:
        from rag_scheduler_persistent import refresh_all_embeddings
        
        # Run in background (non-blocking)
        import threading
        thread = threading.Thread(target=refresh_all_embeddings)
        thread.start()
        
        return {
            "status": "started",
            "message": "Refresh triggered in background",
            "timestamp": datetime.now().isoformat()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
