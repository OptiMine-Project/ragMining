# RAG Chat Endpoint for Mining AI System
"""
RAG-enhanced chat endpoint with conversation history support.
This module provides the /api/ai/rag/chat endpoint.
"""

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime
import json
import os

from openai import OpenAI
from dotenv import load_dotenv

# RAG System Import
try:
    from rag_retriever import get_retriever
    RAG_AVAILABLE = True
except ImportError:
    RAG_AVAILABLE = False
    print("Warning: RAG retriever not available for chat.")

load_dotenv()

# Initialize OpenAI client
openai_client = None
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if OPENAI_API_KEY:
    openai_client = OpenAI(api_key=OPENAI_API_KEY)

# Create router
router = APIRouter(prefix="/api/ai/rag", tags=["RAG Chat"])


# ============ Models ============

class ChatMessage(BaseModel):
    """Single chat message in conversation history"""
    role: str = Field(..., description="Message role: 'user' or 'assistant'")
    content: str = Field(..., description="Message content")


class RAGChatRequest(BaseModel):
    """Request model for RAG-enhanced chat endpoint with conversation history"""
    message: str = Field(..., description="User's current message")
    conversation_history: Optional[List[ChatMessage]] = Field(
        default=None,
        description="Previous conversation messages (user/assistant pairs)"
    )
    ml_output: Optional[Dict[str, Any]] = Field(
        default=None,
        description="Optional ML prediction output from auto-recommend"
    )
    recommendation_result: Optional[str] = Field(
        default=None,
        description="Optional previous recommendation text"
    )
    include_rag_context: bool = Field(
        default=True,
        description="Whether to include RAG context from MySQL datasets"
    )


class RAGChatResponse(BaseModel):
    """Response for RAG chat endpoint"""
    response: str = Field(..., description="AI assistant response")
    sources_used: List[str] = Field(default=[], description="Tables used for context")
    rag_context_used: bool = Field(default=False, description="Whether RAG context was retrieved")
    model_used: str
    generated_at: str


# ============ System Prompt ============

MINING_ASSISTANT_SYSTEM_PROMPT = """Anda adalah asisten AI untuk operasi pertambangan yang cerdas dan membantu.

KEMAMPUAN ANDA:
1. Menjawab pertanyaan tentang operasi tambang, cuaca, kondisi jalan, alat berat, dan produksi
2. Menganalisis data dari output model ML (prediksi cuaca, kapasitas, produksi)
3. Memberikan rekomendasi operasional berdasarkan konteks data dari database
4. Menjelaskan hasil prediksi dan rekomendasi sebelumnya

ATURAN:
- Selalu merespons dalam Bahasa Indonesia yang formal dan profesional
- Berikan jawaban yang spesifik dan actionable
- Jika ada data konkret, sebutkan angka-angkanya
- Jika tidak tahu jawabannya, katakan dengan jujur
- Jangan gunakan markdown formatting (**, ##, dll) - gunakan teks biasa

KONTEKS:
Anda memiliki akses ke data dari 8 tabel operasional:
- weather_data: Data cuaca harian
- equipment_inventory: Inventaris alat berat
- mine_master: Data master tambang
- production_constraints: Kendala produksi
- effective_capacity: Kapasitas efektif
- production_plan: Rencana produksi
- road_condition: Kondisi jalan
- shipping_schedule: Jadwal pengiriman
"""


# ============ Endpoint ============

@router.post("/chat", response_model=RAGChatResponse)
async def rag_chat(request: RAGChatRequest):
    """
    RAG-enhanced chat endpoint with conversation history support.
    
    Features:
    - Retrieves relevant context from 8 MySQL tables using hybrid embeddings
    - Supports conversation history for multi-turn conversations
    - Can incorporate ML output and previous recommendations
    
    Example request:
    ```json
    {
        "message": "Bagaimana kondisi operasional hari ini?",
        "conversation_history": [
            {"role": "user", "content": "Halo"},
            {"role": "assistant", "content": "Halo! Ada yang bisa saya bantu?"}
        ],
        "include_rag_context": true
    }
    ```
    """
    try:
        if openai_client is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="OpenAI API key not configured. Set OPENAI_API_KEY environment variable."
            )
        
        # ============ Step 1: RAG Context Retrieval ============
        rag_context = ""
        sources_used = []
        rag_context_used = False
        
        if request.include_rag_context and RAG_AVAILABLE:
            try:
                retriever = get_retriever()
                rag_context = retriever.get_context_for_chat(
                    user_message=request.message,
                    ml_output=request.ml_output,
                    recommendation=request.recommendation_result,
                    k=5
                )
                
                # Extract sources from context
                search_results = retriever.search(request.message, k=5)
                sources_used = list(set(r["source_table"] for r in search_results))
                rag_context_used = True
                
            except Exception as rag_error:
                print(f"RAG retrieval warning: {rag_error}")
                rag_context = ""
        
        # ============ Step 2: Build Messages ============
        messages = [
            {"role": "system", "content": MINING_ASSISTANT_SYSTEM_PROMPT}
        ]
        
        # Add conversation history
        if request.conversation_history:
            for msg in request.conversation_history[-10:]:  # Keep last 10 messages
                messages.append({
                    "role": msg.role,
                    "content": msg.content
                })
        
        # Build current user message with context
        user_content_parts = []
        
        # Add RAG context
        if rag_context:
            user_content_parts.append(f"KONTEKS DATA RELEVAN DARI DATABASE:\n{rag_context}")
        
        # Add ML output if provided
        if request.ml_output:
            user_content_parts.append(
                f"OUTPUT MODEL ML:\n{json.dumps(request.ml_output, indent=2, ensure_ascii=False)}"
            )
        
        # Add previous recommendation if provided
        if request.recommendation_result:
            user_content_parts.append(
                f"REKOMENDASI SEBELUMNYA:\n{request.recommendation_result[:500]}..."
                if len(request.recommendation_result) > 500 
                else f"REKOMENDASI SEBELUMNYA:\n{request.recommendation_result}"
            )
        
        # Add user message
        user_content_parts.append(f"PERTANYAAN USER:\n{request.message}")
        
        # Combine all parts
        full_user_content = "\n\n---\n\n".join(user_content_parts)
        
        messages.append({
            "role": "user",
            "content": full_user_content
        })
        
        # ============ Step 3: Call OpenAI ============
        response = openai_client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0.7,
            max_tokens=1500
        )
        
        assistant_response = response.choices[0].message.content.strip()
        
        return RAGChatResponse(
            response=assistant_response,
            sources_used=sources_used,
            rag_context_used=rag_context_used,
            model_used="gpt-4o-mini + RAG",
            generated_at=datetime.now().isoformat()
        )
    
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"RAG chat error: {str(e)}"
        )


@router.get("/status")
async def rag_chat_status():
    """Check RAG chat service status."""
    return {
        "rag_available": RAG_AVAILABLE,
        "llm_available": openai_client is not None,
        "message": "RAG Chat service ready" if (RAG_AVAILABLE and openai_client) else "Some components unavailable"
    }
