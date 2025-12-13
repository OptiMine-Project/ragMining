# Optimized Hybrid Embeddings for Mining AI RAG System
"""
Combines sentence-transformers (local, free) with OpenAI embeddings (cloud, accurate).
OPTIMIZED to reduce API costs:
- Embedding cache (avoid duplicate calls)
- Batch OpenAI processing
- Local-only mode for ingestion
- Query-only OpenAI mode (use OpenAI only for search queries)
"""

import numpy as np
import hashlib
import os
import json
from typing import List, Optional, Dict
from sentence_transformers import SentenceTransformer
from openai import OpenAI

from rag_config import (
    LOCAL_EMBEDDING_MODEL,
    OPENAI_EMBEDDING_MODEL,
    HYBRID_WEIGHTS,
    OPENAI_API_KEY
)


# =============================================================================
# Cache Configuration
# =============================================================================
CACHE_DIR = os.path.join(os.path.dirname(__file__), ".embedding_cache")
os.makedirs(CACHE_DIR, exist_ok=True)


class EmbeddingCache:
    """
    Simple file-based cache for embeddings.
    Saves OpenAI API calls by caching results.
    """
    
    def __init__(self, cache_dir: str = CACHE_DIR, max_entries: int = 10000):
        self.cache_dir = cache_dir
        self.max_entries = max_entries
        self.memory_cache: Dict[str, List[float]] = {}
        self._load_cache()
    
    def _get_key(self, text: str, model: str) -> str:
        """Generate cache key from text hash."""
        content = f"{model}:{text}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def _load_cache(self):
        """Load cache index from disk."""
        index_file = os.path.join(self.cache_dir, "index.json")
        if os.path.exists(index_file):
            try:
                with open(index_file, "r") as f:
                    data = json.load(f)
                    self.memory_cache = data.get("embeddings", {})
            except:
                self.memory_cache = {}
    
    def _save_cache(self):
        """Save cache index to disk."""
        index_file = os.path.join(self.cache_dir, "index.json")
        # Keep only recent entries
        if len(self.memory_cache) > self.max_entries:
            keys = list(self.memory_cache.keys())
            for key in keys[:-self.max_entries]:
                del self.memory_cache[key]
        
        with open(index_file, "w") as f:
            json.dump({"embeddings": self.memory_cache}, f)
    
    def get(self, text: str, model: str) -> Optional[List[float]]:
        """Get cached embedding."""
        key = self._get_key(text, model)
        return self.memory_cache.get(key)
    
    def set(self, text: str, model: str, embedding: List[float]):
        """Cache an embedding."""
        key = self._get_key(text, model)
        self.memory_cache[key] = embedding
        
        # Save periodically
        if len(self.memory_cache) % 100 == 0:
            self._save_cache()
    
    def clear(self):
        """Clear the cache."""
        self.memory_cache = {}
        self._save_cache()
    
    def stats(self) -> Dict:
        """Get cache statistics."""
        return {
            "entries": len(self.memory_cache),
            "cache_dir": self.cache_dir
        }


class HybridEmbedder:
    """
    Optimized hybrid embedding generator.
    
    Strategies:
    1. INGESTION: Use local embeddings only (free, fast)
    2. QUERY: Use hybrid local + OpenAI (accurate search)
    3. CACHE: Cache all embeddings to avoid duplicate API calls
    """
    
    def __init__(self, use_openai: bool = True):
        print(f"Loading local embedding model: {LOCAL_EMBEDDING_MODEL}...")
        self.local_model = SentenceTransformer(LOCAL_EMBEDDING_MODEL)
        self.local_dimension = self.local_model.get_sentence_embedding_dimension()
        
        self.use_openai = use_openai and OPENAI_API_KEY is not None
        self.openai_client = None
        self.cache = EmbeddingCache()
        
        # API call counters
        self.api_calls_saved = 0
        self.api_calls_made = 0
        
        if self.use_openai:
            print(f"OpenAI embeddings enabled: {OPENAI_EMBEDDING_MODEL}")
            self.openai_client = OpenAI(api_key=OPENAI_API_KEY)
        else:
            print("Using local embeddings only (OpenAI disabled)")
    
    def embed_local(self, text: str) -> np.ndarray:
        """Generate embedding using local model (always free)."""
        return self.local_model.encode(text, convert_to_numpy=True)
    
    def embed_local_batch(self, texts: List[str]) -> List[np.ndarray]:
        """Batch process local embeddings (much faster)."""
        return self.local_model.encode(texts, convert_to_numpy=True, batch_size=32)
    
    def embed_openai(self, text: str, use_cache: bool = True) -> Optional[np.ndarray]:
        """Generate embedding using OpenAI API with caching."""
        if not self.openai_client:
            return None
        
        # Check cache first
        cache_key = f"{OPENAI_EMBEDDING_MODEL}_{self.local_dimension}"
        if use_cache:
            cached = self.cache.get(text, cache_key)
            if cached is not None:
                self.api_calls_saved += 1
                return np.array(cached)
        
        try:
            # Use dimensions parameter to match local model dimension (384)
            # This is native OpenAI feature - no information loss!
            response = self.openai_client.embeddings.create(
                model=OPENAI_EMBEDDING_MODEL,
                input=text,
                dimensions=self.local_dimension  # Request same dim as local model
            )
            embedding = response.data[0].embedding
            self.api_calls_made += 1
            
            # Cache the result
            if use_cache:
                self.cache.set(text, cache_key, embedding)
            
            return np.array(embedding)
        except Exception as e:
            print(f"OpenAI embedding error: {e}")
            return None
    
    def embed_openai_batch(self, texts: List[str], use_cache: bool = True) -> List[Optional[np.ndarray]]:
        """
        Batch process OpenAI embeddings.
        Much more efficient - single API call for multiple texts.
        Uses dimensions parameter to match local model.
        """
        if not self.openai_client:
            return [None] * len(texts)
        
        results = [None] * len(texts)
        texts_to_embed = []
        indices_to_embed = []
        cache_key = f"{OPENAI_EMBEDDING_MODEL}_{self.local_dimension}"
        
        # Check cache for each text
        for i, text in enumerate(texts):
            if use_cache:
                cached = self.cache.get(text, cache_key)
                if cached is not None:
                    results[i] = np.array(cached)
                    self.api_calls_saved += 1
                    continue
            texts_to_embed.append(text)
            indices_to_embed.append(i)
        
        # Batch call for uncached texts
        if texts_to_embed:
            try:
                # Use dimensions parameter to match local model
                response = self.openai_client.embeddings.create(
                    model=OPENAI_EMBEDDING_MODEL,
                    input=texts_to_embed,
                    dimensions=self.local_dimension
                )
                self.api_calls_made += 1
                
                for j, emb_data in enumerate(response.data):
                    idx = indices_to_embed[j]
                    embedding = emb_data.embedding
                    results[idx] = np.array(embedding)
                    
                    if use_cache:
                        self.cache.set(texts_to_embed[j], cache_key, embedding)
            except Exception as e:
                print(f"OpenAI batch embedding error: {e}")
        
        return results
    
    def embed(self, text: str, use_hybrid: bool = True) -> List[float]:
        """
        Generate embedding for text.
        
        Args:
            text: The text to embed
            use_hybrid: If True, combine local + OpenAI. If False, local only.
        """
        local_emb = self.embed_local(text)
        
        if not use_hybrid or not self.use_openai:
            return local_emb.tolist()
        
        openai_emb = self.embed_openai(text)
        
        if openai_emb is None:
            return local_emb.tolist()
        
        return self._combine_embeddings(local_emb, openai_emb)
    
    def embed_for_ingestion(self, text: str) -> List[float]:
        """
        Embed for storage/ingestion - LOCAL ONLY.
        Saves API costs during bulk ingestion.
        """
        return self.embed_local(text).tolist()
    
    def embed_for_query(self, text: str) -> List[float]:
        """
        Embed for search query - HYBRID MODE.
        Uses OpenAI for accurate retrieval.
        """
        return self.embed(text, use_hybrid=True)
    
    def _combine_embeddings(self, local_emb: np.ndarray, openai_emb: np.ndarray) -> List[float]:
        """
        Combine local and OpenAI embeddings with weights.
        Both embeddings now have the same dimension (thanks to OpenAI dimensions param).
        """
        # Verify dimensions match (should be equal now)
        if len(openai_emb) != len(local_emb):
            # Fallback safety - should not happen with dimensions parameter
            print(f"Warning: Dimension mismatch - local:{len(local_emb)}, openai:{len(openai_emb)}")
            if len(openai_emb) > len(local_emb):
                openai_emb = openai_emb[:len(local_emb)]
            else:
                openai_emb = np.pad(openai_emb, (0, len(local_emb) - len(openai_emb)))
        
        weight_local = HYBRID_WEIGHTS["local"]
        weight_openai = HYBRID_WEIGHTS["openai"]
        
        # Weighted combination
        combined = (weight_local * local_emb) + (weight_openai * openai_emb)
        
        # Normalize to unit vector
        norm = np.linalg.norm(combined)
        if norm > 0:
            combined = combined / norm
        
        return combined.tolist()
    
    def batch_embed(self, texts: List[str], use_hybrid: bool = True) -> List[List[float]]:
        """Batch embed multiple texts (optimized)."""
        # Local embeddings - batch processed
        local_embeddings = self.embed_local_batch(texts)
        
        if not use_hybrid or not self.use_openai:
            return [emb.tolist() for emb in local_embeddings]
        
        # OpenAI embeddings - batch API call
        openai_embeddings = self.embed_openai_batch(texts)
        
        # Combine
        results = []
        for local_emb, openai_emb in zip(local_embeddings, openai_embeddings):
            if openai_emb is None:
                results.append(local_emb.tolist())
            else:
                results.append(self._combine_embeddings(local_emb, openai_emb))
        
        return results
    
    def batch_embed_for_ingestion(self, texts: List[str]) -> List[List[float]]:
        """Batch embed for ingestion - LOCAL ONLY (no API costs)."""
        embeddings = self.embed_local_batch(texts)
        return [emb.tolist() for emb in embeddings]
    
    def get_dimension(self) -> int:
        return self.local_dimension
    
    def get_stats(self) -> Dict:
        """Get embedding statistics."""
        return {
            "api_calls_made": self.api_calls_made,
            "api_calls_saved": self.api_calls_saved,
            "cache_stats": self.cache.stats(),
            "savings_pct": round(
                (self.api_calls_saved / max(1, self.api_calls_saved + self.api_calls_made)) * 100, 1
            )
        }
    
    def save_cache(self):
        """Manually save cache to disk."""
        self.cache._save_cache()


# Singleton
_embedder_instance: Optional[HybridEmbedder] = None


def get_embedder(use_openai: bool = True) -> HybridEmbedder:
    """Get or create the singleton embedder instance."""
    global _embedder_instance
    if _embedder_instance is None:
        _embedder_instance = HybridEmbedder(use_openai=use_openai)
    return _embedder_instance


if __name__ == "__main__":
    embedder = get_embedder()
    
    test_texts = [
        "Kondisi jalan di MINE_1 sangat baik untuk hauling",
        "Cuaca hujan deras di tambang Mahakam",
        "Excavator EQ001 sedang dalam maintenance"
    ]
    
    print("\n=== Testing Optimized Embedder ===")
    
    # Test ingestion mode (local only)
    print("\n1. Ingestion Mode (LOCAL ONLY - no API cost):")
    for text in test_texts:
        emb = embedder.embed_for_ingestion(text)
        print(f"  '{text[:40]}...' -> dim={len(emb)}")
    
    # Test query mode (hybrid)
    print("\n2. Query Mode (HYBRID - uses OpenAI):")
    for text in test_texts[:1]:
        emb = embedder.embed_for_query(text)
        print(f"  '{text[:40]}...' -> dim={len(emb)}")
    
    # Test batch processing
    print("\n3. Batch Processing:")
    batch_embs = embedder.batch_embed_for_ingestion(test_texts)
    print(f"  Processed {len(batch_embs)} texts in batch")
    
    # Stats
    print("\n4. API Stats:")
    stats = embedder.get_stats()
    print(f"  API calls made: {stats['api_calls_made']}")
    print(f"  API calls saved (cached): {stats['api_calls_saved']}")
    print(f"  Savings: {stats['savings_pct']}%")
    
    embedder.save_cache()
    print("\nCache saved!")
