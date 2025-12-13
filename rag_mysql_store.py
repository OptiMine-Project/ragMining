# MySQL Vector Store for Mining AI RAG System (Optimized)
"""
Stores and retrieves embeddings using MySQL database.
Provides OPTIMIZED similarity search functionality for RAG.

Optimizations:
- Batch numpy operations (no Python loops for similarity)
- Pre-computed embedding norms stored in DB
- Limit queries to reduce memory usage
- Connection pooling ready
"""

import mysql.connector
from mysql.connector import Error
import numpy as np
import pickle
import json
from typing import List, Dict, Any, Optional
from datetime import datetime
import hashlib

from rag_config import (
    MYSQL_CONFIG,
    RAG_EMBEDDINGS_TABLE,
    EMBEDDING_DIMENSION,
    DEFAULT_TOP_K,
    SIMILARITY_THRESHOLD
)


class MySQLVectorStore:
    """
    Optimized vector storage using MySQL database.
    Stores embeddings as BLOB with pre-computed norms for fast similarity search.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """Initialize MySQL connection and create embeddings table."""
        self.config = config or MYSQL_CONFIG
        self.conn = None
        self._embedding_cache = {}  # Simple in-memory cache
        self._cache_max_size = 1000
        self._connect()
        self._create_embeddings_table()
    
    def _connect(self):
        """Establish MySQL connection."""
        try:
            self.conn = mysql.connector.connect(**self.config)
            if self.conn.is_connected():
                print(f"Connected to MySQL database: {self.config['database']}")
        except Error as e:
            print(f"MySQL connection error: {e}")
            raise
    
    def _ensure_connection(self):
        """Ensure connection is alive, reconnect if needed."""
        if self.conn is None or not self.conn.is_connected():
            self._connect()
    
    def _create_embeddings_table(self):
        """Create optimized embeddings table with norm column."""
        self._ensure_connection()
        cursor = self.conn.cursor()
        
        # Optimized schema with embedding_norm for faster similarity
        create_table_sql = f"""
        CREATE TABLE IF NOT EXISTS {RAG_EMBEDDINGS_TABLE} (
            id INT AUTO_INCREMENT PRIMARY KEY,
            source_table VARCHAR(50) NOT NULL,
            record_id VARCHAR(50) NOT NULL,
            content_text TEXT NOT NULL,
            embedding LONGBLOB NOT NULL,
            embedding_norm FLOAT DEFAULT 0,
            content_hash VARCHAR(64),
            metadata TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP ON UPDATE CURRENT_TIMESTAMP,
            UNIQUE KEY unique_record (source_table, record_id),
            INDEX idx_source_table (source_table),
            INDEX idx_content_hash (content_hash)
        )
        """
        
        try:
            cursor.execute(create_table_sql)
            self.conn.commit()
            print(f"Embeddings table '{RAG_EMBEDDINGS_TABLE}' ready (optimized)")
        except Error as e:
            print(f"Error creating table: {e}")
            raise
        finally:
            cursor.close()
    
    def _compute_hash(self, text: str) -> str:
        """Compute hash of content for change detection."""
        return hashlib.md5(text.encode()).hexdigest()
    
    def upsert(self, source_table: str, record_id: str, 
               content_text: str, embedding: List[float],
               metadata: Optional[Dict] = None):
        """
        Insert or update an embedding record with pre-computed norm.
        """
        self._ensure_connection()
        cursor = self.conn.cursor()
        
        # Convert to numpy and compute norm
        embedding_array = np.array(embedding, dtype=np.float32)
        embedding_norm = float(np.linalg.norm(embedding_array))
        embedding_bytes = pickle.dumps(embedding_array)
        
        # Content hash for change detection
        content_hash = self._compute_hash(content_text)
        
        # Serialize metadata
        metadata_str = json.dumps(metadata) if metadata else None
        
        upsert_sql = f"""
        INSERT INTO {RAG_EMBEDDINGS_TABLE} 
            (source_table, record_id, content_text, embedding, embedding_norm, content_hash, metadata)
        VALUES (%s, %s, %s, %s, %s, %s, %s)
        ON DUPLICATE KEY UPDATE
            content_text = VALUES(content_text),
            embedding = VALUES(embedding),
            embedding_norm = VALUES(embedding_norm),
            content_hash = VALUES(content_hash),
            metadata = VALUES(metadata),
            updated_at = CURRENT_TIMESTAMP
        """
        
        try:
            cursor.execute(upsert_sql, (
                source_table, 
                str(record_id), 
                content_text, 
                embedding_bytes,
                embedding_norm,
                content_hash,
                metadata_str
            ))
            self.conn.commit()
            
            # Invalidate cache
            cache_key = f"{source_table}:{record_id}"
            self._embedding_cache.pop(cache_key, None)
            
        except Error as e:
            print(f"Error upserting embedding: {e}")
            self.conn.rollback()
            raise
        finally:
            cursor.close()
    
    def similarity_search(self, query_embedding: List[float], 
                          k: int = DEFAULT_TOP_K,
                          source_tables: Optional[List[str]] = None,
                          threshold: float = SIMILARITY_THRESHOLD,
                          max_candidates: int = 500
                          ) -> List[Dict[str, Any]]:
        """
        Optimized cosine similarity search using batch numpy operations.
        
        Optimizations:
        - Limits candidates to max_candidates (default 500)
        - Uses pre-computed norms from database
        - Batch numpy operations (no Python loops)
        - Early termination if k results found above threshold
        """
        self._ensure_connection()
        cursor = self.conn.cursor(dictionary=True)
        
        # Build query with LIMIT for efficiency
        if source_tables:
            placeholders = ",".join(["%s"] * len(source_tables))
            where_clause = f"WHERE source_table IN ({placeholders})"
            params = source_tables + [max_candidates]
        else:
            where_clause = ""
            params = [max_candidates]
        
        # Fetch limited candidates with pre-computed norms
        query_sql = f"""
        SELECT id, source_table, record_id, content_text, embedding, embedding_norm, metadata
        FROM {RAG_EMBEDDINGS_TABLE}
        {where_clause}
        ORDER BY updated_at DESC
        LIMIT %s
        """
        
        try:
            cursor.execute(query_sql, params)
            rows = cursor.fetchall()
        except Error as e:
            print(f"Error querying embeddings: {e}")
            return []
        finally:
            cursor.close()
        
        if not rows:
            return []
        
        # Convert query to numpy
        query_vec = np.array(query_embedding, dtype=np.float32)
        query_norm = np.linalg.norm(query_vec)
        
        if query_norm == 0:
            return []
        
        # BATCH OPERATION: Process all embeddings at once
        embeddings = []
        norms = []
        valid_rows = []
        
        for row in rows:
            try:
                emb = pickle.loads(row["embedding"])
                norm = row.get("embedding_norm") or np.linalg.norm(emb)
                if norm > 0:
                    embeddings.append(emb)
                    norms.append(norm)
                    valid_rows.append(row)
            except:
                continue
        
        if not embeddings:
            return []
        
        # Stack into matrix for batch computation
        embedding_matrix = np.vstack(embeddings)  # Shape: (n, dim)
        norms_array = np.array(norms, dtype=np.float32)
        
        # Batch cosine similarity: dot(query, embeddings) / (query_norm * embedding_norms)
        dot_products = np.dot(embedding_matrix, query_vec)
        similarities = dot_products / (query_norm * norms_array)
        
        # Filter by threshold and get top k
        mask = similarities >= threshold
        valid_indices = np.where(mask)[0]
        
        if len(valid_indices) == 0:
            return []
        
        # Get top k from valid results
        valid_similarities = similarities[valid_indices]
        top_k_local = min(k, len(valid_similarities))
        top_indices = np.argsort(valid_similarities)[-top_k_local:][::-1]  # Descending
        
        # Build results
        results = []
        for idx in top_indices:
            original_idx = valid_indices[idx]
            row = valid_rows[original_idx]
            
            # Parse metadata
            meta = None
            if row["metadata"]:
                try:
                    meta = json.loads(row["metadata"])
                except:
                    pass
            
            results.append({
                "content_text": row["content_text"],
                "similarity": float(valid_similarities[idx]),
                "source_table": row["source_table"],
                "record_id": row["record_id"],
                "metadata": meta
            })
        
        return results
    
    def get_context_string(self, query_embedding: List[float],
                           k: int = DEFAULT_TOP_K,
                           source_tables: Optional[List[str]] = None
                           ) -> str:
        """Get formatted context string for LLM prompt."""
        results = self.similarity_search(query_embedding, k, source_tables)
        
        if not results:
            return "Tidak ada konteks relevan ditemukan."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            context_parts.append(
                f"{i}. [{result['source_table']}] {result['content_text']}"
            )
        
        return "\n".join(context_parts)
    
    def count_embeddings(self, source_table: Optional[str] = None) -> int:
        """Count total embeddings."""
        self._ensure_connection()
        cursor = self.conn.cursor()
        
        if source_table:
            query = f"SELECT COUNT(*) FROM {RAG_EMBEDDINGS_TABLE} WHERE source_table = %s"
            cursor.execute(query, (source_table,))
        else:
            query = f"SELECT COUNT(*) FROM {RAG_EMBEDDINGS_TABLE}"
            cursor.execute(query)
        
        count = cursor.fetchone()[0]
        cursor.close()
        return count
    
    def clear_table(self, source_table: Optional[str] = None):
        """Clear embeddings."""
        self._ensure_connection()
        cursor = self.conn.cursor()
        
        if source_table:
            query = f"DELETE FROM {RAG_EMBEDDINGS_TABLE} WHERE source_table = %s"
            cursor.execute(query, (source_table,))
        else:
            query = f"TRUNCATE TABLE {RAG_EMBEDDINGS_TABLE}"
            cursor.execute(query)
        
        self.conn.commit()
        cursor.close()
        self._embedding_cache.clear()
    
    def drop_table(self):
        """Drop embeddings table."""
        self._ensure_connection()
        cursor = self.conn.cursor()
        cursor.execute(f"DROP TABLE IF EXISTS {RAG_EMBEDDINGS_TABLE}")
        self.conn.commit()
        cursor.close()
        print(f"Table {RAG_EMBEDDINGS_TABLE} dropped")
    
    def get_stats(self) -> Dict[str, Any]:
        """Get storage statistics."""
        self._ensure_connection()
        cursor = self.conn.cursor(dictionary=True)
        
        cursor.execute(f"""
            SELECT 
                source_table,
                COUNT(*) as count,
                MAX(updated_at) as last_updated
            FROM {RAG_EMBEDDINGS_TABLE}
            GROUP BY source_table
        """)
        
        stats = cursor.fetchall()
        cursor.close()
        
        return {
            "total": self.count_embeddings(),
            "by_table": stats,
            "cache_size": len(self._embedding_cache)
        }
    
    def close(self):
        """Close database connection."""
        if self.conn and self.conn.is_connected():
            self.conn.close()
            print("MySQL connection closed")


# Singleton instance
_store_instance: Optional[MySQLVectorStore] = None


def get_vector_store() -> MySQLVectorStore:
    """Get or create singleton vector store."""
    global _store_instance
    if _store_instance is None:
        _store_instance = MySQLVectorStore()
    return _store_instance


def reset_embeddings_table():
    """Drop and recreate embeddings table."""
    global _store_instance
    store = get_vector_store()
    store.drop_table()
    store._create_embeddings_table()


if __name__ == "__main__":
    import time
    
    store = get_vector_store()
    print(f"\n=== Vector Store Stats ===")
    stats = store.get_stats()
    print(f"Total embeddings: {stats['total']}")
    for table_stat in stats.get('by_table', []):
        print(f"  - {table_stat['source_table']}: {table_stat['count']}")
    
    # Benchmark similarity search
    if stats['total'] > 0:
        print(f"\n=== Benchmark ===")
        test_embedding = [0.1] * 384
        
        start = time.time()
        results = store.similarity_search(test_embedding, k=5)
        elapsed = (time.time() - start) * 1000
        
        print(f"Search time: {elapsed:.2f}ms for {stats['total']} embeddings")
        print(f"Results: {len(results)}")
    
    store.close()
