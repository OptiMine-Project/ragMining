# RAG Retriever for Mining AI System
"""
High-level retrieval service that combines embeddings and vector store
to provide context for AI recommendations and chat.
"""

from typing import List, Dict, Any, Optional
import json

from rag_embeddings import get_embedder, HybridEmbedder
from rag_mysql_store import get_vector_store, MySQLVectorStore
from rag_config import TABLE_NAMES, DEFAULT_TOP_K


class RAGRetriever:
    """
    Retrieval service for RAG system.
    Provides context retrieval for AI Recommendation and Chatbox.
    """
    
    def __init__(self, embedder: Optional[HybridEmbedder] = None,
                 store: Optional[MySQLVectorStore] = None):
        """
        Initialize the retriever.
        
        Args:
            embedder: Hybrid embedder instance (uses singleton if None)
            store: Vector store instance (uses singleton if None)
        """
        self.embedder = embedder or get_embedder()
        self.store = store or get_vector_store()
    
    def search(self, query: str, 
               k: int = DEFAULT_TOP_K,
               tables: Optional[List[str]] = None
               ) -> List[Dict[str, Any]]:
        """
        Search for relevant context based on query.
        
        Args:
            query: Search query text
            k: Number of results to return
            tables: Filter by specific tables (None = all)
            
        Returns:
            List of search results with content and similarity
        """
        # Generate embedding for query
        query_embedding = self.embedder.embed(query, use_hybrid=True)
        
        # Search in vector store
        results = self.store.similarity_search(
            query_embedding=query_embedding,
            k=k,
            source_tables=tables
        )
        
        return results
    
    def get_context_for_recommendation(self, 
                                        ml_output: Dict[str, Any],
                                        user_prompt: Optional[str] = None,
                                        k: int = 10
                                        ) -> str:
        """
        Get context string for AI Recommendation system.
        
        Args:
            ml_output: Output from ML models (weather, capacity, production)
            user_prompt: Optional user question
            k: Number of context items to retrieve
            
        Returns:
            Formatted context string for LLM prompt
        """
        # Build search query from ML output and user prompt
        query_parts = []
        
        # Extract key info from ML output
        if "weather_forecast" in ml_output and ml_output["weather_forecast"]:
            weather = ml_output["weather_forecast"][0] if isinstance(ml_output["weather_forecast"], list) else ml_output["weather_forecast"]
            if isinstance(weather, dict):
                query_parts.append(f"cuaca {weather.get('weather_classification', '')}")
        
        if "capacity_forecast" in ml_output and ml_output["capacity_forecast"]:
            capacity = ml_output["capacity_forecast"][0] if isinstance(ml_output["capacity_forecast"], list) else ml_output["capacity_forecast"]
            if isinstance(capacity, dict):
                query_parts.append(f"kapasitas {capacity.get('mine_id', '')} {capacity.get('road_condition', '')}")
        
        if user_prompt:
            query_parts.append(user_prompt)
        
        # Combine into search query
        search_query = " ".join(query_parts) if query_parts else "kondisi operasional tambang"
        
        # Search with relevant tables
        relevant_tables = [
            "weather_data",
            "road_condition", 
            "equipment_inventory",
            "production_constraints",
            "shipping_schedule"
        ]
        
        results = self.search(search_query, k=k, tables=relevant_tables)
        
        # Format as context string
        return self._format_context(results)
    
    def get_context_for_chat(self,
                              user_message: str,
                              ml_output: Optional[Dict] = None,
                              recommendation: Optional[str] = None,
                              k: int = 5
                              ) -> str:
        """
        Get context string for Chatbox.
        
        Args:
            user_message: User's chat message
            ml_output: Optional ML output from previous prediction
            recommendation: Optional recommendation text
            k: Number of context items
            
        Returns:
            Formatted context string for chat LLM
        """
        # Build search query
        query_parts = [user_message]
        
        # Add ML context if available
        if ml_output:
            # Extract mine_id if present
            for key in ["capacity_forecast", "production_plan"]:
                if key in ml_output and ml_output[key]:
                    data = ml_output[key]
                    if isinstance(data, list) and data:
                        data = data[0]
                    if isinstance(data, dict) and "mine_id" in data:
                        query_parts.append(data["mine_id"])
                        break
        
        search_query = " ".join(query_parts)
        
        # Search all tables for chat context
        results = self.search(search_query, k=k, tables=None)
        
        return self._format_context(results)
    
    def _format_context(self, results: List[Dict[str, Any]]) -> str:
        """Format search results as context string."""
        if not results:
            return "Tidak ada konteks relevan dari database."
        
        context_parts = []
        for i, result in enumerate(results, 1):
            source = result["source_table"].replace("_", " ").title()
            similarity_pct = int(result["similarity"] * 100)
            content = result["content_text"]
            
            context_parts.append(
                f"{i}. [{source}] (relevansi: {similarity_pct}%)\n   {content}"
            )
        
        return "\n\n".join(context_parts)
    
    def get_table_summary(self, table_name: str, k: int = 3) -> str:
        """
        Get a quick summary of a specific table's data.
        
        Args:
            table_name: Name of table
            k: Number of sample records
            
        Returns:
            Summary string
        """
        # Generic query for the table
        results = self.search(
            query=f"data dari {table_name}",
            k=k,
            tables=[table_name]
        )
        
        if not results:
            return f"Tidak ada data dalam tabel {table_name}."
        
        summary_parts = [f"Contoh data dari {table_name}:"]
        for result in results:
            summary_parts.append(f"  - {result['content_text']}")
        
        return "\n".join(summary_parts)


# Singleton instance
_retriever_instance: Optional[RAGRetriever] = None


def get_retriever() -> RAGRetriever:
    """Get or create singleton retriever instance."""
    global _retriever_instance
    if _retriever_instance is None:
        _retriever_instance = RAGRetriever()
    return _retriever_instance


if __name__ == "__main__":
    # Test the retriever
    retriever = get_retriever()
    
    print("\nTesting RAG Retriever...")
    
    # Test basic search
    results = retriever.search("kondisi jalan di MINE_1", k=3)
    print(f"\nSearch results: {len(results)}")
    for r in results:
        print(f"  - [{r['source_table']}] {r['similarity']:.2f}: {r['content_text'][:60]}...")
    
    # Test recommendation context
    ml_output = {
        "weather_forecast": [{"weather_classification": "Hujan Ringan"}],
        "capacity_forecast": [{"mine_id": "MINE_1", "road_condition": "Good"}]
    }
    context = retriever.get_context_for_recommendation(ml_output)
    print(f"\nRecommendation context:\n{context[:500]}...")
    
    print("\nRetriever test complete!")
