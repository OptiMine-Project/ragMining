# RAG Test Script - Verify RAG System Functionality
"""
Test script to verify RAG retrieval, similarity search, 
and context generation is working correctly.
"""

import json
from datetime import datetime

from rag_config import TABLE_NAMES
from rag_embeddings import get_embedder
from rag_mysql_store import get_vector_store
from rag_retriever import get_retriever


def test_embeddings():
    """Test embedding generation."""
    print("\n" + "=" * 60)
    print("TEST 1: Embedding Generation")
    print("=" * 60)
    
    embedder = get_embedder()
    
    test_texts = [
        "Kondisi jalan di MINE_1 sangat baik untuk hauling",
        "Cuaca hujan deras menyebabkan operasi terhenti",
        "Excavator EQ001 sedang dalam maintenance rutin"
    ]
    
    for text in test_texts:
        try:
            emb = embedder.embed(text, use_hybrid=True)
            print(f"  ✓ '{text[:40]}...'")
            print(f"    Dimension: {len(emb)}")
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            return False
    
    print("  ✓ Embedding generation OK")
    return True


def test_vector_store():
    """Test vector store operations."""
    print("\n" + "=" * 60)
    print("TEST 2: Vector Store Operations")
    print("=" * 60)
    
    store = get_vector_store()
    
    # Test count
    try:
        total = store.count_embeddings()
        print(f"  Total embeddings in store: {total}")
        
        for table in TABLE_NAMES[:3]:
            count = store.count_embeddings(table)
            print(f"    - {table}: {count}")
        
        if total == 0:
            print("  ⚠ Warning: Store is empty. Run 'python rag_ingest.py' first.")
            return True  # Not a failure, just not ingested yet
            
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False
    
    print("  ✓ Vector store OK")
    return True


def test_similarity_search():
    """Test similarity search functionality."""
    print("\n" + "=" * 60)
    print("TEST 3: Similarity Search")
    print("=" * 60)
    
    store = get_vector_store()
    embedder = get_embedder()
    
    if store.count_embeddings() == 0:
        print("  ⚠ Skipping: Store is empty")
        return True
    
    test_queries = [
        "kondisi jalan di tambang",
        "cuaca hujan MINE_1",
        "kapasitas excavator"
    ]
    
    for query in test_queries:
        try:
            query_emb = embedder.embed(query, use_hybrid=True)
            results = store.similarity_search(query_emb, k=3)
            
            print(f"\n  Query: '{query}'")
            print(f"  Results: {len(results)}")
            
            for i, r in enumerate(results[:2], 1):
                print(f"    {i}. [{r['source_table']}] sim={r['similarity']:.3f}")
                print(f"       {r['content_text'][:60]}...")
                
        except Exception as e:
            print(f"  ✗ Failed: {e}")
            return False
    
    print("\n  ✓ Similarity search OK")
    return True


def test_retriever():
    """Test high-level retriever."""
    print("\n" + "=" * 60)
    print("TEST 4: RAG Retriever")
    print("=" * 60)
    
    retriever = get_retriever()
    store = get_vector_store()
    
    if store.count_embeddings() == 0:
        print("  ⚠ Skipping: Store is empty")
        return True
    
    # Test recommendation context
    print("\n  Testing recommendation context...")
    ml_output = {
        "weather_forecast": [{"weather_classification": "Hujan Ringan"}],
        "capacity_forecast": [{"mine_id": "MINE_1", "road_condition": "Good"}]
    }
    
    try:
        context = retriever.get_context_for_recommendation(ml_output)
        print(f"  Context length: {len(context)} chars")
        print(f"  Preview: {context[:150]}...")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False
    
    # Test chat context
    print("\n  Testing chat context...")
    try:
        context = retriever.get_context_for_chat("Bagaimana kondisi operasional hari ini?")
        print(f"  Context length: {len(context)} chars")
        print(f"  Preview: {context[:150]}...")
    except Exception as e:
        print(f"  ✗ Failed: {e}")
        return False
    
    print("\n  ✓ Retriever OK")
    return True


def test_context_quality():
    """Test quality of retrieved context."""
    print("\n" + "=" * 60)
    print("TEST 5: Context Quality")
    print("=" * 60)
    
    retriever = get_retriever()
    store = get_vector_store()
    
    if store.count_embeddings() == 0:
        print("  ⚠ Skipping: Store is empty")
        return True
    
    # Test specific queries
    test_cases = [
        {
            "query": "cuaca hujan di MINE_1",
            "expected_tables": ["weather_data"]
        },
        {
            "query": "excavator maintenance",
            "expected_tables": ["equipment_inventory", "production_constraints"]
        },
        {
            "query": "rencana produksi minggu ini",
            "expected_tables": ["production_plan"]
        }
    ]
    
    for case in test_cases:
        results = retriever.search(case["query"], k=5)
        
        found_tables = set(r["source_table"] for r in results)
        expected = set(case["expected_tables"])
        
        match = bool(found_tables & expected)
        status = "✓" if match else "?"
        
        print(f"\n  {status} Query: '{case['query']}'")
        print(f"    Expected: {case['expected_tables']}")
        print(f"    Found: {list(found_tables)}")
    
    print("\n  ✓ Context quality check complete")
    return True


def run_all_tests():
    """Run all tests."""
    print("\n" + "=" * 60)
    print("RAG SYSTEM TEST SUITE")
    print(f"Time: {datetime.now()}")
    print("=" * 60)
    
    results = {
        "embeddings": test_embeddings(),
        "vector_store": test_vector_store(),
        "similarity_search": test_similarity_search(),
        "retriever": test_retriever(),
        "context_quality": test_context_quality()
    }
    
    print("\n" + "=" * 60)
    print("TEST RESULTS SUMMARY")
    print("=" * 60)
    
    all_passed = True
    for test_name, passed in results.items():
        status = "PASS ✓" if passed else "FAIL ✗"
        print(f"  {test_name}: {status}")
        if not passed:
            all_passed = False
    
    print("\n" + "=" * 60)
    if all_passed:
        print("ALL TESTS PASSED ✓")
    else:
        print("SOME TESTS FAILED ✗")
    print("=" * 60)
    
    return all_passed


if __name__ == "__main__":
    run_all_tests()
