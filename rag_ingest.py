# RAG Ingestion Script - Initial Embedding Population
"""
Script to populate the RAG embeddings table with data from all 8 MySQL tables.
Run this script to initialize or refresh all embeddings.
"""

import sys
import time
from datetime import datetime
from typing import Optional

from rag_config import DATASET_TABLES, TABLE_NAMES
from rag_embeddings import get_embedder, HybridEmbedder
from rag_mysql_store import get_vector_store, MySQLVectorStore
from rag_dataset_processor import get_processor, DatasetProcessor


class RAGIngestion:
    """
    Handles initial and incremental data ingestion into RAG system.
    """
    
    def __init__(self, 
                 use_hybrid: bool = True,
                 batch_size: int = 50):
        """
        Initialize ingestion.
        
        Args:
            use_hybrid: Use hybrid embeddings (local + OpenAI)
            batch_size: Number of records to process before showing progress
        """
        self.use_hybrid = use_hybrid
        self.batch_size = batch_size
        
        self.embedder: Optional[HybridEmbedder] = None
        self.store: Optional[MySQLVectorStore] = None
        self.processor: Optional[DatasetProcessor] = None
        
        self.stats = {
            "tables_processed": 0,
            "records_processed": 0,
            "records_failed": 0,
            "total_time": 0
        }
    
    def _init_components(self):
        """Initialize all RAG components."""
        print("Initializing RAG components...")
        self.embedder = get_embedder(use_openai=self.use_hybrid)
        self.store = get_vector_store()
        self.processor = get_processor()
        print("Components initialized!")
    
    def ingest_table(self, table_name: str, 
                     limit: Optional[int] = None,
                     show_progress: bool = True) -> int:
        """
        Ingest all records from a single table.
        
        Args:
            table_name: Name of table to ingest
            limit: Optional limit on records
            show_progress: Show progress messages
            
        Returns:
            Number of records successfully ingested
        """
        if show_progress:
            print(f"\n  Processing {table_name}...")
        
        # Get table config
        table_config = None
        for config in DATASET_TABLES:
            if config["name"] == table_name:
                table_config = config
                break
        
        if not table_config:
            print(f"    ERROR: Unknown table {table_name}")
            return 0
        
        success_count = 0
        fail_count = 0
        batch_count = 0
        
        for item in self.processor.process_table(table_name, limit):
            try:
                # Generate embedding
                embedding = self.embedder.embed(
                    item["text"], 
                    use_hybrid=self.use_hybrid
                )
                
                # Store in vector store
                self.store.upsert(
                    source_table=table_name,
                    record_id=item["record_id"],
                    content_text=item["text"],
                    embedding=embedding,
                    metadata={"primary_key": table_config.get("primary_key")}
                )
                
                success_count += 1
                batch_count += 1
                
                # Progress update
                if show_progress and batch_count >= self.batch_size:
                    print(f"    Processed {success_count} records...")
                    batch_count = 0
                    
            except Exception as e:
                fail_count += 1
                if fail_count <= 3:  # Only show first 3 errors
                    print(f"    ERROR on record {item['record_id']}: {e}")
        
        if show_progress:
            print(f"    ✓ Completed: {success_count} success, {fail_count} failed")
        
        self.stats["records_processed"] += success_count
        self.stats["records_failed"] += fail_count
        
        return success_count
    
    def ingest_all(self, 
                   tables: Optional[list] = None,
                   limit_per_table: Optional[int] = None,
                   clear_existing: bool = False) -> dict:
        """
        Ingest all tables into RAG system.
        
        Args:
            tables: List of tables to ingest (None = all tables)
            limit_per_table: Optional limit per table
            clear_existing: Clear existing embeddings before ingesting
            
        Returns:
            Stats dictionary
        """
        start_time = datetime.now()
        
        print("=" * 60)
        print("RAG Data Ingestion")
        print(f"Started at: {start_time}")
        print(f"Hybrid embeddings: {self.use_hybrid}")
        print("=" * 60)
        
        # Initialize components
        self._init_components()
        
        # Clear if requested
        if clear_existing:
            print("\nClearing existing embeddings...")
            self.store.clear_table()
            print("  ✓ Cleared")
        
        # Determine tables to process
        tables_to_process = tables or TABLE_NAMES
        print(f"\nTables to process: {len(tables_to_process)}")
        
        # Process each table
        for table_name in tables_to_process:
            self.ingest_table(
                table_name,
                limit=limit_per_table,
                show_progress=True
            )
            self.stats["tables_processed"] += 1
        
        # Final stats
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        self.stats["total_time"] = duration
        
        print("\n" + "=" * 60)
        print("Ingestion Complete!")
        print(f"  Tables processed: {self.stats['tables_processed']}")
        print(f"  Records processed: {self.stats['records_processed']}")
        print(f"  Records failed: {self.stats['records_failed']}")
        print(f"  Total time: {duration:.1f} seconds")
        print(f"  Total embeddings: {self.store.count_embeddings()}")
        print("=" * 60)
        
        return self.stats
    
    def verify_ingestion(self) -> bool:
        """
        Verify that ingestion was successful.
        
        Returns:
            True if verification passes
        """
        print("\nVerifying ingestion...")
        
        if not self.store:
            self._init_components()
        
        all_ok = True
        
        for table_name in TABLE_NAMES:
            count = self.store.count_embeddings(table_name)
            source_count = len(list(self.processor.process_table(table_name)))
            
            status = "✓" if count > 0 else "✗"
            print(f"  {status} {table_name}: {count} embeddings (source: {source_count})")
            
            if count == 0:
                all_ok = False
        
        return all_ok


def main():
    """Main entry point for ingestion script."""
    import argparse
    
    parser = argparse.ArgumentParser(
        description="RAG Data Ingestion Script"
    )
    parser.add_argument(
        "--table", "-t",
        help="Specific table to ingest (default: all)"
    )
    parser.add_argument(
        "--limit", "-l",
        type=int,
        help="Limit records per table (default: no limit)"
    )
    parser.add_argument(
        "--clear", "-c",
        action="store_true",
        help="Clear existing embeddings before ingesting"
    )
    parser.add_argument(
        "--local-only",
        action="store_true",
        help="Use local embeddings only (no OpenAI)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Only verify existing ingestion"
    )
    
    args = parser.parse_args()
    
    ingestion = RAGIngestion(
        use_hybrid=not args.local_only,
        batch_size=50
    )
    
    if args.verify:
        ingestion.verify_ingestion()
    else:
        tables = [args.table] if args.table else None
        ingestion.ingest_all(
            tables=tables,
            limit_per_table=args.limit,
            clear_existing=args.clear
        )
        ingestion.verify_ingestion()


if __name__ == "__main__":
    main()
