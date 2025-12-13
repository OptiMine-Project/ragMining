# RAG Scheduler for Mining AI System
"""
Scheduled embedding updates every 15 minutes.
Fetches data from MySQL tables and updates embeddings.
"""

import mysql.connector
from mysql.connector import Error
from datetime import datetime
from typing import List, Dict, Any, Optional
import threading
import time

from rag_config import (
    MYSQL_CONFIG,
    DATASET_TABLES,
    TABLE_NAMES,
    UPDATE_INTERVAL_MINUTES
)
from rag_embeddings import get_embedder
from rag_mysql_store import get_vector_store


class RAGScheduler:
    """
    Scheduler that refreshes embeddings from MySQL tables periodically.
    """
    
    def __init__(self, interval_minutes: int = UPDATE_INTERVAL_MINUTES):
        """
        Initialize the scheduler.
        
        Args:
            interval_minutes: Refresh interval in minutes (default: 15)
        """
        self.interval_seconds = interval_minutes * 60
        self.embedder = None
        self.store = None
        self._running = False
        self._thread = None
        
        print(f"RAG Scheduler initialized with {interval_minutes}-minute interval")
    
    def _get_mysql_connection(self):
        """Get a new MySQL connection."""
        return mysql.connector.connect(**MYSQL_CONFIG)
    
    def _record_to_text(self, table_config: Dict, record: Dict) -> str:
        """
        Convert a database record to text for embedding.
        
        Args:
            table_config: Table configuration from DATASET_TABLES
            record: Database record as dict
            
        Returns:
            Text representation of the record
        """
        text_columns = table_config.get("text_columns", [])
        table_name = table_config["name"]
        description = table_config.get("description", "")
        
        # Build text representation
        parts = [f"[{table_name}] {description}:"]
        
        for col in text_columns:
            if col in record and record[col]:
                parts.append(f"{col}={record[col]}")
        
        # Add numeric values for context
        for key, value in record.items():
            if key not in text_columns and value is not None:
                if isinstance(value, (int, float)):
                    parts.append(f"{key}={value}")
        
        return " | ".join(parts)
    
    def _fetch_table_records(self, table_name: str) -> List[Dict]:
        """
        Fetch all records from a table.
        
        Args:
            table_name: Name of table to fetch
            
        Returns:
            List of records as dicts
        """
        conn = self._get_mysql_connection()
        cursor = conn.cursor(dictionary=True)
        
        try:
            cursor.execute(f"SELECT * FROM {table_name}")
            records = cursor.fetchall()
            return records
        except Error as e:
            print(f"Error fetching from {table_name}: {e}")
            return []
        finally:
            cursor.close()
            conn.close()
    
    def _get_table_config(self, table_name: str) -> Optional[Dict]:
        """Get table configuration by name."""
        for config in DATASET_TABLES:
            if config["name"] == table_name:
                return config
        return None
    
    def refresh_table(self, table_name: str) -> int:
        """
        Refresh embeddings for a single table.
        
        Args:
            table_name: Name of table to refresh
            
        Returns:
            Number of records processed
        """
        table_config = self._get_table_config(table_name)
        if not table_config:
            print(f"Unknown table: {table_name}")
            return 0
        
        primary_key = table_config.get("primary_key", "id")
        
        # Fetch records
        records = self._fetch_table_records(table_name)
        if not records:
            print(f"  No records in {table_name}")
            return 0
        
        # Process each record
        count = 0
        for record in records:
            try:
                # Get primary key value
                record_id = str(record.get(primary_key, count))
                
                # Convert to text
                text = self._record_to_text(table_config, record)
                
                # Generate embedding
                embedding = self.embedder.embed(text, use_hybrid=True)
                
                # Store in vector store
                self.store.upsert(
                    source_table=table_name,
                    record_id=record_id,
                    content_text=text,
                    embedding=embedding,
                    metadata={"primary_key": primary_key}
                )
                
                count += 1
            except Exception as e:
                print(f"  Error processing record in {table_name}: {e}")
        
        return count
    
    def refresh_all_tables(self):
        """Refresh embeddings for all configured tables."""
        start_time = datetime.now()
        print(f"\n[{start_time}] Starting embeddings refresh...")
        
        # Initialize components if needed
        if self.embedder is None:
            self.embedder = get_embedder()
        if self.store is None:
            self.store = get_vector_store()
        
        total_count = 0
        for table_name in TABLE_NAMES:
            print(f"  Refreshing {table_name}...")
            count = self.refresh_table(table_name)
            print(f"    Processed {count} records")
            total_count += count
        
        end_time = datetime.now()
        duration = (end_time - start_time).total_seconds()
        
        print(f"[{end_time}] Refresh complete: {total_count} records in {duration:.1f}s")
        print(f"  Total embeddings in store: {self.store.count_embeddings()}")
    
    def _scheduler_loop(self):
        """Background thread loop for scheduled refresh."""
        while self._running:
            try:
                self.refresh_all_tables()
            except Exception as e:
                print(f"Error in scheduler refresh: {e}")
            
            # Wait for next interval
            time.sleep(self.interval_seconds)
    
    def start(self, immediate_refresh: bool = True):
        """
        Start the background scheduler.
        
        Args:
            immediate_refresh: If True, run refresh immediately on start
        """
        if self._running:
            print("Scheduler already running")
            return
        
        self._running = True
        
        # Run immediate refresh if requested
        if immediate_refresh:
            print("Running immediate refresh on scheduler start...")
            try:
                self.refresh_all_tables()
            except Exception as e:
                print(f"Error in immediate refresh: {e}")
        
        # Start background thread
        self._thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._thread.start()
        
        print(f"Scheduler started (interval: {UPDATE_INTERVAL_MINUTES} minutes)")
    
    def stop(self):
        """Stop the background scheduler."""
        self._running = False
        if self._thread:
            self._thread.join(timeout=5)
        print("Scheduler stopped")
    
    def is_running(self) -> bool:
        """Check if scheduler is running."""
        return self._running


# Singleton instance
_scheduler_instance: Optional[RAGScheduler] = None


def get_scheduler() -> RAGScheduler:
    """Get or create the singleton scheduler instance."""
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = RAGScheduler()
    return _scheduler_instance


if __name__ == "__main__":
    # Test the scheduler with immediate refresh
    scheduler = get_scheduler()
    
    print("Testing RAG Scheduler...")
    print("Running single refresh (no background scheduling)...")
    
    scheduler.refresh_all_tables()
    
    print("\nScheduler test complete!")
