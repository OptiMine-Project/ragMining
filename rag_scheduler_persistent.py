# Persistent RAG Scheduler for Mining AI System
"""
Persistent scheduler using APScheduler with SQLite jobstore.
Jobs survive server restarts.

Features:
- SQLite-based job persistence
- Automatic recovery after restart
- Configurable intervals
- Job status monitoring
"""

import os
import json
from datetime import datetime
from typing import Optional, Dict, Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.jobstores.sqlalchemy import SQLAlchemyJobStore
from apscheduler.executors.pool import ThreadPoolExecutor
from apscheduler.triggers.interval import IntervalTrigger

from rag_config import UPDATE_INTERVAL_MINUTES, TABLE_NAMES, DATASET_TABLES

# Try to import logging
try:
    from logging_config import log_info, log_error, log_warning
except ImportError:
    def log_info(msg): print(f"[INFO] {msg}")
    def log_error(msg, exc_info=False): print(f"[ERROR] {msg}")
    def log_warning(msg): print(f"[WARNING] {msg}")


# =============================================================================
# Configuration
# =============================================================================
SCHEDULER_DB_PATH = os.path.join(os.path.dirname(__file__), "scheduler_jobs.db")
STATUS_FILE_PATH = os.path.join(os.path.dirname(__file__), "scheduler_status.json")
JOB_ID = "rag_refresh_job"


# =============================================================================
# Standalone Job Function (must be importable, not an instance method)
# =============================================================================
def refresh_all_embeddings():
    """
    Standalone job function - refreshes all embeddings.
    This is called by the scheduler.
    """
    from rag_embeddings import get_embedder
    from rag_mysql_store import get_vector_store
    from rag_dataset_processor import get_processor
    
    start_time = datetime.now()
    log_info(f"[{start_time}] Starting scheduled embeddings refresh...")
    
    try:
        embedder = get_embedder()
        store = get_vector_store()
        processor = get_processor()
        
        total_count = 0
        for table_name in TABLE_NAMES:
            count = _refresh_single_table(table_name, embedder, store, processor)
            total_count += count
            log_info(f"  - {table_name}: {count} records")
        
        duration = (datetime.now() - start_time).total_seconds()
        log_info(f"Refresh complete: {total_count} records in {duration:.1f}s")
        
        # Save status
        _save_run_status(True, total_count, duration)
        
    except Exception as e:
        log_error(f"Scheduler refresh failed: {e}", exc_info=True)
        _save_run_status(False, 0, 0, str(e))


def _refresh_single_table(table_name: str, embedder, store, processor) -> int:
    """Refresh embeddings for a single table."""
    table_config = None
    for config in DATASET_TABLES:
        if config["name"] == table_name:
            table_config = config
            break
    
    if not table_config:
        return 0
    
    count = 0
    for item in processor.process_table(table_name):
        try:
            embedding = embedder.embed(item["text"], use_hybrid=True)
            store.upsert(
                source_table=table_name,
                record_id=item["record_id"],
                content_text=item["text"],
                embedding=embedding,
                metadata={"primary_key": table_config.get("primary_key")}
            )
            count += 1
        except Exception as e:
            log_warning(f"Failed to process record in {table_name}: {e}")
    
    return count


def _save_run_status(success: bool, record_count: int, 
                     duration: float, error: str = None):
    """Save last run status to a file."""
    status = {
        "last_run": datetime.now().isoformat(),
        "success": success,
        "record_count": record_count,
        "duration_seconds": duration,
        "error": error
    }
    
    with open(STATUS_FILE_PATH, "w") as f:
        json.dump(status, f, indent=2)


# =============================================================================
# Scheduler Manager Class
# =============================================================================
class PersistentRAGScheduler:
    """
    Persistent scheduler manager.
    Uses SQLite to store job state.
    """
    
    def __init__(self, interval_minutes: int = UPDATE_INTERVAL_MINUTES):
        self.interval_minutes = interval_minutes
        self.scheduler: Optional[BackgroundScheduler] = None
        self._setup_scheduler()
    
    def _setup_scheduler(self):
        """Configure APScheduler with SQLite jobstore."""
        jobstores = {
            'default': SQLAlchemyJobStore(url=f'sqlite:///{SCHEDULER_DB_PATH}')
        }
        
        executors = {
            'default': ThreadPoolExecutor(max_workers=2)
        }
        
        job_defaults = {
            'coalesce': True,
            'max_instances': 1,
            'misfire_grace_time': 60 * 5
        }
        
        self.scheduler = BackgroundScheduler(
            jobstores=jobstores,
            executors=executors,
            job_defaults=job_defaults,
            timezone='Asia/Jakarta'
        )
        
        log_info(f"Scheduler configured with SQLite at: {SCHEDULER_DB_PATH}")
    
    def start(self, run_immediately: bool = False):
        """Start the scheduler."""
        if self.scheduler.running:
            log_warning("Scheduler already running")
            return
        
        # Start scheduler first
        self.scheduler.start()
        log_info("Scheduler started (persistent mode)")
        
        # Check if job already exists
        existing_job = self.scheduler.get_job(JOB_ID)
        
        if existing_job is None:
            # Add new job using standalone function
            self.scheduler.add_job(
                func=refresh_all_embeddings,  # Use standalone function
                trigger=IntervalTrigger(minutes=self.interval_minutes),
                id=JOB_ID,
                name="RAG Embeddings Refresh",
                replace_existing=True
            )
            log_info(f"Added job: refresh every {self.interval_minutes} minutes")
        else:
            log_info(f"Recovered existing job from database")
            log_info(f"Next run: {existing_job.next_run_time}")
        
        if run_immediately:
            log_info("Running immediate refresh...")
            refresh_all_embeddings()
    
    def stop(self):
        """Stop the scheduler gracefully."""
        if self.scheduler and self.scheduler.running:
            self.scheduler.shutdown(wait=True)
            log_info("Scheduler stopped")
    
    def pause(self):
        """Pause the scheduled job."""
        self.scheduler.pause_job(JOB_ID)
        log_info("Scheduler paused")
    
    def resume(self):
        """Resume the scheduled job."""
        self.scheduler.resume_job(JOB_ID)
        log_info("Scheduler resumed")
    
    def get_next_run_time(self) -> Optional[str]:
        """Get next scheduled run time."""
        job = self.scheduler.get_job(JOB_ID)
        if job and job.next_run_time:
            return job.next_run_time.isoformat()
        return None
    
    def get_status(self) -> Dict[str, Any]:
        """Get scheduler status."""
        job = self.scheduler.get_job(JOB_ID) if self.scheduler else None
        
        # Load last run status
        last_run = None
        if os.path.exists(STATUS_FILE_PATH):
            with open(STATUS_FILE_PATH) as f:
                last_run = json.load(f)
        
        return {
            "running": self.scheduler.running if self.scheduler else False,
            "job_exists": job is not None,
            "next_run": job.next_run_time.isoformat() if job and job.next_run_time else None,
            "interval_minutes": self.interval_minutes,
            "last_run": last_run,
            "db_path": SCHEDULER_DB_PATH
        }
    
    def trigger_now(self):
        """Manually trigger refresh now."""
        log_info("Manual trigger requested")
        refresh_all_embeddings()


# =============================================================================
# Singleton
# =============================================================================
_scheduler_instance: Optional[PersistentRAGScheduler] = None


def get_persistent_scheduler() -> PersistentRAGScheduler:
    """Get or create singleton scheduler."""
    global _scheduler_instance
    if _scheduler_instance is None:
        _scheduler_instance = PersistentRAGScheduler()
    return _scheduler_instance


# =============================================================================
# CLI
# =============================================================================
if __name__ == "__main__":
    import argparse
    import time
    
    parser = argparse.ArgumentParser(description="Persistent RAG Scheduler")
    parser.add_argument("--start", action="store_true", help="Start scheduler")
    parser.add_argument("--run-now", action="store_true", help="Run refresh immediately")
    parser.add_argument("--status", action="store_true", help="Show status")
    parser.add_argument("--interval", type=int, default=15, help="Interval in minutes")
    
    args = parser.parse_args()
    
    if args.status:
        scheduler = get_persistent_scheduler()
        print(json.dumps(scheduler.get_status(), indent=2))
    
    elif args.run_now:
        print("Running refresh now...")
        refresh_all_embeddings()
    
    elif args.start:
        scheduler = PersistentRAGScheduler(interval_minutes=args.interval)
        print(f"Starting scheduler (interval: {args.interval} minutes)...")
        scheduler.start(run_immediately=True)
        
        try:
            while True:
                time.sleep(60)
                status = scheduler.get_status()
                print(f"[{datetime.now()}] Next run: {status['next_run']}")
        except KeyboardInterrupt:
            scheduler.stop()
            print("\nScheduler stopped")
    
    else:
        parser.print_help()
