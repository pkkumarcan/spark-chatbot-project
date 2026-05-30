# ==============================================================================
# Spark Chatbot Project - SQLite Persistent Job Store (aiosqlite)
# ==============================================================================

import os
import aiosqlite
import logging
from datetime import datetime, timezone

logger = logging.getLogger("spark.database")

# standardizing DB URL support
db_url = os.getenv("DATABASE_URL", os.getenv("DATABASE_PATH", "jobs.db"))
if db_url.startswith("sqlite+aiosqlite:///"):
    DB_PATH = db_url.replace("sqlite+aiosqlite:///", "")
elif db_url.startswith("sqlite:///"):
    DB_PATH = db_url.replace("sqlite:///", "")
else:
    DB_PATH = db_url

# Persistent connection pool instance shared across applications lifespan
_db_connection = None

def get_db_connection() -> aiosqlite.Connection:
    global _db_connection
    if _db_connection is None:
        raise RuntimeError("Database connection is not initialized. Call init_db() first.")
    return _db_connection

async def init_db():
    """Initializes the SQLite database and creates the jobs table if it doesn't exist."""
    global _db_connection
    if _db_connection is None:
        _db_connection = await aiosqlite.connect(DB_PATH)
        
    db = _db_connection
    await db.execute("""
        CREATE TABLE IF NOT EXISTS jobs (
            job_id TEXT PRIMARY KEY,
            model TEXT NOT NULL,
            status TEXT NOT NULL,
            created_at TIMESTAMP NOT NULL,
            completed_at TIMESTAMP,
            output_file TEXT,
            error TEXT,
            target_gpu TEXT
        )
    """)
    await db.commit()
    
    # Check if target_gpu column exists securely using table info inspection
    try:
        async with db.execute("PRAGMA table_info(jobs)") as cursor:
            columns = [row[1] for row in await cursor.fetchall()]
        if "target_gpu" not in columns:
            await db.execute("ALTER TABLE jobs ADD COLUMN target_gpu TEXT")
            await db.commit()
            logger.info("Migrated database: added target_gpu column to jobs table.")
    except Exception as e:
        logger.error(f"Database schema migration check failed: {e}")
            
    logger.info(f"Database initialized at {DB_PATH}")

async def close_db():
    """Gracefully shuts down the persistent shared database connection."""
    global _db_connection
    if _db_connection:
        await _db_connection.close()
        _db_connection = None
        logger.info("Shared database connection closed gracefully.")

async def create_job(job_id: str, model: str, status: str = "pending", target_gpu: str = None):
    """Inserts a new asynchronous job record into the database."""
    db = get_db_connection()
    await db.execute(
        "INSERT INTO jobs (job_id, model, status, created_at, target_gpu) VALUES (?, ?, ?, ?, ?)",
        (job_id, model, status, datetime.now(timezone.utc).isoformat(), target_gpu)
    )
    await db.commit()
    logger.info(f"Created job {job_id} for model {model} on GPU {target_gpu}")

async def update_job(job_id: str, status: str, output_file: str = None, error: str = None):
    """Updates an existing job's status, output file path, or error trace."""
    completed_time = datetime.now(timezone.utc).isoformat() if status in ["completed", "failed"] else None
    db = get_db_connection()
    if completed_time:
        await db.execute(
            "UPDATE jobs SET status = ?, output_file = ?, error = ?, completed_at = ? WHERE job_id = ?",
            (status, output_file, error, completed_time, job_id)
        )
    else:
        await db.execute(
            "UPDATE jobs SET status = ?, output_file = ?, error = ? WHERE job_id = ?",
            (status, output_file, error, job_id)
        )
    await db.commit()
    logger.info(f"Updated job {job_id} to status: {status}")

async def get_job(job_id: str) -> dict:
    """Retrieves a single job record by its ID."""
    db = get_db_connection()
    db.row_factory = aiosqlite.Row
    async with db.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)) as cursor:
        row = await cursor.fetchone()
        if row:
            return dict(row)
    return None

async def get_expired_jobs(ttl_seconds: int = 3600) -> list:
    """Retrieves all completed or failed jobs older than the specified TTL (default 1 hour)."""
    db = get_db_connection()
    db.row_factory = aiosqlite.Row
    async with db.execute(
        "SELECT * FROM jobs WHERE status IN ('completed', 'failed') AND completed_at IS NOT NULL"
    ) as cursor:
        rows = await cursor.fetchall()
        expired = []
        now = datetime.now(timezone.utc)
        for r in rows:
            try:
                comp_time = datetime.fromisoformat(r["completed_at"])
                if (now - comp_time).total_seconds() > ttl_seconds:
                    expired.append(dict(r))
            except Exception as e:
                logger.error(f"Error parsing date for job {r['job_id']}: {e}")
        return expired

async def delete_job(job_id: str):
    """Deletes a job record from the database."""
    db = get_db_connection()
    await db.execute("DELETE FROM jobs WHERE job_id = ?", (job_id,))
    await db.commit()
    logger.info(f"Deleted job {job_id} from database")
