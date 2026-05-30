# ==============================================================================
# Spark Chatbot Project - APScheduler Background File & DB Cleanup Engine
# ==============================================================================

import os
import logging
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from database import get_expired_jobs, delete_job

logger = logging.getLogger("spark.scheduler")
scheduler = AsyncIOScheduler()

async def cleanup_expired_jobs():
    """APScheduler task: Queries database for expired jobs, purges output files, and clears DB records."""
    logger.info("Starting background cleanup of expired generation jobs...")
    try:
        # Pinned strictly to 1 hour (3600 seconds) TTL
        expired_jobs = await get_expired_jobs(ttl_seconds=3600)
        
        if not expired_jobs:
            logger.info("No expired jobs found for cleanup.")
            return

        for job in expired_jobs:
            job_id = job["job_id"]
            output_file = job["output_file"]
            
            # If there is an output file path on disk, purge it
            if output_file and os.path.exists(output_file):
                try:
                    os.remove(output_file)
                    logger.info(f"Purged expired output file from disk: {output_file}")
                except Exception as file_err:
                    logger.error(f"Failed to delete output file {output_file} for job {job_id}: {file_err}")
            
            # Delete record from database
            await delete_job(job_id)
            logger.info(f"Successfully purged expired job {job_id} from SQLite database.")
            
    except Exception as err:
        logger.error(f"Error during background job cleanup cycle: {err}")

def start_scheduler():
    """Starts the background APScheduler loop, executing cleanup every 5 minutes."""
    if not scheduler.running:
        scheduler.add_job(cleanup_expired_jobs, 'interval', minutes=5, id='cleanup_jobs_job')
        scheduler.start()
        logger.info("APScheduler background cleanup daemon started successfully (Interval: 5 minutes).")

def stop_scheduler():
    """Gracefully shuts down the background scheduler daemon."""
    if scheduler.running:
        scheduler.shutdown()
        logger.info("APScheduler background cleanup daemon shut down gracefully.")
