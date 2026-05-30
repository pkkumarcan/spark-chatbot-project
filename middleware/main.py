# ==============================================================================
# Spark Chatbot Project - Unified Distributed FastAPI Middleware
# ==============================================================================

import os
import time
import logging
from dotenv import load_dotenv
from collections import defaultdict
from contextlib import asynccontextmanager

# Load environment variables from .env file
load_dotenv()

from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

# Import custom databases, schedulers, and node endpoints
from database import init_db, close_db, get_job
from scheduler import start_scheduler, stop_scheduler
import endpoints_node_a
import endpoints_node_b

# Configure standard logging format
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger("spark.middleware")

# Verify critical environment configurations on start
SPARK_API_KEY = os.getenv("SPARK_API_KEY")
if not SPARK_API_KEY:
    raise RuntimeError("CRITICAL CONFIGURATION ERROR: SPARK_API_KEY environment variable is not defined in the environment or .env file.")

# Extract Dynamic Node A Configuration
NODE_A_IP = os.getenv("NODE_A_IP", "10.0.0.192")
NODE_A_URL = f"http://{NODE_A_IP}:8000"

# In-Memory Token Bucket Sliding Window Rate Limiter
class SimpleRateLimiter:
    def __init__(self, requests_limit: int = 60, window_seconds: int = 60):
        self.limit = requests_limit
        self.window = window_seconds
        self.history = defaultdict(list)

    def is_allowed(self, ip: str) -> bool:
        now = time.time()
        # Clean stale requests
        self.history[ip] = [t for t in self.history[ip] if now - t < self.window]
        if len(self.history[ip]) < self.limit:
            self.history[ip].append(now)
            return True
        return False

# Initialize Rate Limiter: 100 requests per 60 seconds (customizable in .env)
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", 100))
RATE_LIMIT_WINDOW = int(os.getenv("RATE_LIMIT_WINDOW", 60))
limiter = SimpleRateLimiter(RATE_LIMIT_REQUESTS, RATE_LIMIT_WINDOW)

# Modern FastAPI Lifespan Context Manager
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes the database and triggers background APScheduler cleanup loops on startup, and releases resources on shutdown."""
    logger.info("Starting up Spark Distributed AI Middleware...")
    await init_db()
    start_scheduler()
    yield
    logger.info("Shutting down Spark Distributed AI Middleware...")
    stop_scheduler()
    await close_db()

# Initialize FastAPI instance
app = FastAPI(
    title="Spark Chatbot - Distributed AI Middleware",
    description="Zero-trust traffic coordinator linking Node A (3090/Ubuntu) and Node B (3060 Ti + 3060/Windows).",
    version="3.0.0",
    lifespan=lifespan
)

# CORS configurations parsing
origins_raw = os.getenv("ALLOWED_ORIGINS", "")
if origins_raw:
    origins = [origin.strip() for origin in origins_raw.split(",") if origin.strip()]
else:
    # Safe defaults if not specified
    origins = ["http://localhost:5000", "http://127.0.0.1:5000", "http://localhost:8080"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global Application Security Authorization & Rate Limiting Check
@app.middleware("http")
async def security_and_limit_middleware(request: Request, call_next):
    # 1. Rate Limiting Check (Exclude OPTIONS health and local static downloads)
    if request.method != "OPTIONS" and request.url.path not in ["/health"] and not request.url.path.startswith("/static"):
        client_ip = request.client.host if request.client else "unknown"
        if not limiter.is_allowed(client_ip):
            logger.warning(f"Rate limit exceeded (429) for IP: {client_ip}")
            return JSONResponse(
                status_code=429,
                content={"detail": "Too many requests. Please wait and try again later."}
            )

    # 2. Bypass OPTIONS preflight requests, health probes, and static assets from API auth check
    if request.method == "OPTIONS" or request.url.path in ["/health"] or request.url.path.startswith("/static"):
        return await call_next(request)
        
    # 3. Secure X-API-Key verification
    api_key_header = request.headers.get("X-API-Key")
    if not api_key_header or api_key_header != SPARK_API_KEY:
        logger.warning(f"Unauthorized request blocked from IP: {request.client.host if request.client else 'unknown'}")
        return JSONResponse(
            status_code=401,
            content={"detail": "Unauthorized: Invalid or missing X-API-Key header."}
        )
        
    return await call_next(request)

# Ensure dynamic media directory exists
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Custom static files serving layer with automated cross-node proxying and caching
from fastapi.responses import FileResponse
import httpx

@app.get("/static/{filename}")
async def serve_static_file(filename: str):
    local_path = os.path.join(OUTPUT_DIR, filename)
    
    # 1. If the file exists locally and is not a placeholder, serve it directly
    if os.path.exists(local_path) and os.path.getsize(local_path) > 100:
        return FileResponse(local_path)
        
    # 2. If we are on Node B, proxy the file from Node A
    running_node = os.getenv("RUNNING_NODE", "NodeB")
    if running_node == "NodeB":
        logger.info(f"File {filename} not found locally or empty. Proxying fetch from Node A...")
        try:
            node_a_url = f"{NODE_A_URL}/static/{filename}"
            async with httpx.AsyncClient(timeout=45.0) as client:
                res = await client.get(node_a_url)
                if res.status_code == 200:
                    # Save a cached local copy
                    with open(local_path, "wb") as f:
                        f.write(res.content)
                    logger.info(f"Successfully cached proxied file {filename} locally on Node B.")
                    return Response(content=res.content, media_type=res.headers.get("content-type"))
        except Exception as proxy_err:
            logger.error(f"Failed to proxy static file {filename} from Node A: {proxy_err}")
            
    # 3. Fallback to serving whatever exists locally, even if it is a placeholder
    if os.path.exists(local_path):
        return FileResponse(local_path)
        
    raise HTTPException(status_code=404, detail=f"File {filename} not found locally or on remote Node A.")

# ─── CORE GENERIC ENDPOINTS ───────────────────────────────────────────

@app.get("/health")
async def health_check():
    """System health validation endpoint returning server operational status."""
    return {
        "status": "online",
        "running_node": os.getenv("RUNNING_NODE", "Unspecified/Dual-Controller"),
        "version": "3.0.0"
    }

@app.get("/job/{job_id}/status")
async def check_job_status(job_id: str):
    """Retrieves the real-time execution state of a specific asynchronous job from SQLite, proxying to Node A if not found."""
    job = await get_job(job_id)
    if not job:
        # If not found locally, and we are Node B, proxy the status query from Node A!
        running_node = os.getenv("RUNNING_NODE", "NodeB")
        if running_node == "NodeB":
            logger.info(f"Job {job_id} not found in local database. Proxying status from Node A...")
            try:
                node_a_url = f"{NODE_A_URL}/job/{job_id}/status"
                async with httpx.AsyncClient(timeout=10.0) as client:
                    headers = {"X-API-Key": SPARK_API_KEY}
                    res = await client.get(node_a_url, headers=headers)
                    if res.status_code == 200:
                        return res.json()
            except Exception as proxy_err:
                logger.error(f"Failed to proxy status for job {job_id} from Node A: {proxy_err}")
                
        raise HTTPException(status_code=404, detail=f"Job record with ID '{job_id}' not found.")
    
    # Construct clean response
    response = {
        "job_id": job["job_id"],
        "model": job["model"],
        "status": job["status"],
        "created_at": job["created_at"],
        "completed_at": job["completed_at"],
        "target_gpu": job.get("target_gpu")
    }
    
    if job["output_file"]:
        # Expose output via static files mount
        filename = os.path.basename(job["output_file"])
        response["output_url"] = f"/static/{filename}"
        
    if job["error"]:
        response["error"] = job["error"]
        
    return response

# ─── DYNAMIC DISTRIBUTED ROUTING ──────────────────────────────────────

# Register all routes on the same middleware to support local testing and unified deployment.
app.include_router(endpoints_node_a.router)
app.include_router(endpoints_node_b.router)

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("MIDDLEWARE_HOST", "0.0.0.0")
    port = int(os.getenv("MIDDLEWARE_PORT", 8000))
    logger.info(f"Launching Uvicorn server on http://{host}:{port}")
    uvicorn.run(app, host=host, port=port)
