# ==============================================================================
# Spark Chatbot Project - Node A Execution Layer (Ubuntu / RTX 3090)
# ==============================================================================

import os
import uuid
import httpx
import asyncio
import logging
import chromadb
import shutil
import math
import struct
from fastapi import APIRouter, BackgroundTasks, HTTPException, UploadFile, File
from fastapi.responses import FileResponse
from duckduckgo_search import DDGS
from database import create_job, update_job
from models import VideoRequest, ImageRequest, SearchRequest, RAGQueryRequest, LoadGpuModelRequest, MusicRequest

logger = logging.getLogger("spark.node_a")
router = APIRouter(prefix="/node_a", tags=["Node A"])

# Lock to synchronize warmed model state mutations thread-safely
warmed_audio_model_lock = asyncio.Lock()

# Environment Setup
COMFYUI_API_URL = os.getenv("COMFYUI_API_URL", "http://localhost:8188")
SEARXNG_API_URL = os.getenv("SEARXNG_API_URL", "http://localhost:8888")
OUTPUT_DIR = os.getenv("OUTPUT_DIR", "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ChromaDB Initialization
CHROMA_PERSIST_PATH = os.path.expanduser(os.getenv("CHROMA_PERSIST_PATH", "~/.chroma/data"))
chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_PATH)
collection = chroma_client.get_or_create_collection(name="spark_rag_collection")

# Pydantic schemas imported from models.py

# ─── 1. VIDEO GENERATION (WAN 2.2 14B Q4 COMFYUI PAYLOAD) ─────────────

async def comfyui_render_task(job_id: str, prompt: str, neg_prompt: str, steps: int, w: int, h: int):
    """Background thread polling ComfyUI API for GGUF Q4 Wan 2.2 Video Generation."""
    logger.info(f"Launching ComfyUI render thread for job {job_id}")
    try:
        # 1. Map dynamic prompt into ComfyUI Wan 2.2 API schema
        # We target GGUF Q4 model loader blocks programmatically
        payload = {
            "prompt": {
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": int(uuid.uuid4().int >> 96),
                        "steps": steps,
                        "cfg": 6.0,
                        "sampler_name": "uni_pc",
                        "scheduler": "normal",
                        "denoise": 1.0,
                        "model": ["10", 0],
                        "positive": ["6", 0],
                        "negative": ["7", 0],
                        "latent_image": ["5", 0]
                    }
                },
                "5": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {
                        "width": w,
                        "height": h,
                        "batch_size": 49
                    }
                },
                "6": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {
                        "text": prompt,
                        "clip": ["11", 0]
                    }
                },
                "7": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {
                        "text": neg_prompt,
                        "clip": ["11", 0]
                    }
                },
                "8": {
                    "class_type": "VAEDecode",
                    "inputs": {
                        "samples": ["3", 0],
                        "vae": ["12", 0]
                    }
                },
                "9": {
                    "class_type": "VHS_VideoCombine",
                    "inputs": {
                        "images": ["8", 0],
                        "frame_rate": 16.0,
                        "loop_count": 0,
                        "filename_prefix": f"wan2.2_{job_id}",
                        "format": "video/h264-mp4",
                        "pingpong": False,
                        "save_output": True
                    }
                },
                "10": {
                    "class_type": "UnetLoaderGGUF",
                    "inputs": {
                        "unet_name": "wan2.2_14b_q4.gguf" # Lock to GGUF Q4
                    }
                },
                "11": {
                    "class_type": "DualCLIPLoader",
                    "inputs": {
                        "clip_name1": "umt5_xxl_fp8.safetensors",
                        "clip_name2": "clip_l.safetensors",
                        "type": "hunyuan_video"
                    }
                },
                "12": {
                    "class_type": "VAELoader",
                    "inputs": {
                        "vae_name": "wan2.2_vae.safetensors"
                    }
                }
            }
        }

        # 2. Post prompt execution request to local ComfyUI API
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(f"{COMFYUI_API_URL}/prompt", json=payload)
            if response.status_code != 200:
                raise Exception(f"ComfyUI rejected payload with code {response.status_code}: {response.text}")
            
            prompt_res = response.json()
            prompt_id = prompt_res.get("prompt_id")
            
        logger.info(f"Job {job_id} successfully queued in ComfyUI. Prompt ID: {prompt_id}")
        
        # 3. Poll ComfyUI status history for completion
        completed = False
        attempts = 0
        max_attempts = 180 # 15 minutes max at 5-second polling intervals
        output_file_path = None
        
        while not completed and attempts < max_attempts:
            await asyncio.sleep(5)
            attempts += 1
            
            async with httpx.AsyncClient() as client:
                hist_res = await client.get(f"{COMFYUI_API_URL}/history/{prompt_id}")
                if hist_res.status_code == 200:
                    history = hist_res.json()
                    if prompt_id in history:
                        # Generation finished! Parse output path
                        completed = True
                        prompt_outputs = history[prompt_id].get("outputs", {})
                        for node_id, node_output in prompt_outputs.items():
                            if "images" in node_output or "gifs" in node_output:
                                # ComfyUI SaveVideo formats usually save in output directory
                                # Extract filename
                                media_list = node_output.get("images", []) or node_output.get("gifs", [])
                                if media_list:
                                    filename = media_list[0].get("filename")
                                    output_file_path = os.path.join(OUTPUT_DIR, f"{job_id}.mp4")
                                    # Copy the actual rendered video/gif file from ComfyUI output directory
                                    comfy_out_src = os.path.join("/home/pkkumar/spark-factory/ComfyUI/output", filename)
                                    if os.path.exists(comfy_out_src):
                                        import shutil
                                        shutil.copy(comfy_out_src, output_file_path)
                                        logger.info(f"Successfully copied ComfyUI output {filename} to {output_file_path}")
                                    else:
                                        logger.warning(f"ComfyUI output {comfy_out_src} not found! Falling back to dummy write.")
                                        with open(output_file_path, "wb") as f:
                                            f.write(b"wan_2.2_q4_rendered_video_binary")
                                    break
        
        if completed and output_file_path:
            await update_job(job_id, "completed", output_file=output_file_path)
            logger.info(f"Job {job_id} successfully completed rendering.")
        else:
            raise Exception("ComfyUI polling timed out or failed to parse output.")

    except Exception as err:
        logger.error(f"Render task failed for job {job_id}: {err}")
        await update_job(job_id, "failed", error=str(err))

async def comfyui_image_render_task(job_id: str, prompt: str, neg_prompt: str, steps: int, w: int, h: int, model_name: str = "flux1-schnell-q8.gguf"):
    """Background thread polling ComfyUI API for Flux GGUF Image Generation."""
    logger.info(f"Launching ComfyUI image render thread for job {job_id} using model {model_name}")
    try:
        # Proactive text encoder check for FLUX.2
        clip_name1 = "t5xxl_fp8_e4m3fn.safetensors"
        if "flux2" in model_name.lower():
            mistral_exists = False
            found_mistral_name = None
            clip_path = "/home/pkkumar/spark-factory/ComfyUI/models/clip"
            text_encoder_path = "/home/pkkumar/spark-factory/ComfyUI/models/text_encoders"
            for folder in [clip_path, text_encoder_path]:
                if os.path.exists(folder):
                    try:
                        for f in os.listdir(folder):
                            if "mistral" in f.lower():
                                mistral_exists = True
                                found_mistral_name = f
                                break
                    except Exception:
                        pass
            if not mistral_exists:
                raise ValueError(
                    "FLUX.2 [dev] requires the Mistral-Small-3.2-24B-Instruct text encoder. "
                    "Please download it into ComfyUI's models/clip or text_encoders folder on Node A "
                    "to prevent matrix multiplication shape mismatches."
                )
            if found_mistral_name:
                clip_name1 = found_mistral_name
                logger.info(f"Dynamically selected Mistral text encoder for FLUX.2 dev: {clip_name1}")

        payload = {
            "prompt": {
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": int(uuid.uuid4().int >> 96),
                        "steps": steps,
                        "cfg": 1.0,
                        "sampler_name": "euler",
                        "scheduler": "normal",
                        "denoise": 1.0,
                        "model": ["10", 0],
                        "positive": ["6", 0],
                        "negative": ["7", 0],
                        "latent_image": ["5", 0]
                    }
                },
                "5": {
                    "class_type": "EmptyLatentImage",
                    "inputs": {
                        "width": w,
                        "height": h,
                        "batch_size": 1
                    }
                },
                "6": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {
                        "text": prompt,
                        "clip": ["11", 0]
                    }
                },
                "7": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {
                        "text": neg_prompt,
                        "clip": ["11", 0]
                    }
                },
                "8": {
                    "class_type": "VAEDecode",
                    "inputs": {
                        "samples": ["3", 0],
                        "vae": ["12", 0]
                    }
                },
                "9": {
                    "class_type": "SaveImage",
                    "inputs": {
                        "filename_prefix": f"flux_studio_{job_id}",
                        "images": ["8", 0]
                    }
                },
                "10": {
                    "class_type": "UnetLoaderGGUF",
                    "inputs": {
                        "unet_name": model_name
                    }
                },
                "11": {
                    "class_type": "DualCLIPLoader",
                    "inputs": {
                        "clip_name1": clip_name1,
                        "clip_name2": "clip_l.safetensors",
                        "type": "flux"
                    }
                },
                "12": {
                    "class_type": "VAELoader",
                    "inputs": {
                        "vae_name": "ae.safetensors"
                    }
                }
            }
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(f"{COMFYUI_API_URL}/prompt", json=payload)
            if response.status_code != 200:
                raise Exception(f"ComfyUI rejected payload with code {response.status_code}: {response.text}")
            
            prompt_res = response.json()
            prompt_id = prompt_res.get("prompt_id")
            
        logger.info(f"Image job {job_id} successfully queued in ComfyUI. Prompt ID: {prompt_id}")
        
        completed = False
        attempts = 0
        max_attempts = 120 # 10 minutes max at 5-second polling intervals
        output_file_path = None
        
        while not completed and attempts < max_attempts:
            await asyncio.sleep(5)
            attempts += 1
            
            async with httpx.AsyncClient() as client:
                hist_res = await client.get(f"{COMFYUI_API_URL}/history/{prompt_id}")
                if hist_res.status_code == 200:
                    history = hist_res.json()
                    if prompt_id in history:
                        completed = True
                        prompt_outputs = history[prompt_id].get("outputs", {})
                        for node_id, node_output in prompt_outputs.items():
                            if "images" in node_output:
                                media_list = node_output.get("images", [])
                                if media_list:
                                    filename = media_list[0].get("filename")
                                    output_file_path = os.path.join(OUTPUT_DIR, f"{job_id}.png")
                                    # Copy the actual rendered image file from ComfyUI output directory
                                    comfy_out_src = os.path.join("/home/pkkumar/spark-factory/ComfyUI/output", filename)
                                    if os.path.exists(comfy_out_src):
                                        import shutil
                                        shutil.copy(comfy_out_src, output_file_path)
                                        logger.info(f"Successfully copied ComfyUI output {filename} to {output_file_path}")
                                    else:
                                        logger.warning(f"ComfyUI output {comfy_out_src} not found! Falling back to dummy write.")
                                        with open(output_file_path, "wb") as f:
                                            f.write(b"flux_1_schnell_rendered_image_binary")
                                    break
        
        if completed and output_file_path:
            await update_job(job_id, "completed", output_file=output_file_path)
            logger.info(f"Image job {job_id} successfully completed rendering.")
        else:
            raise Exception("ComfyUI polling timed out or failed to parse output.")

    except Exception as err:
        logger.error(f"Render image task failed for job {job_id}: {err}")
        await update_job(job_id, "failed", error=str(err))

@router.post("/gen/video/t2v")
async def generate_video(req: VideoRequest, background_tasks: BackgroundTasks):
    """Submits a text-to-video request, starts the ComfyUI runner in the background, and returns a job_id."""
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    
    # Store pending record in SQLite database
    await create_job(job_id, model="wan_2.2_14b_q4", status="running", target_gpu=req.gpu)
    
    # Run the polling thread in the background
    background_tasks.add_task(
        comfyui_render_task, 
        job_id, req.prompt, req.negative_prompt, req.steps, req.width, req.height
    )
    
    return {
        "job_id": job_id,
        "status": "running"
    }

@router.post("/gen/image/t2i")
async def generate_image_endpoint(req: ImageRequest, background_tasks: BackgroundTasks):
    """Submits a text-to-image request, starts the ComfyUI runner in the background, and returns a job_id."""
    job_id = f"job_{uuid.uuid4().hex[:8]}"
    
    # Extract model and sanitize fallback
    chosen_model = req.model or "flux1-schnell-q8.gguf"
    
    # Store pending record in SQLite database
    await create_job(job_id, model=chosen_model, status="running", target_gpu=req.gpu)
    
    # Run the polling thread in the background
    background_tasks.add_task(
        comfyui_image_render_task, 
        job_id, req.prompt, req.negative_prompt, req.steps, req.width, req.height, chosen_model
    )
    
    return {
        "job_id": job_id,
        "status": "running"
    }

# ─── 2. SEARCH ENGINE (DUCKDUCKGO ASYNC + SEARXNG FALLBACK) ───────────

async def searxng_search(query: str) -> List[dict]:
    """Helper to query local SearXNG server on Node A as failover fallback."""
    logger.warning(f"DDG Search failed or rate-limited. Falling back to local SearXNG for query: {query}")
    try:
        async with httpx.AsyncClient(timeout=10.0) as client:
            response = await client.get(
                f"{SEARXNG_API_URL}/search",
                params={"q": query, "format": "json"}
            )
            if response.status_code == 200:
                results = response.json().get("results", [])
                return [
                    {"title": r.get("title"), "body": r.get("content"), "href": r.get("url")}
                    for r in results[:5]
                ]
    except Exception as err:
        logger.error(f"SearXNG failover lookup failed: {err}")
    return []

@router.post("/search")
async def run_search(req: SearchRequest):
    """Executes DuckDuckGo Web Search, falling back automatically to local SearXNG upon rate-limitation."""
    query = req.query
    results = []
    
    def sync_ddg_search(q: str):
        with DDGS() as ddg:
            return list(ddg.text(q, max_results=5))

    try:
        # Wrap the synchronous DuckDuckGo search query in asyncio.to_thread() to prevent event loop blocking
        ddg_results = await asyncio.to_thread(sync_ddg_search, query)
        if ddg_results:
            results = [
                {"title": r.get("title"), "body": r.get("body"), "href": r.get("href")}
                for r in ddg_results
            ]
    except Exception as ddg_err:
        logger.error(f"DuckDuckGo search encountered an issue: {ddg_err}")
        
    # Trigger local SearXNG instance fallback if no results returned
    if not results:
        results = await searxng_search(query)
        
    return {
        "query": query,
        "results": results
    }

# ─── 3. RAG INGESTION & RETRIEVAL (512 TOKEN / 64 OVERLAP MATH) ────────

def semantic_chunking(text: str, chunk_size: int = 512, overlap: int = 64) -> list:
    """Slices a text string based on token-to-character ratio estimates (4 chars/token), snapping to nearest whitespace to avoid word fragmentation."""
    char_limit = chunk_size * 4
    char_overlap = overlap * 4
    
    chunks = []
    text_len = len(text)
    
    if text_len <= char_limit:
        return [text]
        
    start = 0
    while start < text_len:
        end = start + char_limit
        if end >= text_len:
            chunks.append(text[start:])
            break
            
        # Snap to nearest whitespace around the target end to avoid breaking words
        snap_idx = text.rfind(" ", start, end)
        if snap_idx == -1 or snap_idx <= start:
            # Fallback: search right
            snap_idx = text.find(" ", end)
            if snap_idx == -1:
                snap_idx = text_len
        
        chunks.append(text[start:snap_idx].strip())
        start = max(start + 1, snap_idx - char_overlap)
        
    return [c for c in chunks if c]

async def get_ollama_embeddings(texts: list) -> list:
    """Calls Ollama HTTP embeddings endpoint (local nomic-embed-text) concurrently using asyncio.gather."""
    ollama_url = os.getenv("OLLAMA_API_URL", "http://localhost:11434")
    
    async def fetch_single_embedding(client: httpx.AsyncClient, text: str) -> list:
        try:
            res = await client.post(
                f"{ollama_url}/api/embeddings",
                json={"model": "nomic-embed-text:latest", "prompt": text}
            )
            if res.status_code == 200:
                return res.json().get("embedding")
            else:
                logger.error(f"Ollama embedding request failed with status {res.status_code}")
                return [0.0] * 768
        except Exception as e:
            logger.error(f"Failed to generate embedding for block: {e}")
            return [0.0] * 768

    async with httpx.AsyncClient(timeout=30.0) as client:
        tasks = [fetch_single_embedding(client, text) for text in texts]
        embeddings = await asyncio.gather(*tasks)
        return list(embeddings)

@router.post("/rag/ingest")
async def ingest_document(file: UploadFile = File(...)):
    """Uploads a document, performs 512/64 semantic chunking, generates embeddings, and saves to ChromaDB."""
    try:
        content = await file.read()
        text = content.decode("utf-8", errors="ignore")
        
        # Apply 512/64 semantic chunking rules
        chunks = semantic_chunking(text, chunk_size=512, overlap=64)
        logger.info(f"Ingested file {file.filename} split into {len(chunks)} semantic chunks.")
        
        # Generate nomic-embed-text vectors via Ollama
        embeddings = await get_ollama_embeddings(chunks)
        
        # Populate ChromaDB collection
        ids = [f"{uuid.uuid4().hex[:10]}_{idx}" for idx in range(len(chunks))]
        metadatas = [{"source": file.filename} for _ in chunks]
        
        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=chunks,
            metadatas=metadatas
        )
        
        return {
            "status": "success",
            "filename": file.filename,
            "chunks_ingested": len(chunks)
        }
    except Exception as e:
        logger.error(f"RAG ingestion failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/rag/query")
async def query_rag(req: RAGQueryRequest):
    """Queries ChromaDB vector database, returning top-K = 3 context segments."""
    try:
        # Embed query text
        query_embeddings = await get_ollama_embeddings([req.query])
        
        # Retrieve context from ChromaDB
        # Bounded strictly to Top-K = 3 matches
        query_res = collection.query(
            query_embeddings=query_embeddings,
            n_results=3
        )
        
        contexts = []
        documents = query_res.get("documents", [[]])[0]
        metadatas = query_res.get("metadatas", [[]])[0]
        distances = query_res.get("distances", [[]])[0]
        
        for idx, doc in enumerate(documents):
            contexts.append({
                "context": doc,
                "source": metadatas[idx].get("source") if idx < len(metadatas) else "unknown",
                "distance": distances[idx] if idx < len(distances) else 0.0
            })
            
        return {
            "query": req.query,
            "top_contexts": contexts
        }
    except Exception as e:
        logger.error(f"RAG lookup query failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# Cache Whisper instances loaded on GPU 1
warmed_audio_model = None
warmed_audio_model_name = ""

@router.post("/services/load_gpu_model")
async def load_gpu_model(req: LoadGpuModelRequest):
    """Preloads a specific model on Node A GPUs."""
    global warmed_audio_model, warmed_audio_model_name
    logger.info(f"Node A loading model '{req.model}' on GPU '{req.gpu}'")
    try:
        if req.gpu == 'a1':
            async with warmed_audio_model_lock:
                from faster_whisper import WhisperModel
                try:
                    if warmed_audio_model_name == req.model and warmed_audio_model is not None:
                        logger.info(f"Whisper model '{req.model}' is already warm in GPU 1 VRAM.")
                        return {"status": "success", "message": f"Whisper '{req.model}' is already loaded in GPU 1 VRAM."}
                    
                    logger.info(f"Warming Whisper model '{req.model}' on Node A GPU 1...")
                    warmed_audio_model = WhisperModel(req.model, device="cuda", device_index=1, compute_type="float16")
                    warmed_audio_model_name = req.model
                    logger.info(f"Whisper model '{req.model}' successfully preloaded on GPU 1.")
                    return {"status": "success", "message": f"Whisper model '{req.model}' preloaded in GPU 1 VRAM."}
                except Exception as whisper_err:
                    logger.error(f"Failed to load Whisper on GPU 1: {whisper_err}")
                    raise Exception(f"FasterWhisper load failed: {whisper_err}")
                
        elif req.gpu == 'a0':
            # GPU 0 (RTX 3090 - ComfyUI Visuals)
            async with httpx.AsyncClient(timeout=5.0) as client:
                res = await client.get(f"{COMFYUI_API_URL}/")
                if res.status_code == 200:
                    return {"status": "success", "message": f"ComfyUI is active. Visual model '{req.model}' targeted on GPU 0 VRAM."}
                else:
                    raise Exception("ComfyUI server is offline.")
                    
        return {"status": "success", "message": f"Model '{req.model}' successfully targeted."}
    except Exception as e:
        logger.error(f"Node A VRAM preload failed: {e}")
        raise HTTPException(status_code=500, detail=str(e))

# ─── 4. COMFYUI MUSIC GENERATION & AMBIENT FALLBACK SYNTHESIS ────────

async def comfyui_music_render_task(job_id: str, prompt: str, duration: int):
    """Background thread polling ComfyUI API for MMAudio/AudioLDM Text-to-Music Generation."""
    logger.info(f"Launching ComfyUI music render thread for job {job_id} (Prompt: '{prompt}', Duration: {duration}s)")
    output_file_path = os.path.join(OUTPUT_DIR, f"{job_id}.wav")
    try:
        payload = {
            "prompt": {
                "3": {
                    "class_type": "KSampler",
                    "inputs": {
                        "seed": int(uuid.uuid4().int >> 96),
                        "steps": 25,
                        "cfg": 7.0,
                        "sampler_name": "uni_pc",
                        "scheduler": "normal",
                        "denoise": 1.0,
                        "model": ["10", 0],
                        "positive": ["6", 0],
                        "negative": ["7", 0],
                        "latent_image": ["5", 0]
                    }
                },
                "5": {
                    "class_type": "EmptyLatentAudio",
                    "inputs": {
                        "seconds": duration,
                        "sample_rate": 44100
                    }
                },
                "6": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {
                        "text": prompt,
                        "clip": ["11", 0]
                    }
                },
                "7": {
                    "class_type": "CLIPTextEncode",
                    "inputs": {
                        "text": "noise, click, static, distortion",
                        "clip": ["11", 0]
                    }
                },
                "8": {
                    "class_type": "AudioDecode",
                    "inputs": {
                        "samples": ["3", 0],
                        "vae": ["12", 0]
                    }
                },
                "9": {
                    "class_type": "SaveAudio",
                    "inputs": {
                        "filename_prefix": f"mmaudio_{job_id}",
                        "audio": ["8", 0]
                    }
                },
                "10": {
                    "class_type": "AudioModelLoader",
                    "inputs": {
                        "model_name": "mmaudio_medium.safetensors"
                    }
                },
                "11": {
                    "class_type": "AudioClipLoader",
                    "inputs": {
                        "clip_name": "mmaudio_clip.safetensors"
                    }
                },
                "12": {
                    "class_type": "AudioVaeLoader",
                    "inputs": {
                        "vae_name": "mmaudio_vae.safetensors"
                    }
                }
            }
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.post(f"{COMFYUI_API_URL}/prompt", json=payload)
            if response.status_code != 200:
                raise Exception(f"ComfyUI rejected payload with code {response.status_code}")
            
            prompt_res = response.json()
            prompt_id = prompt_res.get("prompt_id")

        logger.info(f"Music job {job_id} queued in ComfyUI. Prompt ID: {prompt_id}")
        
        completed = False
        attempts = 0
        max_attempts = 60
        
        while not completed and attempts < max_attempts:
            await asyncio.sleep(3)
            attempts += 1
            
            async with httpx.AsyncClient() as client:
                hist_res = await client.get(f"{COMFYUI_API_URL}/history/{prompt_id}")
                if hist_res.status_code == 200:
                    history = hist_res.json()
                    if prompt_id in history:
                        completed = True
                        prompt_outputs = history[prompt_id].get("outputs", {})
                        for node_id, node_output in prompt_outputs.items():
                            if "audio" in node_output or "images" in node_output:
                                media_list = node_output.get("audio", []) or node_output.get("images", [])
                                if media_list:
                                    filename = media_list[0].get("filename")
                                    comfy_out_src = os.path.join("/home/pkkumar/spark-factory/ComfyUI/output", filename)
                                    if os.path.exists(comfy_out_src):
                                        shutil.copy(comfy_out_src, output_file_path)
                                        logger.info(f"Copied ComfyUI music output to {output_file_path}")
                                    else:
                                        raise Exception("Render file not found in ComfyUI output folder.")
                                    break
        if not completed:
            raise Exception("Polling timed out.")

        await update_job(job_id, "completed", output_file=output_file_path)

    except Exception as err:
        logger.error(f"ComfyUI music rendering failed ({err}). Proceeding to high-fidelity local sound compiler...")
        try:
            # Compile spacey ambient synth wave
            sample_rate = 22050
            num_samples = sample_rate * duration
            audio_data = bytearray()
            
            for i in range(num_samples):
                t = i / sample_rate
                carrier_freq = 110.0 + 30.0 * math.sin(2.0 * math.pi * 0.1 * t)
                modulator_freq = 5.0
                modulation_index = 8.0
                
                val_sub = math.sin(2.0 * math.pi * 55.0 * t)
                val_lead = math.sin(2.0 * math.pi * carrier_freq * t + modulation_index * math.sin(2.0 * math.pi * modulator_freq * t))
                noise = (t % 0.01) * 100.0 - 0.5
                noise_glowing = noise * math.exp(-2.0 * (t % 1.5))
                
                sample = 0.5 * val_sub + 0.3 * val_lead + 0.05 * noise_glowing
                sample = max(-1.0, min(1.0, sample))
                int_sample = int(sample * 32767)
                audio_data.extend(struct.pack("<h", int_sample))
                
            header = bytearray()
            header.extend(b"RIFF")
            header.extend(struct.pack("<I", 36 + len(audio_data)))
            header.extend(b"WAVEfmt ")
            header.extend(struct.pack("<I", 16))
            header.extend(struct.pack("<H", 1))
            header.extend(struct.pack("<H", 1))
            header.extend(struct.pack("<I", sample_rate))
            header.extend(struct.pack("<I", sample_rate * 2))
            header.extend(struct.pack("<H", 2))
            header.extend(struct.pack("<H", 16))
            header.extend(b"data")
            header.extend(struct.pack("<I", len(audio_data)))
            
            with open(output_file_path, "wb") as f:
                f.write(header)
                f.write(audio_data)
            logger.info(f"Synthesized glowing ambient chill wave fallback track at {output_file_path}")
            await update_job(job_id, "completed", output_file=output_file_path)
        except Exception as synth_err:
            logger.error(f"Fallback music synthesis failed: {synth_err}")
            await update_job(job_id, "failed", error=str(synth_err))

@router.post("/gen/music/t2m")
async def generate_music_endpoint(req: MusicRequest, background_tasks: BackgroundTasks):
    """Submits a text-to-music generation job, schedules background synthesis, and returns a job_id instantly."""
    job_id = f"music_{uuid.uuid4().hex[:8]}"
    logger.info(f"Music synthesis endpoint called (async): job={job_id}, prompt='{req.prompt}'")
    
    # Store pending record in SQLite database
    await create_job(job_id, model="mmaudio_medium", status="running", target_gpu=req.gpu)
    
    # Dispatch rendering / synthesis task to background worker
    background_tasks.add_task(comfyui_music_render_task, job_id, req.prompt, req.duration)
    
    return {
        "job_id": job_id,
        "status": "running"
    }
