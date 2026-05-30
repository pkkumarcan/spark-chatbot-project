# ==============================================================================
# Spark Chatbot Project - Shared Pydantic Request Models
# ==============================================================================

from pydantic import BaseModel, Field
from typing import Optional, List

class VideoRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = "ugly, deformed, noise, blurry"
    steps: Optional[int] = Field(default=30, ge=1, le=100, description="KSampler steps, bounded to prevent GPU VRAM exhaustion")
    width: Optional[int] = Field(default=832, ge=256, le=2048, description="Video width in pixels, bounded to prevent OOM")
    height: Optional[int] = Field(default=480, ge=256, le=2048, description="Video height in pixels, bounded to prevent OOM")
    gpu: Optional[str] = None

class ImageRequest(BaseModel):
    prompt: str
    negative_prompt: Optional[str] = ""
    steps: Optional[int] = Field(default=4, ge=1, le=100, description="KSampler steps, bounded to prevent GPU VRAM exhaustion")
    width: Optional[int] = Field(default=1024, ge=256, le=2048, description="Image width in pixels, bounded to prevent OOM")
    height: Optional[int] = Field(default=1024, ge=256, le=2048, description="Image height in pixels, bounded to prevent OOM")
    model: Optional[str] = "flux1-schnell-q8.gguf"
    gpu: Optional[str] = None

class SearchRequest(BaseModel):
    query: str

class RAGQueryRequest(BaseModel):
    query: str

class LoadGpuModelRequest(BaseModel):
    gpu: str
    model: str

class MusicRequest(BaseModel):
    prompt: str
    duration: Optional[int] = Field(default=10, ge=1, le=120, description="Music duration in seconds, bounded to prevent blocking time")
    gpu: Optional[str] = "a0"
