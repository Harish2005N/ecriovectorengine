"""API request/response schemas for the Vector Search Engine backend."""

from __future__ import annotations

from typing import List, Optional

from pydantic import BaseModel, Field, conint


class SearchRequest(BaseModel):
    word: str = Field(..., description="Word to search for nearest neighbors")
    k: conint(ge=1, le=100) = Field(10, description="Number of nearest neighbors")
    engine: str = Field("numpy-bf-fp32", description="Search engine to use")
    nlist: conint(ge=1, le=4096) = Field(200, description="IVF number of clusters")
    nprobe: conint(ge=1, le=4096) = Field(20, description="IVF clusters to probe")
    precision: str = Field("fp32", description="fp32 or int8")


class SearchResponse(BaseModel):
    word: str
    engine: str
    k: int
    words: List[str]
    scores: List[float]
    indices: List[int]
    latency_ms: float
    precision: str


class EngineInfo(BaseModel):
    id: str
    name: str
    type: str
    precision: str
    ivf: bool


class EnginesResponse(BaseModel):
    engines: List[EngineInfo]


class DatasetInfo(BaseModel):
    source: str
    dim: int
    num_vectors: int
    num_clusters: Optional[int] = None
    memory_mb: float


class BenchmarkRunRequest(BaseModel):
    num_queries: conint(ge=1, le=5000) = Field(100,
                                               description="Number of queries")
    k: conint(ge=1, le=100) = Field(10, description="Top-K")
    nlist: conint(ge=1, le=4096) = Field(200, description="IVF clusters")
    nprobe: conint(ge=1, le=4096) = Field(20, description="IVF probes")
    quantization_mode: str = Field("fp32", description="fp32 or int8")
    search_implementation: str = Field("all",
                                       description="all or a specific engine id")


class BenchmarkResultRow(BaseModel):
    engine: str
    query_load: int
    k: int
    qps: float
    mean_latency_ms: float
    recall_at_10: float
    memory_mb: float


class BenchmarkRunResponse(BaseModel):
    message: str
    rows: List[BenchmarkResultRow]


class ConfigResponse(BaseModel):
    dim: int
    available_dims: List[int]
    engines: List[str]
    default_engine: str
    default_k: int
    mojo_available: bool
    max_available: bool


class HealthResponse(BaseModel):
    status: str
    dataset_loaded: bool
    engines_initialized: bool
