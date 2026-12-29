"""FastAPI application for the Vector Search Engine.

Run with:  uvicorn src.api.main:app --reload
"""

from __future__ import annotations

import os

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
import os

import api.routes as routes

app = FastAPI(title="Vector Search Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Route wiring
app.get("/api/health", response_model=routes.HealthResponse)(routes.health)
app.get("/api/dataset/info", response_model=routes.DatasetInfo)(routes.dataset_info)
app.get("/api/engines", response_model=routes.EnginesResponse)(routes.engines_list)
app.get("/api/config", response_model=routes.ConfigResponse)(routes.config)
app.post("/api/search", response_model=routes.SearchResponse)(routes.search)
app.post("/api/benchmark/run", response_model=routes.BenchmarkRunResponse)(routes.benchmark_run)
app.get("/api/benchmark/results")(routes.benchmark_results)
app.get("/api/benchmark/charts")(routes.benchmark_charts)
app.get("/api/benchmark/charts/{name}")(routes.chart_image)


@app.on_event("startup")
def _startup():
    """Load the dataset and initialize search engines once at startup."""
    dim = int(os.environ.get("VSE_DIM", "50"))
    nlist = int(os.environ.get("VSE_NLIST", "200"))
    nprobe = int(os.environ.get("VSE_NPROBE", "20"))
    routes.initialize(dim=dim, nlist=nlist, nprobe=nprobe)
    print(f"[Vector Search Engine] initialized dim={dim} "
          f"vectors={routes.STATE.vectors.shape[0] if routes.STATE.vectors is not None else 0}")


DIST = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "frontend", "dist")
if os.path.isdir(DIST):
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
