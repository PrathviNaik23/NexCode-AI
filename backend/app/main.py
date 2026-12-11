
"""NexCode AI FastAPI application."""

from fastapi import FastAPI

from backend.app.api.routes.analysis import router as analysis_router
from backend.app.api.routes.projects import router as projects_router

app = FastAPI(
    title="NexCode AI",
    description="Autonomous AI Software Engineering & Code Reliability Platform",
    version="0.1.0",
)

app.include_router(projects_router)
app.include_router(analysis_router)


@app.get("/")
def root():
    return {
        "name": "NexCode AI",
        "status": "online",
        "version": "0.1.0",
    }


@app.get("/health")
def health():
    return {"status": "healthy"}
