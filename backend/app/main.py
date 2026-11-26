from fastapi import FastAPI

app = FastAPI(
    title="NexCode AI",
    description="Autonomous AI Software Engineering & Code Reliability Platform",
    version="0.1.0",
)


@app.get("/")
def root():
    return {
        "name": "NexCode AI",
        "status": "online",
        "version": "0.1.0",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy"
    }