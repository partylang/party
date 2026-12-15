"""A FastAPI service. Run it:  python main.py 8000   (add a second argument for that many worker processes)"""
import sys

import uvicorn
from fastapi import FastAPI

from scoring import score

app = FastAPI(title="Scores")


@app.get("/")
def index():
    return {"service": "scores"}


@app.get("/score")
def get_score(steps: int = 200000, seed: int = 7, window: int = 50):
    return {"steps": steps, "seed": seed, "window": window, "score": score(steps, seed, window)}


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    uvicorn.run("main:app", host="127.0.0.1", port=port, workers=workers, log_level="warning")
