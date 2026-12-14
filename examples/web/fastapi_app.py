"""A FastAPI app: typed path and query parameters, a pydantic model, validation errors."""
import sys

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

app = FastAPI()
items = {}


class Item(BaseModel):
    name: str
    price: float
    tags: list[str] = []


@app.get("/")
async def root():
    return {"message": "hello from a PArty binary"}


@app.post("/items/{item_id}")
async def create(item_id: int, item: Item):
    if item_id in items:
        raise HTTPException(status_code=409, detail="exists")
    items[item_id] = item
    return {"id": item_id, "total": round(item.price * 1.2, 2), **item.model_dump()}


@app.get("/items/{item_id}")
def read(item_id: int, upper: bool = False):
    if item_id not in items:
        raise HTTPException(status_code=404, detail="no such item")
    name = items[item_id].name
    return {"id": item_id, "name": name.upper() if upper else name}


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "serve":
        import uvicorn
        uvicorn.run(app, host="127.0.0.1", port=8766, log_level="warning")
    else:
        from fastapi.testclient import TestClient
        client = TestClient(app)
        print(client.get("/").json())
        print(client.post("/items/7", json={"name": "lamp", "price": 19.5, "tags": ["home"]}).json())
        print(client.post("/items/7", json={"name": "lamp", "price": 19.5}).status_code)
        print(client.get("/items/7", params={"upper": True}).json(), client.get("/items/8").status_code)
        print(client.post("/items/9", json={"name": "bad", "price": "free"}).status_code)
        print(client.get("/items/abc").json()["detail"][0]["type"])
