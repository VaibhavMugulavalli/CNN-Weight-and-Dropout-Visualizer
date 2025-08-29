import os
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

APP_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.dirname(APP_DIR)
STATIC_DIR = os.path.join(ROOT_DIR, "static")
INDEX_FILE = os.path.join(STATIC_DIR, "index.html")

app = FastAPI(title="CNN Visualizer")

# Allow local browser access
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)

# Serve /static
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
async def root() -> FileResponse:
	return FileResponse(INDEX_FILE)


@app.get("/api/config")
async def get_config() -> JSONResponse:
	return JSONResponse({
		"defaults": {"lr": 0.05, "dropoutRate": 0.5, "speed": 3}
	})


@app.post("/api/log")
async def post_log(request: Request) -> JSONResponse:
	try:
		body = await request.json()
		# Basic sanity check
		_event = body.get("event")
		_payload = body.get("payload")
		# Intentionally minimal: just acknowledge
		return JSONResponse({"ok": True})
	except Exception:
		return JSONResponse({"ok": False}, status_code=400)


if __name__ == "__main__":
	import uvicorn

	uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)
