"""Vercel entrypoint: wraps the FastAPI app with Mangum (ASGI -> serverless)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from app import app  # noqa: E402
from mangum import Mangum
handler = Mangum(app, lifespan="off")
