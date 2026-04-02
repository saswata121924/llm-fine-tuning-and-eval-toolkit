"""
serve/launch.py
OLFET — Server launcher

Starts the FastAPI inference server with the configured model.

Usage:
    python serve/launch.py [--config configs/eval_config.yaml] [--port 8000]
"""

import argparse
import logging
import os

import uvicorn

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="OLFET inference server")
    parser.add_argument("--config", default="configs/eval_config.yaml", help="Eval config (for model paths)")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=1, help="Uvicorn workers (keep 1 for GPU)")
    parser.add_argument("--reload", action="store_true", help="Auto-reload on code change (dev only)")
    args = parser.parse_args()

    os.environ["OLFET_CONFIG"] = args.config

    logger.info("Starting OLFET inference server on %s:%d", args.host, args.port)
    logger.info("Config: %s", args.config)
    logger.info("API docs: http://%s:%d/docs", args.host, args.port)

    uvicorn.run(
        "serve.app:app",
        host=args.host,
        port=args.port,
        workers=args.workers,
        reload=args.reload,
        log_level="info",
    )


if __name__ == "__main__":
    main()
