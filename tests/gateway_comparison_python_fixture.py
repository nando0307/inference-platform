"""Run the real Python HTTP gateway with controlled subprocess workers."""

import sys

import uvicorn

from src.model_router import create_app
from src.serving_config import load_config
from tests.gateway_control_service_fixture import ProcessEngine


config = load_config(sys.argv[1])
app = create_app(config=config, worker_engine_factory=ProcessEngine, mode="local")
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[2]), log_level="warning")
