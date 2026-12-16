# app.py
from __future__ import annotations

import os

import uvicorn

from customs_copilot.ui.gradio_app import create_web_app

app = create_web_app()

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "7860"))
    uvicorn.run(app, host="0.0.0.0", port=port)
