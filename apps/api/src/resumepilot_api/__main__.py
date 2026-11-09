"""Dev server:  python -m uv run python -m resumepilot_api"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "resumepilot_api.main:app",
        host="127.0.0.1",
        port=8000,
        reload=True,
        loop="resumepilot_api.core.loop:selector_loop_factory",
    )
