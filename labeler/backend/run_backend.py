import os

import uvicorn


if __name__ == "__main__":
    host = os.getenv("BACKEND_HOST", "127.0.0.1")  # 0.0.0.0 to be reachable from other machines
    port = int(os.getenv("BACKEND_PORT", "8010"))
    reload = os.getenv("BACKEND_RELOAD", "0").lower() in {"1", "true", "yes", "on"}
    uvicorn.run("app.main:app", host=host, port=port, reload=reload)
