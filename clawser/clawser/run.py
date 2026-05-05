from __future__ import annotations

import uvicorn

from .api.app import create_app
from .config import DEFAULT_HOST, DEFAULT_PORT, ensure_dirs

app = create_app()

def main() -> None:
    ensure_dirs()
    uvicorn.run("clawser.clawser.run:app", host=DEFAULT_HOST, port=DEFAULT_PORT, reload=False)

if __name__ == "__main__":
    main()
