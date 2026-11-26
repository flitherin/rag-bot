from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

from app.config.settings import get_settings
from app.core.services import AppServices


async def main() -> None:
    parser = argparse.ArgumentParser(description="Index company documents")
    parser.add_argument("path", nargs="?", type=Path, help="File or directory (defaults to DOCS_DIR)")
    parser.add_argument("--keep-missing", action="store_true", help="Do not delete chunks of missing files")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    services = AppServices.create(get_settings())
    try:
        await services.initialize()
        result = await services.ingestion.ingest(args.path, remove_missing=not args.keep_missing)
        print(json.dumps(result.model_dump(), ensure_ascii=False, indent=2))
        if result.errors:
            raise SystemExit(1)
    finally:
        await services.close()


if __name__ == "__main__":
    asyncio.run(main())
