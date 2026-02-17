#!/usr/bin/env python
"""TACOPS Application Entry Point

Usage:
    python run.py --dev      # Development server with hot-reload
    python run.py --prod     # Production server
"""

from __future__ import annotations

import argparse
import sys

from fastapi import FastAPI
from uvicorn import Config, Server

from src.backend.app import app
from src.backend.config import settings


def main() -> None:
    """Main entry point for TACOPS application."""
    parser = argparse.ArgumentParser(
        description="TACOPS — Tactical Combat Operations Decision Support",
    )
    parser.add_argument(
        "--dev",
        action="store_true",
        help="Start development server with hot-reload (port 5000)",
    )
    parser.add_argument(
        "--prod",
        action="store_true",
        help="Start production server (port 8080, gunicorn recommended)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help=f"Override host (default: {settings.host})",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=None,
        help=f"Override port (dev-mode default: {settings.hotreload_port}, prod default: {settings.production_port})",
    )
    args = parser.parse_args()

    if not (args.dev or args.prod):
        parser.print_help()
        sys.exit(1)

    is_dev_mode = args.dev
    host = args.host or settings.host
    port = args.port or (
        settings.hotreload_port if is_dev_mode else settings.production_port
    )

    # Development server configuration
    config = Config(
        app=app,
        host=host,
        port=port,
        reload=args.dev,
        log_level="info" if args.dev else "warning",
        access_log=not args.dev,
    )

    logger = __import__("structlog").get_logger()
    logger.info(
        "tacops_server_starting",
        mode="dev" if args.dev else "prod",
        host=host,
        port=port,
    )

    server = Server(config=config)
    server.run()


if __name__ == "__main__":
    main()
