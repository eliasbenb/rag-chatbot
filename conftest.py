"""Root pytest conftest to inject minimal runtime stubs for heavy optional deps.

Some project modules import optional third-party packages at import time
(e.g., `bs4`, `fastapi`). When pytest collects tests (especially tests at the
repository root) those imports can raise ModuleNotFoundError and abort
collection. This file provides tiny stubs so unit tests can run without all
optional dependencies installed. For real integration tests, install the
required packages instead.
"""

import sys
import types

try:
    # Prefer the real bs4 if installed
    _bs4 = __import__("bs4")
except Exception:
    bs4_mod = types.ModuleType("bs4")
    bs4_mod.BeautifulSoup = lambda *a, **k: None
    sys.modules["bs4"] = bs4_mod

try:
    # Prefer the real fastapi if installed
    _fastapi = __import__("fastapi")
except Exception:
    fastapi_mod = types.ModuleType("fastapi")

    class FastAPI:
        """Tiny FastAPI stub used only to satisfy imports during test collection."""

        def __init__(self, *a, **k):
            """No-op initializer for test-time FastAPI stub."""
            pass

    fastapi_mod.FastAPI = FastAPI

    # Also provide a minimal middleware.cors.CORSMiddleware to satisfy imports
    middleware_mod = types.ModuleType("fastapi.middleware")
    cors_mod = types.ModuleType("fastapi.middleware.cors")

    class CORSMiddleware:
        """No-op CORS middleware stub for tests."""

        def __init__(self, *a, **k):
            """No-op initializer for the CORS middleware stub."""
            pass

    cors_mod.CORSMiddleware = CORSMiddleware
    middleware_mod.cors = cors_mod
    fastapi_mod.middleware = middleware_mod
    sys.modules["fastapi"] = fastapi_mod
    sys.modules["fastapi.middleware"] = middleware_mod
    sys.modules["fastapi.middleware.cors"] = cors_mod

try:
    _pypdf = __import__("pypdf")
except Exception:
    pypdf_mod = types.ModuleType("pypdf")

    class PdfReader:
        """Minimal PdfReader stub used only for import-time in tests."""

        def __init__(self, *a, **k):
            """No-op initializer for the PdfReader stub."""
            pass

    pypdf_mod.PdfReader = PdfReader
    sys.modules["pypdf"] = pypdf_mod
