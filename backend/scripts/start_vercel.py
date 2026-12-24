"""Start the backend on Vercel.

Production needs JWT_SECRET_KEY and OPENAI_API_KEY in the project's environment
variables. Previews also work without them: they sign tokens with a throwaway key and
answer in demo mode.
"""

import os
import secrets

import uvicorn

os.environ["ENVIRONMENT"] = "production"
if os.environ.get("VERCEL_ENV") == "preview":
    if not os.environ.get("JWT_SECRET_KEY"):
        os.environ["JWT_SECRET_KEY"] = secrets.token_hex(32)
    if not os.environ.get("OPENAI_API_KEY"):
        os.environ["LLM_PROVIDER"] = "mock"

uvicorn.run("app.main:app", host="0.0.0.0", port=int(os.environ.get("PORT") or "80"))
