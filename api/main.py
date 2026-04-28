from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI

from core.llm.base import BaseLLMProvider

load_dotenv()


def create_app(provider: BaseLLMProvider | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if provider is None:
            from config import Config
            from core.llm.factory import build_provider
            cfg = Config()
            cfg.validate()
            app.state.provider = build_provider(cfg)
        yield

    app = FastAPI(title="AI Review Intelligence API", lifespan=lifespan)
    # When a provider is injected (e.g. in tests), set it immediately on state
    # so it is available even when TestClient is used without a context manager.
    if provider is not None:
        app.state.provider = provider
    from api.routes.reviews import router
    app.include_router(router)
    return app


app = create_app()
