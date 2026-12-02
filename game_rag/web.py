"""FastAPI entry point and static internal query interface."""
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers

from .corpus import DEMO, ROOT
from .models import ModelError
from .service import AgentLoop, open_retriever
from .vision import IMAGE_LIMIT, read_image


STATIC = ROOT / "game_rag" / "static"
DEMO_DIALOGUE = ROOT / "data/eval/queries/QRY_03_04_002_DIALOGUE.png"
REQUEST_LIMIT = IMAGE_LIMIT + 32 * 1024


class QueryBodyLimit:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] != "/api/query":
            return await self.app(scope, receive, send)
        length = Headers(scope=scope).get("content-length")
        if length and length.isdecimal() and int(length) > REQUEST_LIMIT:
            return await JSONResponse({"detail": "请求体超过大小限制"}, 413)(scope, receive, send)
        total = 0

        async def bounded_receive():
            nonlocal total
            message = await receive()
            total += len(message.get("body", b""))
            if total > REQUEST_LIMIT:
                raise HTTPException(413, "请求体超过大小限制")
            return message

        await self.app(scope, bounded_receive, send)


def create_app(source=None, images=None):
    @asynccontextmanager
    async def lifespan(app):
        engine, tokenizer = await run_in_threadpool(open_retriever, source, images)
        app.state.engine = engine
        app.state.tokenizer = tokenizer
        app.state.agent = AgentLoop(engine)
        try:
            yield
        finally:
            engine.models.close()

    app = FastAPI(title="Game_RAG", lifespan=lifespan)
    app.add_middleware(QueryBodyLimit)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def home():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health(request: Request):
        engine = request.app.state.engine
        return {"status": "ready", "sections": len(engine.corpus.scenes),
                "chunks": len(engine.story.chunks), "tokenizer": request.app.state.tokenizer,
                "demo": engine.vision.paths.get("AST_03_04_006") == DEMO / "images/AST_03_04_006.png",
                **engine.corpus.story_counts(engine.story.chunks),
                **engine.capabilities()}

    @app.get("/api/character-stories")
    def character_stories(request: Request):
        return list(request.app.state.engine.corpus.character_stories.values())

    @app.get("/api/assets/{asset_id}")
    def asset(asset_id: str, request: Request):
        path = request.app.state.engine.vision.paths.get(asset_id)
        if path is None:
            raise HTTPException(404, "图片不存在")
        return FileResponse(path)

    @app.get("/api/demo/dialogue", include_in_schema=False)
    def demo_dialogue(request: Request):
        if "DLG_03_04_025" not in request.app.state.engine.corpus.lines or not DEMO_DIALOGUE.is_file():
            raise HTTPException(404, "示例截图不可用")
        return FileResponse(DEMO_DIALOGUE)

    @app.post("/api/query")
    async def query(
        request: Request,
        question: Annotated[str, Form(max_length=1500)] = "",
        image: Annotated[UploadFile | None, File()] = None,
        top_k: Annotated[int, Form(ge=1, le=8)] = 5,
        scope: Annotated[Literal["all", "main", "character_story"], Form()] = "all",
    ):
        question = question.strip()
        data = None
        if image is not None:
            try:
                data = await image.read(IMAGE_LIMIT + 1)
            finally:
                await image.close()
            if len(data) > IMAGE_LIMIT:
                raise HTTPException(413, "图片超过 8 MiB")
        if not question and not data:
            raise HTTPException(422, "请输入问题或上传一张剧情截图")

        try:
            frame = await run_in_threadpool(read_image, data) if data else None
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc
        try:
            return await run_in_threadpool(request.app.state.agent.answer, question, frame, top_k, scope)
        except ModelError as exc:
            raise HTTPException(502, str(exc)) from exc

    return app


app = create_app()
