"""Versioned API router assembly."""

from fastapi import APIRouter

from atlas_rag.api.routes.health import router as health_router
from atlas_rag.api.routes.sources import router as sources_router
from atlas_rag.api.routes.ask import router as ask_router
from atlas_rag.api.routes.workspace import router as workspace_router

api_router = APIRouter()
api_router.include_router(health_router)
api_router.include_router(sources_router)
api_router.include_router(ask_router)
api_router.include_router(workspace_router)
