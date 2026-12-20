"""GET /v1/models endpoint backed by config/models.yaml."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from gateway.api.dependencies import get_registry, require_api_key_hash
from gateway.api.schemas import ModelInfo, ModelListResponse
from gateway.core.config import ModelsRegistry

router = APIRouter(prefix="/v1", tags=["models"])


@router.get("/models", response_model=ModelListResponse)
async def list_models(
    _api_key_hash: str = Depends(require_api_key_hash),
    registry: ModelsRegistry = Depends(get_registry),
) -> ModelListResponse:
    models = [
        ModelInfo(id="auto", owned_by="gateway"),
        *[
            ModelInfo(id=model_id, owned_by=cfg.provider)
            for model_id, cfg in registry.enabled_models().items()
        ],
    ]
    return ModelListResponse(data=models)
