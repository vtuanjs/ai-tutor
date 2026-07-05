"""Generic endpoints shared by any feature module mounted on top of this
stack: liveness/circuit-breaker status and uploaded-file storage. Kept
tutor-agnostic (no imports from `ai_tutor`) so a future module can reuse this
router instead of duplicating it — see `ai_tutor.api.app`, which mounts it
alongside its own tutor-specific routes."""

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.responses import Response

from ai_gateway import get_gateway
from auth import get_current_user
from middlewares import user_id_var
from pkg.utils import uuid7
from platform_api.schemas import UploadedFileResponse
from platform_api.settings import get_upload_settings
from storages import (
    ObjectStore,
    UploadedFileStore,
    User,
    get_object_store,
    get_uploaded_file_store,
)

router = APIRouter(tags=["platform"])

FILES_PATH_PREFIX = "/files/"


@router.get("/health")
async def health() -> dict:
    """Liveness + circuit breaker states for each provider seen so far."""
    return {"status": "ok", "circuits": get_gateway().breaker_states()}


@router.post("/files", response_model=UploadedFileResponse)
async def upload_file(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    object_store: ObjectStore = Depends(get_object_store),
    uploaded_file_store: UploadedFileStore = Depends(get_uploaded_file_store),
) -> UploadedFileResponse:
    """Upload a file (paste or file picker) for later attachment to a
    request, e.g. a chat message, hint, or solution. Returns a relative
    path — never a full URL — the client prepends its own API host to load
    it."""
    user_id_var.set(str(current_user.id))
    upload_settings = get_upload_settings()
    if file.content_type not in upload_settings.allowed_image_content_types:
        raise HTTPException(
            status_code=415, detail=f"Unsupported content type {file.content_type!r}"
        )
    data = await file.read()
    if len(data) > upload_settings.max_upload_bytes:
        max_mb = upload_settings.max_upload_bytes / (1024 * 1024)
        raise HTTPException(status_code=413, detail=f"Image exceeds the {max_mb:g} MB upload limit")
    extension = file.content_type.split("/")[-1]
    key = f"{uuid7()}.{extension}"
    await object_store.put(key, data, content_type=file.content_type)
    await uploaded_file_store.create(
        user_id=current_user.id,
        object_key=key,
        content_type=file.content_type,
        size_bytes=len(data),
    )
    return UploadedFileResponse(path=f"{FILES_PATH_PREFIX}{key}")


@router.get("/files/{key}")
async def get_file(
    key: str,
    current_user: User = Depends(get_current_user),
    object_store: ObjectStore = Depends(get_object_store),
    uploaded_file_store: UploadedFileStore = Depends(get_uploaded_file_store),
) -> Response:
    """Serves a previously uploaded file. 404s (not 403) for a key the
    caller didn't upload, same existence-hiding pattern as
    `ai_tutor.api.service.get_chat_thread`."""
    user_id_var.set(str(current_user.id))
    uploaded = await uploaded_file_store.get_by_key(key)
    if uploaded is None or uploaded.user_id != current_user.id:
        raise HTTPException(status_code=404, detail=f"File {key!r} not found")
    data, content_type = await object_store.get(key)
    return Response(content=data, media_type=content_type)
