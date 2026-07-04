"""Auth endpoints: register, login, and the caller's own profile. Handlers
depend on the `UserStore` interface (via `Depends`), never a session/ORM
directly — see `storages.interface`."""

from fastapi import APIRouter, Depends, HTTPException, status

from auth.dependencies import get_current_user
from auth.schemas import LoginRequest, RegisterRequest, TokenResponse, UserPublic
from auth.security import create_access_token, hash_password, verify_password
from storages import User, UserStore, get_user_store

router = APIRouter(prefix="/auth", tags=["auth"])


@router.post("/register", response_model=UserPublic)
async def register(body: RegisterRequest, user_store: UserStore = Depends(get_user_store)) -> User:
    if await user_store.get_by_email(body.email) is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, detail="Email already registered")
    return await user_store.create(email=body.email, hashed_password=hash_password(body.password))


@router.post("/login", response_model=TokenResponse)
async def login(
    body: LoginRequest, user_store: UserStore = Depends(get_user_store)
) -> TokenResponse:
    user = await user_store.get_by_email(body.email)
    if user is None or not verify_password(body.password, user.hashed_password):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    return TokenResponse(access_token=create_access_token(user.id))


@router.get("/me", response_model=UserPublic)
async def me(current_user: User = Depends(get_current_user)) -> User:
    return current_user
