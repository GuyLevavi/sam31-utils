import hmac
import os
import sqlite3

from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, Field

from app.api.deps import account_store, video_service
from app.services.login_guard import SETUP_CODE, LoginThrottle, is_local

router = APIRouter(prefix='/api/auth', tags=['accounts'])
COOKIE = 'vsl_session'
throttle = LoginThrottle()


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=80, pattern=r'^[a-zA-Z0-9_.-]+$')
    password: str = Field(min_length=6, max_length=256)


class SetupRequest(Credentials):
    code: str = Field(default='', max_length=80)


class PasswordReset(BaseModel):
    password: str = Field(min_length=6, max_length=256)


class PasswordChange(BaseModel):
    model_config = {'extra': 'forbid'}
    current_password: str = Field(min_length=1, max_length=256)
    new_password: str = Field(min_length=6, max_length=256)


class ActiveUpdate(BaseModel):
    active: bool


def admin_user(request: Request) -> dict:
    user = getattr(request.state, 'user', None)
    if not user or not user['admin']:
        raise HTTPException(403, 'Admin rights required')
    return user


def client_host(request: Request) -> str:
    return request.client.host if request.client else ''


def secure_cookie(request: Request) -> bool:
    """AUTH_COOKIE_SECURE=true or false; by default only over https, as a port-forward is plain http."""
    setting = os.getenv('AUTH_COOKIE_SECURE', 'auto').lower()
    return setting == 'true' or setting == 'auto' and request.url.scheme == 'https'


@router.get('/status')
def status(request: Request) -> dict:
    initialized = account_store.initialized()
    return {'initialized': initialized, 'setup_code_needed': not initialized and not is_local(client_host(request))}


@router.post('/setup')
def setup(payload: SetupRequest, request: Request) -> dict:
    if account_store.initialized():
        raise HTTPException(409, 'System is already initialized')
    if not is_local(client_host(request)) and not hmac.compare_digest(payload.code.strip().lower().encode(), SETUP_CODE.encode()):
        raise HTTPException(403, "Wrong setup code. The labeler printed it in its log when it started; through a port-forward none is needed.")
    projects = video_service.list_projects()
    try:
        account_store.create_user(payload.username, payload.password, admin=True, bootstrap=True, projects=projects)
    except ValueError as exc:
        raise HTTPException(409, str(exc)) from exc
    return {'ok': True}


@router.post('/login')
def login(payload: Credentials, request: Request, response: Response) -> dict:
    host = client_host(request)
    wait = throttle.attempt(payload.username, host)
    if wait:
        raise HTTPException(429, f'Too many wrong passwords. Try again in {wait} s.', headers={'Retry-After': str(wait)})
    token = account_store.login(payload.username, payload.password)
    if not token:
        raise HTTPException(401, 'Wrong username or password, or the account is disabled')
    throttle.success(payload.username, host)
    response.set_cookie(COOKIE, token, httponly=True, samesite='strict',
                        secure=secure_cookie(request), max_age=86400)
    return {'user': account_store.current_user(token)}


@router.post('/logout')
def logout(request: Request, response: Response) -> dict:
    account_store.logout(request.cookies.get(COOKIE, ''))
    response.delete_cookie(COOKIE)
    return {'ok': True}


@router.get('/me')
def me(request: Request) -> dict:
    return {'user': request.state.user}


@router.get('/users')
def users(request: Request) -> dict:
    admin_user(request)
    return {'users': account_store.users()}


@router.post('/users')
def create_user(payload: Credentials, request: Request) -> dict:
    admin_user(request)
    try:
        return account_store.create_user(payload.username, payload.password)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(409, 'Username already exists') from exc


@router.patch('/users/{user_id}')
def update_user(user_id: str, payload: ActiveUpdate, request: Request) -> dict:
    user = admin_user(request)
    if user_id == user['id']:
        raise HTTPException(400, 'You cannot disable your own account')
    try:
        account_store.set_active(user_id, payload.active)
    except KeyError as exc:
        raise HTTPException(404, 'Account not found') from exc
    return {'ok': True}


@router.post('/users/{user_id}/password')
def reset_password(user_id: str, payload: PasswordReset, request: Request) -> dict:
    admin_user(request)
    try:
        account_store.reset_password(user_id, payload.password)
    except KeyError as exc:
        raise HTTPException(404, 'Account not found') from exc
    return {'ok': True}


@router.post('/password')
def change_own_password(payload: PasswordChange, request: Request, response: Response) -> dict:
    if not account_store.change_password(request.state.user['id'], payload.current_password, payload.new_password):
        raise HTTPException(400, 'Current password is wrong; try again')
    response.delete_cookie(COOKIE)
    return {'ok': True}
