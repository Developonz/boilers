"""Browser SSO routes."""

from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import RedirectResponse

from shared.auth import (
    auth_settings,
    get_current_user_id,
    get_keycloak_client,
    require_authentication,
)

router = APIRouter()


@router.get("/auth/login")
async def login(next: Optional[str] = Query(None)):
    """Редирект на Keycloak для SSO авторизации."""
    redirect_uri = f"{auth_settings.API_URL}/auth/callback"

    params = {
        "client_id": auth_settings.KEYCLOAK_CLIENT_ID,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "scope": "openid profile email",
    }

    if next:
        params["state"] = next

    from urllib.parse import urlencode

    keycloak_login_url = (
        f"{auth_settings.KEYCLOAK_SERVER_URL}/realms/{auth_settings.KEYCLOAK_REALM}"
        f"/protocol/openid-connect/auth?{urlencode(params)}"
    )

    return RedirectResponse(url=keycloak_login_url)


@router.get("/auth/callback")
async def auth_callback(
    request: Request,
    code: Optional[str] = Query(None),
    state: Optional[str] = Query(None),
    error: Optional[str] = Query(None),
    error_description: Optional[str] = Query(None),
):
    """
    OAuth2 callback endpoint.
    Обменивает code на токены Keycloak и возвращает HTML страницу,
    которая сохраняет токены и редиректит на приложение.
    """
    from fastapi.responses import HTMLResponse

    if error:
        error_msg = error_description or error
        redirect_url = f"/#/auth/error?error={error_msg}"
        return HTMLResponse(f"""
<!DOCTYPE html>
<html>
<head><title>Auth Error</title></head>
<body>
<script>
function deleteCookie(name) {{
    document.cookie = name + '=; path=/; expires=Thu, 01 Jan 1970 00:00:00 GMT';
}}
deleteCookie('access_token');
deleteCookie('refresh_token');
window.location.href = '{redirect_url}';
</script>
<p>Authentication error: {error_msg}</p>
<p>Redirecting...</p>
</body>
</html>
        """)

    if not code:
        return HTMLResponse(
            """
<!DOCTYPE html>
<html>
<head><title>Auth Error</title></head>
<body>
<script>
window.location.href = '/#/auth/error?error=missing_code';
</script>
<p>Missing authorization code</p>
</body>
</html>
        """,
            status_code=400,
        )

    try:
        keycloak = get_keycloak_client(request)
        redirect_uri = f"{auth_settings.API_URL}/auth/callback"

        import logging

        logger = logging.getLogger(__name__)
        logger.info("[CALLBACK] Exchanging code for token...")

        tokens = await keycloak.exchange_code_for_token(code, redirect_uri)

        access_token = tokens.get("access_token", "")
        refresh_token = tokens.get("refresh_token", "")

        logger.info("[CALLBACK] Tokens received")

        # Determine redirect URL (state param or root)
        redirect_target = state if state else "/"

        return HTMLResponse(f"""
<!DOCTYPE html>
<html>
<head><title>Authentication Successful</title></head>
<body>
<script>
(function() {{
    // Токены передаются сервером напрямую — НЕ из URL-параметров
    var accessToken = '{access_token}';
    var refreshToken = '{refresh_token}';
    
    // Функции для работы с cookie
    function setCookie(name, value, maxAgeSeconds) {{
        var expires = new Date(Date.now() + maxAgeSeconds * 1000).toUTCString();
        document.cookie = name + '=' + encodeURIComponent(value) + '; path=/; expires=' + expires + '; SameSite=Lax';
    }}
    
    var COOKIE_MAX_AGE = 7 * 24 * 60 * 60; // 7 дней
    
    if (accessToken) {{
        setCookie('access_token', accessToken, COOKIE_MAX_AGE);
    }}
    if (refreshToken) {{
        setCookie('refresh_token', refreshToken, COOKIE_MAX_AGE);
    }}
    
    // Clear URL parameters
    var redirectTo = '{redirect_target}';
    window.history.replaceState(null, '', window.location.pathname);
    
    // Redirect to app
    window.location.href = redirectTo;
}})();
</script>
<p>Authentication successful. Redirecting...</p>
</body>
</html>
        """)

    except Exception as e:
        import logging

        logging.error(f"Auth callback error: {e}")
        return HTMLResponse(f"""
<!DOCTYPE html>
<html>
<head><title>Auth Error</title></head>
<body>
<script>
function deleteCookie(name) {{
    document.cookie = name + '=; path=/; expires=Thu, 01 Jan 1970 00:00:00 GMT';
}}
deleteCookie('access_token');
deleteCookie('refresh_token');
window.location.href = '/#/auth/error?error=token_exchange_failed';
</script>
<p>Authentication failed: {e}</p>
<p>Redirecting...</p>
</body>
</html>
        """)


@router.get("/auth/error")
async def auth_error(error: Optional[str] = Query(None)):
    """Показывает ошибку авторизации."""
    from fastapi.responses import JSONResponse

    return JSONResponse(status_code=401, content={"error": error or "Unknown error", "authenticated": False})


@router.post("/auth/refresh")
async def refresh_token(request: Request):
    """Обновление access token через refresh token."""
    try:
        body = await request.json()
        refresh_token = body.get("refresh_token")

        if not refresh_token:
            raise HTTPException(status_code=400, detail="Missing refresh_token")

        keycloak = get_keycloak_client(request)
        tokens = await keycloak.refresh_token(refresh_token)

        return {
            "access_token": tokens.get("access_token"),
            "refresh_token": tokens.get("refresh_token", refresh_token),
            "expires_in": tokens.get("expires_in"),
            "token_type": tokens.get("token_type", "Bearer"),
        }
    except HTTPException:
        raise
    except Exception as e:
        import logging

        logging.error(f"Token refresh error: {e}")
        raise HTTPException(status_code=getattr(e, "status_code", 503), detail="Failed to refresh token")


@router.post("/auth/logout")
async def logout(request: Request):
    """Выход из системы - отзыв токена в Keycloak."""
    try:
        body = await request.json()
        refresh_token = body.get("refresh_token")

        if refresh_token:
            keycloak = get_keycloak_client(request)
            await keycloak.revoke_token(refresh_token, "refresh_token")

        return {"message": "Logged out successfully"}
    except Exception as e:
        import logging

        logging.error(f"Logout error: {e}")
        return {"message": "Logged out"}


@router.get("/auth/userinfo")
async def get_user_info(
    user_info: dict = Depends(require_authentication),
):
    """Получение информации о текущем пользователе."""
    return user_info


@router.get("/auth/debug")
async def auth_debug(
    user_id: Optional[str] = Depends(get_current_user_id),
    request: Request = None,
):
    """
    Диагностический эндпоинт — показывает, пришёл ли токен.
    Используйте в консоли браузера:
      fetch('/auth/debug').then(r=>r.json()).then(console.log)
    """
    import logging

    logger2 = logging.getLogger(__name__)

    # Читаем Authorization напрямую из заголовков запроса
    auth_header = None
    if request:
        auth_header = request.headers.get("authorization", None)

    logger2.warning(
        "[AUTH DEBUG] authenticated=%s, auth_header_received=%s",
        user_id is not None,
        bool(auth_header),
    )

    return {
        "user_id": user_id,
        "authenticated": user_id is not None,
        "auth_header_received": auth_header is not None,
        "auth_header_preview": None,
        "note": (
            "OK — токен отправляется"
            if user_id
            else "ОШИБКА: токен НЕ отправляется с запросом (auth_header=None)"
        ),
    }


@router.get("/auth/me")
async def get_current_user(
    user_id: Optional[str] = Depends(get_current_user_id),
):
    """Получение ID текущего пользователя (если авторизован)."""
    if user_id:
        return {"user_id": user_id, "authenticated": True}
    return {"authenticated": False}


@router.get("/auth/status")
async def auth_status(user_id: Optional[str] = Depends(get_current_user_id)):
    """Проверка статуса авторизации."""
    import logging

    logging.warning(f"[AUTH] /auth/status called — user_id: {user_id}")
    return {"authenticated": user_id is not None}
