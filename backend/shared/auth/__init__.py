# -*- coding: utf-8 -*-
"""
Authentication module for Keycloak integration.
"""
from .config import AuthSettings, auth_settings
from .exceptions import (
    AuthenticationError,
    TokenExchangeError,
    TokenRefreshError,
    TokenValidationError,
    UserInfoError,
)
from .keycloak_client import KeycloakClient, get_keycloak_client
from .security import (
    AuthenticatedUser,
    CurrentUserId,
    get_current_user_id,
    require_authentication,
)

__all__ = [
    "auth_settings",
    "AuthSettings",
    "KeycloakClient",
    "get_keycloak_client",
    "get_current_user_id",
    "require_authentication",
    "CurrentUserId",
    "AuthenticatedUser",
    "AuthenticationError",
    "TokenExchangeError",
    "UserInfoError",
    "TokenRefreshError",
    "TokenValidationError",
]
