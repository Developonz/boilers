/**
 * Auth Callback Page - Handles OAuth callback from Keycloak
 */
import { useEffect, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { setTokens } from "../lib/auth";

import AuthScreen from "../components/AuthScreen";

/**
 * Parses params from both the query string (?a=b) and the
 * URL fragment (#a=b). Keycloak's implicit flow returns tokens
 * in the fragment, which useSearchParams does not see.
 */
function getCallbackParam(
  searchParams: URLSearchParams,
  key: string,
): string | null {
  if (searchParams.has(key)) return searchParams.get(key);

  const hash = window.location.hash;
  if (hash.startsWith("#") && hash.length > 1) {
    return new URLSearchParams(hash.slice(1)).get(key);
  }

  return null;
}

/**
 * Guards against open redirect: only allow relative paths
 * like "/dashboard", reject "https://evil.com" or "//evil.com".
 */
function isSafeRedirect(url: string | null | undefined): url is string {
  return (
    typeof url === "string" && url.startsWith("/") && !url.startsWith("//")
  );
}

export default function AuthCallback() {
  const [searchParams] = useSearchParams();
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const accessToken = getCallbackParam(searchParams, "access_token");
    const refreshToken = getCallbackParam(searchParams, "refresh_token");
    const nextUrl = getCallbackParam(searchParams, "next");
    const errorParam = getCallbackParam(searchParams, "error");
    const errorDescription = getCallbackParam(
      searchParams,
      "error_description",
    );

    let redirectTimer: number | undefined;

    // Убираем токены/ошибки из адреса: без этого они остаются
    // в истории браузера (кнопка «Назад», share-ссылки).
    const scrubUrl = () => {
      window.history.replaceState(
        null,
        "",
        window.location.pathname + window.location.search,
      );
    };

    if (errorParam) {
      console.error("Auth error:", errorParam, errorDescription);
      scrubUrl();
      setError(errorDescription || errorParam);
      redirectTimer = window.setTimeout(() => {
        window.location.replace("/login");
      }, 3000);
      return () => window.clearTimeout(redirectTimer);
    }

    if (accessToken && refreshToken) {
      setTokens(accessToken, refreshToken);
      scrubUrl();

      const savedPath = sessionStorage.getItem("auth_redirect_after_login");
      const redirectTo = isSafeRedirect(nextUrl)
        ? nextUrl
        : isSafeRedirect(savedPath)
          ? savedPath
          : "/";
      sessionStorage.removeItem("auth_redirect_after_login");

      console.log("[callback] Tokens saved, redirecting to:", redirectTo);

      redirectTimer = window.setTimeout(() => {
        window.location.replace(redirectTo);
      }, 500);
      return () => window.clearTimeout(redirectTimer);
    }

    console.error("Missing tokens in callback");
    scrubUrl();
    setError("Missing authentication tokens");
    redirectTimer = window.setTimeout(() => {
      window.location.replace("/login");
    }, 3000);
    return () => window.clearTimeout(redirectTimer);
  }, [searchParams]);

  if (error)
    return (
      <AuthScreen
        title="Ошибка авторизации"
        message={error}
        error
        note="Перенаправление на страницу входа…"
      />
    );
  return (
    <AuthScreen
      title="Авторизация"
      message="Проверка доступа к системе мониторинга…"
    />
  );
}
