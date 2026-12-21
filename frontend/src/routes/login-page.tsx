/**
 * Login Page - Redirects to Keycloak SSO
 */
import { useEffect, useRef } from "react";
import { login } from "../lib/auth";

import AuthScreen from "../components/AuthScreen";

export default function LoginPage() {
  const redirected = useRef(false);

  useEffect(() => {
    // Защита от двойного срабатывания эффекта в StrictMode
    if (redirected.current) return;
    redirected.current = true;
    login("/");
  }, []);

  return (
    <AuthScreen
      title="Предиктивная аналитика"
      message="Перенаправление в систему авторизации…"
    />
  );
}
