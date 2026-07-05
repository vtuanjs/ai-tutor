import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { HttpError } from "../../../lib/http";
import { login } from "../../../lib/auth";

interface LoginFormValues {
  email: string;
  password: string;
}

export function useLoginForm() {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const navigate = useNavigate();
  const location = useLocation();

  async function onFinish({ email, password }: LoginFormValues) {
    setSubmitting(true);
    setError(null);
    try {
      await login(email, password);
      const state = location.state as { from?: { pathname?: string } } | null;
      const dest = state?.from?.pathname || "/";
      navigate(dest, { replace: true });
    } catch (err) {
      setError(err instanceof HttpError ? err.message : "Couldn't sign in");
    } finally {
      setSubmitting(false);
    }
  }

  return { onFinish, submitting, error };
}
