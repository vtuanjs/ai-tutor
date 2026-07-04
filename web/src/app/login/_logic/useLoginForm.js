import { useState } from "react";
import { useLocation, useNavigate } from "react-router-dom";
import { HttpError } from "../../../lib/http.js";
import { login } from "../../../lib/auth.js";

export function useLoginForm() {
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState(null);
  const navigate = useNavigate();
  const location = useLocation();

  async function onFinish({ email, password }) {
    setSubmitting(true);
    setError(null);
    try {
      await login(email, password);
      const dest = location.state?.from?.pathname || "/";
      navigate(dest, { replace: true });
    } catch (err) {
      setError(err instanceof HttpError ? err.message : "Couldn't sign in");
    } finally {
      setSubmitting(false);
    }
  }

  return { onFinish, submitting, error };
}
