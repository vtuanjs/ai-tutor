import { useState } from "react";
import { postJSON } from "../../../../lib/api.js";

export function useSolution() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [solution, setSolution] = useState(null);

  async function submit({ question, image_path }) {
    setLoading(true);
    setError(null);
    setSolution(null);
    try {
      setSolution(
        await postJSON("/tutor/solution", { question, image_path: image_path || null })
      );
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return { submit, loading, error, solution };
}
