import { useState } from "react";
import { postJSON } from "../../../../lib/api.js";

export function useHints() {
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [hints, setHints] = useState(null);

  async function submit({ question, student_attempt, image_path }) {
    setLoading(true);
    setError(null);
    setHints(null);
    try {
      const data = await postJSON("/tutor/hints", {
        question,
        student_attempt: student_attempt || null,
        image_path: image_path || null,
      });
      setHints(data.hints);
    } catch (err) {
      setError(String(err));
    } finally {
      setLoading(false);
    }
  }

  return { submit, loading, error, hints };
}
