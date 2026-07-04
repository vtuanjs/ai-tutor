import { useState } from "react";
import { uploadFile } from "../lib/api.js";

// Tracks a single pending image attachment for the next chat message, hint,
// or solution request: uploads immediately on select/paste (so submit
// doesn't wait on it), keeps a local blob URL for an instant preview, and
// holds the server-returned path (POST /tutor/files) to send alongside the
// request.
export function useImageAttachment() {
  const [previewUrl, setPreviewUrl] = useState(null);
  const [path, setPath] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState(null);

  async function attach(file) {
    if (!file) return;
    setError(null);
    setPreviewUrl(URL.createObjectURL(file));
    setUploading(true);
    try {
      const { path: uploadedPath } = await uploadFile("/tutor/files", file);
      setPath(uploadedPath);
    } catch (err) {
      setError(String(err));
      clear();
    } finally {
      setUploading(false);
    }
  }

  function clear() {
    setPreviewUrl(null);
    setPath(null);
  }

  return { previewUrl, path, uploading, error, attach, clear };
}
