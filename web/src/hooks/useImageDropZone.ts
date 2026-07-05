import { useState } from "react";

// Drag-and-drop handlers for a container that accepts an image drop,
// backed by the same `useImageAttachment` hook paste/file-picker already
// use. Spread `dropHandlers` onto the container and use `isDragging` for
// visual feedback (a highlighted border while a file is dragged over it).
export function useImageDropZone(image) {
  const [isDragging, setIsDragging] = useState(false);

  function hasFiles(e) {
    return [...(e.dataTransfer?.types || [])].includes("Files");
  }

  const dropHandlers = {
    onDragEnter(e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setIsDragging(true);
    },
    onDragOver(e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
    },
    onDragLeave(e) {
      if (e.currentTarget.contains(e.relatedTarget)) return;
      setIsDragging(false);
    },
    onDrop(e) {
      if (!hasFiles(e)) return;
      e.preventDefault();
      setIsDragging(false);
      const file = [...e.dataTransfer.files].find((f) => f.type.startsWith("image/"));
      if (file) image.attach(file);
    },
  };

  return { isDragging, dropHandlers };
}
