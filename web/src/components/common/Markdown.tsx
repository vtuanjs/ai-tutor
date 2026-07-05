import { useEffect, useRef } from "react";
import { marked } from "marked";
import DOMPurify from "dompurify";
import renderMathInElement from "katex/contrib/auto-render";
import { fetchBlobUrl } from "../../lib/api";

// AI replies come back as Markdown with $...$ / $$...$$ LaTeX math. Render
// markdown -> sanitize -> then let KaTeX walk the finished DOM and replace
// math delimiters with its own trusted markup (kept out of the sanitize
// pass since KaTeX's output uses attributes DOMPurify's default profile
// doesn't allow).
export default function Markdown({ text }: { text: string }) {
  const ref = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.innerHTML = DOMPurify.sanitize(marked.parse(text || "") as string);
    renderMathInElement(el, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });

    // <img src="/files/..."> can't carry our Bearer auth header, so
    // the raw path 401s — fetch it through the authenticated client and
    // swap in a blob URL instead. Revoke on the next render/unmount.
    const blobUrls: string[] = [];
    for (const img of el.querySelectorAll<HTMLImageElement>('img[src^="/files/"]')) {
      const path = img.getAttribute("src")!;
      fetchBlobUrl(path)
        .then((blobUrl) => {
          blobUrls.push(blobUrl);
          img.src = blobUrl;
        })
        .catch(() => {
          img.alt = `${img.alt || "image"} (failed to load)`;
        });
    }
    return () => blobUrls.forEach((url) => URL.revokeObjectURL(url));
  }, [text]);

  return <div ref={ref} className="markdown-body" />;
}
