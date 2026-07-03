import { useEffect, useRef } from "react";
import { marked } from "marked";
import DOMPurify from "dompurify";
import renderMathInElement from "katex/contrib/auto-render";

// AI replies come back as Markdown with $...$ / $$...$$ LaTeX math. Render
// markdown -> sanitize -> then let KaTeX walk the finished DOM and replace
// math delimiters with its own trusted markup (kept out of the sanitize
// pass since KaTeX's output uses attributes DOMPurify's default profile
// doesn't allow).
export default function Markdown({ text }) {
  const ref = useRef(null);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.innerHTML = DOMPurify.sanitize(marked.parse(text || ""));
    renderMathInElement(el, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "$", right: "$", display: false },
        { left: "\\(", right: "\\)", display: false },
      ],
      throwOnError: false,
    });
  }, [text]);

  return <div ref={ref} className="markdown-body" />;
}
