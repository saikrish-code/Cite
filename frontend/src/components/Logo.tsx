/** A page of text with one highlighted line, next to the product name. */
export default function Logo() {
  return (
    <span className="flex items-center gap-2 text-base font-semibold leading-none">
      <svg viewBox="0 0 24 24" className="size-6 shrink-0" aria-hidden="true">
        <rect width="24" height="24" rx="6" className="fill-ink" />
        <path d="M6 7h12M6 17h8" strokeWidth="2" className="stroke-page" />
        <path d="M5 12h14" strokeWidth="4" className="stroke-mark" />
      </svg>
      CiteRAG
    </span>
  );
}
