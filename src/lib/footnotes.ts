/**
 * DOM helpers for the footnote modal (src/components/FootnoteModal.astro).
 *
 * Three footnote markups exist on the site:
 *  - Markdown posts (remark-gfm): a[data-footnote-ref] / a[data-footnote-backref]
 *  - research reports (pandoc):   a.footnote-ref / a.footnote-back
 *  - hand-written HTML pages:     <sup><a href="#fn-1"> / <a href="#fnref-1">
 */
export const FOOTNOTE_REF_SELECTOR = 'a[data-footnote-ref], a.footnote-ref, sup > a[href^="#fn-"]';
const BACKREF_SELECTOR = 'a[data-footnote-backref], a.footnote-back, a[href^="#fnref"]';

/** The end-of-page note that a reference link points to, if it exists. */
export function footnoteTarget(ref: HTMLAnchorElement): HTMLElement | null {
  const hash = ref.getAttribute('href') ?? '';
  if (!hash.startsWith('#')) return null;
  return ref.ownerDocument.getElementById(decodeURIComponent(hash.slice(1)));
}

/** "[3]" or "3" → "3". */
export function footnoteLabel(ref: HTMLAnchorElement): string {
  return (ref.textContent ?? '').replace(/[[\]\s]/g, '');
}

/** Copy of a note's content, without back-links or (duplicate) ids. */
export function footnoteContent(note: HTMLElement): DocumentFragment {
  const copy = note.cloneNode(true) as HTMLElement;
  for (const backref of copy.querySelectorAll(BACKREF_SELECTOR)) {
    const parent = backref.parentElement;
    backref.remove();
    // Notes ending in a block (code, list) get a paragraph just for the back-link.
    if (parent && parent !== copy && !parent.childElementCount && !parent.textContent?.trim()) {
      parent.remove();
    }
  }
  for (const el of copy.querySelectorAll('[id]')) el.removeAttribute('id');
  const fragment = note.ownerDocument.createDocumentFragment();
  fragment.append(...copy.childNodes);
  return fragment;
}
