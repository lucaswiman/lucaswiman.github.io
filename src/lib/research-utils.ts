export interface ReportAsset {
  path: string;
  label?: string | null;
  bytes: number;
}

export interface ReportLink {
  label: string;
  url: string;
}

export interface ReportLeanInfo {
  archive: string;
  toolchain?: string | null;
  files: string[];
  sorry_free: boolean;
}

export interface ReportResourceData {
  pdf?: string | null;
  source?: string | null;
  lean?: ReportLeanInfo | null;
  assets: ReportAsset[];
  links: ReportLink[];
}

export interface ReportSection {
  id: string;
  /** Safe inline HTML for the section title (preserves math/code/section numbers, no nested anchors). */
  html: string;
}

const PANDOC_TOC_RE = /<nav\b[^>]*\bid=(["'])TOC\1[^>]*>[\s\S]*?<\/nav>\s*/i;
const SECTION_H2_RE =
  /<section\b([^>]*)>\s*<h2\b([^>]*)>([\s\S]*?)<\/h2>|<h2\b([^>]*)>([\s\S]*?)<\/h2>/gi;

/**
 * Full-paper PDFs stay in the top download bar; raw data (CSV/JSON/Parquet),
 * scripts, archives, Lean bundles, and external links live in the bottom
 * Data & Code Manifest appendix.
 */
export function isPaperPdfAsset(asset: ReportAsset): boolean {
  return /\.pdf$/i.test(asset.path.trim());
}

export function splitReportResources(data: ReportResourceData) {
  const paperPdfAssets = data.assets.filter(isPaperPdfAsset);
  const dataAssets = data.assets.filter((a) => !isPaperPdfAsset(a));
  const hasTopPapers = Boolean(data.pdf) || paperPdfAssets.length > 0;
  const hasManifest =
    dataAssets.length > 0 ||
    Boolean(data.source) ||
    Boolean(data.lean) ||
    data.links.length > 0;
  return { paperPdfAssets, dataAssets, hasTopPapers, hasManifest };
}

/**
 * Remove pandoc's inline `<nav id="TOC">...</nav>` block so ReportLayout can
 * render a single unified responsive section navigation (sticky sidebar on
 * desktop, clean top block on mobile) without duplicating the TOC.
 */
export function stripPandocToc(html: string): string {
  return html.replace(PANDOC_TOC_RE, '');
}

function extractAttr(attrs: string, name: string): string | null {
  const m = attrs.match(new RegExp(`\\b${name}\\s*=\\s*(?:"([^"]*)"|'([^']*)')`, 'i'));
  return m ? (m[1] ?? m[2] ?? null) : null;
}

function stripAnchorTags(innerHtml: string): string {
  return innerHtml.replace(/<\/?a\b[^>]*>/gi, '').trim();
}

function plainText(html: string): string {
  return html.replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim();
}

/**
 * Extract top-level (`<h2>`) sections from a report's HTML body, handling both
 * pandoc's `--section-divs` (`<section id="..."><h2>...</h2>`) and bare
 * `<h2 id="...">` markup, plus pandoc citeproc's `#refs` block when present.
 */
export function extractReportSections(html: string): ReportSection[] {
  const cleaned = stripPandocToc(html);
  const sections: ReportSection[] = [];
  const seen = new Set<string>();

  for (const match of cleaned.matchAll(SECTION_H2_RE)) {
    const isWrapped = match[1] !== undefined;
    const id = isWrapped
      ? (extractAttr(match[2], 'id') ?? extractAttr(match[1], 'id'))
      : extractAttr(match[4], 'id');
    if (!id || seen.has(id)) continue;

    const rawInner = isWrapped ? match[3] : match[5];
    const labelHtml = stripAnchorTags(rawInner);
    if (!plainText(labelHtml)) continue;

    seen.add(id);
    sections.push({ id, html: labelHtml });
  }

  const hasRefsDiv = /\bid\s*=\s*(["'])refs\1/i.test(cleaned);
  const alreadyHasRefs =
    seen.has('refs') ||
    sections.some((s) => plainText(s.html).toLowerCase() === 'references');
  if (hasRefsDiv && !alreadyHasRefs) {
    sections.push({ id: 'refs', html: 'References' });
  }

  return sections;
}
