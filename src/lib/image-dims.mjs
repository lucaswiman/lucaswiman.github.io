import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

/**
 * Read intrinsic pixel dimensions for PNG or SVG files under `public/`.
 * Returns `{ width, height }` (positive integers) or `null` if unavailable.
 */
export function getPublicImageDimensions(src, publicDir) {
  if (!src || !src.startsWith('/')) return null;
  const cleanPath = src.split(/[?#]/)[0].replace(/^\/+/, '');
  const fullPath = join(publicDir, cleanPath);
  if (!existsSync(fullPath)) return null;

  const lower = cleanPath.toLowerCase();
  if (lower.endsWith('.png')) {
    const buf = readFileSync(fullPath);
    if (buf.length >= 24 && buf[0] === 0x89 && buf[1] === 0x50 && buf[2] === 0x4e && buf[3] === 0x47) {
      return { width: buf.readUInt32BE(16), height: buf.readUInt32BE(20) };
    }
    return null;
  }

  if (lower.endsWith('.svg')) {
    const head = readFileSync(fullPath, 'utf8').slice(0, 4096);
    const svgTag = head.match(/<svg\b[^>]*>/i)?.[0];
    if (!svgTag) return null;
    const vb = svgTag.match(/\bviewBox\s*=\s*["']\s*[\d.-]+[\s,]+[\d.-]+[\s,]+([\d.]+)[\s,]+([\d.]+)\s*["']/i);
    if (vb) {
      const w = Math.round(Number(vb[1]));
      const h = Math.round(Number(vb[2]));
      if (w > 0 && h > 0) return { width: w, height: h };
    }
    const wm = svgTag.match(/\bwidth\s*=\s*["']([\d.]+)(?:px|pt)?["']/i);
    const hm = svgTag.match(/\bheight\s*=\s*["']([\d.]+)(?:px|pt)?["']/i);
    if (wm && hm) {
      const w = Math.round(Number(wm[1]));
      const h = Math.round(Number(hm[1]));
      if (w > 0 && h > 0) return { width: w, height: h };
    }
  }

  return null;
}

/**
 * Rehype plugin that adds `loading="lazy"`, `decoding="async"`, and intrinsic
 * `width`/`height` attributes to `<img>` nodes referencing `public/` assets.
 */
export function rehypeImageAttrs(publicDir) {
  return () => (tree) => {
    const walk = (node) => {
      if (!node || typeof node !== 'object') return;
      if (node.type === 'element' && node.tagName === 'img' && node.properties) {
        if (!node.properties.loading) node.properties.loading = 'lazy';
        if (!node.properties.decoding) node.properties.decoding = 'async';
        if (!node.properties.width && !node.properties.height && typeof node.properties.src === 'string') {
          const dims = getPublicImageDimensions(node.properties.src, publicDir);
          if (dims) {
            node.properties.width = dims.width;
            node.properties.height = dims.height;
          }
        }
      }
      if (Array.isArray(node.children)) {
        for (const child of node.children) walk(child);
      }
    };
    walk(tree);
  };
}

/**
 * Add `loading="lazy"`, `decoding="async"`, and intrinsic `width`/`height` to
 * `<img>` tags in pre-rendered HTML (such as pandoc research reports).
 */
export function enhanceHtmlImages(html, publicDir) {
  return html.replace(/<img\b([^>]*)>/gi, (full, attrs) => {
    let out = attrs;
    const srcMatch = out.match(/\bsrc\s*=\s*(?:"([^"]*)"|'([^']*)')/i);
    const src = srcMatch ? (srcMatch[1] ?? srcMatch[2]) : '';
    if (!/\bloading\s*=/i.test(out)) out += ' loading="lazy"';
    if (!/\bdecoding\s*=/i.test(out)) out += ' decoding="async"';
    if (src && !/\bwidth\s*=/i.test(out) && !/\bheight\s*=/i.test(out)) {
      const dims = getPublicImageDimensions(src, publicDir);
      if (dims) out += ` width="${dims.width}" height="${dims.height}"`;
    }
    return `<img${out}>`;
  });
}
