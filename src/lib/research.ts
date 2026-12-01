import { getCollection, type CollectionEntry } from 'astro:content';

export type Report = CollectionEntry<'research'>;

/** Base URL for a report's downloadable files (see public/research/). */
export function filesBase(report: Report): string {
  return `/research/${report.id}/`;
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(1)} GB`;
}

export function formatDate(d: Date, month: 'long' | 'short' = 'long'): string {
  return d.toLocaleDateString('en-US', { year: 'numeric', month, day: 'numeric', timeZone: 'UTC' });
}

/** Plain-text one-liner for meta descriptions / list pages. */
export function summary(report: Report, maxLength = 200): string {
  const text = (report.data.description ?? report.data.abstract)
    .replace(/\\\(|\\\)|\\\[|\\\]|\$/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  if (text.length <= maxLength) return text;
  const cut = text.slice(0, maxLength - 1);
  const lastSpace = cut.lastIndexOf(' ');
  return (lastSpace > maxLength * 0.6 ? cut.slice(0, lastSpace) : cut).replace(/[,.;:\s]+$/, '') + '…';
}

export async function publishedReports(): Promise<Report[]> {
  return (await getCollection('research'))
    .filter((r) => !r.data.draft)
    .sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());
}
