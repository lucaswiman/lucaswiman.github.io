import { describe, expect, it } from 'vitest';
import {
  extractReportSections,
  isPaperPdfAsset,
  splitReportResources,
  stripPandocToc,
} from './research-utils';

describe('isPaperPdfAsset & splitReportResources', () => {
  it('moves CSV/JSON data and source archives to the manifest when no PDF is present', () => {
    const res = splitReportResources({
      pdf: null,
      source: 'chaotic-sat-benchmarking-source.tar.gz',
      lean: null,
      assets: [
        { path: 'data/instances.csv', label: 'Instance manifest', bytes: 2048 },
        { path: 'data/bayes_fits.json', label: 'Bayesian fits (JSON)', bytes: 42000 },
      ],
      links: [],
    });

    expect(res.hasTopPapers).toBe(false);
    expect(res.paperPdfAssets).toEqual([]);
    expect(res.hasManifest).toBe(true);
    expect(res.dataAssets).toHaveLength(2);
  });

  it('keeps multi-paper PDF assets at the top while moving Lean/source/links to the manifest', () => {
    const res = splitReportResources({
      pdf: null,
      source: 'union-growth-and-frankl-source.tar.gz',
      lean: {
        archive: 'union-growth-and-frankl-lean.zip',
        toolchain: 'leanprover/lean4:v4.29.1',
        files: ['UnionGrowth.lean'],
        sorry_free: false,
      },
      assets: [
        { path: 'papers/01-pinning.pdf', label: 'Paper 1 (PDF)', bytes: 410969 },
        { path: 'papers/02-bound.PDF', label: 'Paper 2 (PDF)', bytes: 315743 },
      ],
      links: [{ label: 'GitHub repo', url: 'https://github.com/lucaswiman/union-growth-conjecture' }],
    });

    expect(res.hasTopPapers).toBe(true);
    expect(res.paperPdfAssets).toHaveLength(2);
    expect(res.dataAssets).toEqual([]);
    expect(res.hasManifest).toBe(true);
  });

  it('keeps primary PDF at top and separates non-PDF assets', () => {
    expect(isPaperPdfAsset({ path: 'paper.pdf', bytes: 100 })).toBe(true);
    expect(isPaperPdfAsset({ path: 'data/samples.csv', bytes: 100 })).toBe(false);
    expect(isPaperPdfAsset({ path: 'scripts/run.py', bytes: 100 })).toBe(false);

    const res = splitReportResources({
      pdf: 'example.pdf',
      source: 'example-source.tar.gz',
      lean: null,
      assets: [{ path: 'data/samples.csv', label: 'Raw samples', bytes: 512 }],
      links: [],
    });

    expect(res.hasTopPapers).toBe(true);
    expect(res.dataAssets).toHaveLength(1);
    expect(res.hasManifest).toBe(true);
  });
});

describe('stripPandocToc', () => {
  it('strips pandoc inline TOC nav while leaving report sections intact', () => {
    const html = [
      '<nav class="report-toc" id="TOC" role="doc-toc">',
      '<h2 class="report-toc-heading">Contents</h2>',
      '<ul><li><a href="#intro">Intro</a></li></ul>',
      '</nav>',
      '<section id="intro" class="level2"><h2>Intro</h2><p>Hi</p></section>',
    ].join('\n');

    const stripped = stripPandocToc(html);
    expect(stripped).not.toContain('id="TOC"');
    expect(stripped).toBe('<section id="intro" class="level2"><h2>Intro</h2><p>Hi</p></section>');
  });
});

describe('extractReportSections', () => {
  it('extracts pandoc markdown and LaTeX h2 sections, ignoring TOC heading and h3s', () => {
    const html = [
      '<nav class="report-toc" id="TOC" role="doc-toc"><h2 class="report-toc-heading">Contents</h2></nav>',
      '<section id="intro" class="level2"><h2>Overview</h2><p>Body</p></section>',
      '<section id="methods" class="level2"><h2>Methods <span class="math inline">\\(\\sigma\\)</span></h2>',
      '<section id="sub" class="level3"><h3>Subsection</h3></section></section>',
      '<section class="level1" id="defs" data-number="1"><h2 data-number="1"><span class="header-section-number">1</span> Definitions</h2></section>',
      '<h2 id="raw-heading">Raw <a href="#x">Linked</a> Heading</h2>',
      '<div id="refs" class="references csl-bib-body"><div class="csl-entry">Ref 1</div></div>',
    ].join('\n');

    expect(extractReportSections(html)).toEqual([
      { id: 'intro', html: 'Overview' },
      { id: 'methods', html: 'Methods <span class="math inline">\\(\\sigma\\)</span>' },
      { id: 'defs', html: '<span class="header-section-number">1</span> Definitions' },
      { id: 'raw-heading', html: 'Raw Linked Heading' },
      { id: 'refs', html: 'References' },
    ]);
  });

  it('does not duplicate References when an explicit References heading already exists', () => {
    const html = [
      '<section id="intro" class="level2"><h2>Intro</h2></section>',
      '<section id="references" class="level2"><h2>References</h2><div id="refs"></div></section>',
    ].join('\n');

    expect(extractReportSections(html)).toEqual([
      { id: 'intro', html: 'Intro' },
      { id: 'references', html: 'References' },
    ]);
  });
});
