import { JSDOM } from 'jsdom';
import { describe, expect, it } from 'vitest';
import { FOOTNOTE_REF_SELECTOR, footnoteContent, footnoteLabel, footnoteTarget } from './footnotes';

const cases = {
  'remark-gfm': `<p>x<sup><a href="#user-content-fn-1" id="user-content-fnref-1" data-footnote-ref>1</a></sup></p>
    <ol><li id="user-content-fn-1"><p>A <em id="e">note</em>. <a href="#user-content-fnref-1" data-footnote-backref>↩</a></p></li></ol>`,
  pandoc: `<p>x<a href="#fn1" class="footnote-ref" id="fnref1"><sup>1</sup></a></p>
    <ol><li id="fn1"><p>A <em id="e">note</em>.<a href="#fnref1" class="footnote-back">↩︎</a></p></li></ol>`,
  'hand-written': `<p>x<sup id="fnref-1"><a href="#fn-1">[1]</a></sup></p>
    <ol><li id="fn-1">A <em id="e">note</em>. <a href="#fnref-1">↩</a></li></ol>`,
};

function open(html: string) {
  const { document } = new JSDOM(html).window;
  const refs = document.querySelectorAll<HTMLAnchorElement>(FOOTNOTE_REF_SELECTOR);
  expect(refs).toHaveLength(1);
  const out = document.createElement('div');
  out.append(footnoteContent(footnoteTarget(refs[0])!));
  return { document, ref: refs[0], out };
}

describe('footnotes', () => {
  it.each(Object.entries(cases))('extracts %s notes and leaves the original intact', (_name, html) => {
    const { document, ref, out } = open(html);
    expect(footnoteLabel(ref)).toBe('1');
    expect(out.textContent?.trim()).toBe('A note.');
    expect(out.querySelector('[id]')).toBeNull();
    expect(document.querySelector('li')?.textContent).toContain('↩');
  });

  it('drops a paragraph that only held the back-link', () => {
    const { out } = open(`<a href="#fn1" class="footnote-ref">1</a>
      <ol><li id="fn1"><pre>code</pre><p><a href="#fnref1" class="footnote-back">↩</a></p></li></ol>`);
    expect(out.innerHTML).toBe('<pre>code</pre>');
  });
});
