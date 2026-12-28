import { defineCollection, z } from 'astro:content';
import { glob } from 'astro/loaders';
import type { Loader } from 'astro/loaders';
import { readdir, readFile } from 'node:fs/promises';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { stripPandocToc } from './lib/research-utils';
import { enhanceHtmlImages } from './lib/image-dims.mjs';

const blog = defineCollection({
  loader: glob({ pattern: '**/*.md', base: './src/content/blog' }),
  schema: z.object({
    title: z.string(),
    date: z.date(),
    categories: z.string().optional(),
    // Optional SEO summary; falls back to an excerpt of the post body.
    description: z.string().optional(),
    image: z.string().optional(),
    noindex: z.boolean().default(false),
  }),
});

/**
 * Research reports are built in the (private) lucaswiman/research-reports
 * repo, whose CI writes one directory per report into src/content/research/
 * (meta.json + a pre-rendered body.html fragment) and the downloadable files
 * into public/research/<slug>/. Both directories are generated: don't edit
 * them by hand, changes are overwritten on the next publish.
 */
function researchLoader(): Loader {
  return {
    name: 'research-reports',
    load: async ({ store, parseData, generateDigest, config, logger }) => {
      const root = fileURLToPath(new URL('./src/content/research/', config.root));
      const publicDir = fileURLToPath(new URL('./public/', config.root));
      store.clear();
      if (!existsSync(root)) return;
      for (const dirent of await readdir(root, { withFileTypes: true })) {
        if (!dirent.isDirectory()) continue;
        const dir = `${root}${dirent.name}`;
        if (!existsSync(`${dir}/meta.json`) || !existsSync(`${dir}/body.html`)) {
          logger.warn(`skipping ${dirent.name}: missing meta.json or body.html`);
          continue;
        }
        const raw = JSON.parse(await readFile(`${dir}/meta.json`, 'utf8'));
        const html = enhanceHtmlImages(stripPandocToc(await readFile(`${dir}/body.html`, 'utf8')), publicDir);
        const id = raw.slug ?? dirent.name;
        const data = await parseData({ id, data: raw });
        store.set({ id, data, rendered: { html }, digest: generateDigest({ raw, html }) });
      }
    },
  };
}

const research = defineCollection({
  loader: researchLoader(),
  schema: z.object({
    slug: z.string(),
    title: z.string(),
    subtitle: z.string().nullish(),
    date: z.coerce.date(),
    updated: z.coerce.date().nullish(),
    authors: z.array(z.string()),
    abstract: z.string().default(''),
    description: z.string().nullish(),
    tags: z.array(z.string()).default([]),
    draft: z.boolean().default(false),
    toc: z.boolean().default(true),
    pdf: z.string().nullish(),
    source: z.string().nullish(),
    lean: z
      .object({
        archive: z.string(),
        toolchain: z.string().nullish(),
        files: z.array(z.string()),
        sorry_free: z.boolean(),
      })
      .nullish(),
    assets: z
      .array(z.object({ path: z.string(), label: z.string().nullish(), bytes: z.number() }))
      .default([]),
    links: z.array(z.object({ label: z.string(), url: z.string() })).default([]),
    built_from: z.string().nullish(),
  }),
});

export const collections = { blog, research };
