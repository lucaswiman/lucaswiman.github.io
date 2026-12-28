import rss from '@astrojs/rss';
import { getCollection } from 'astro:content';
import { excerpt } from '../lib/excerpt';
import { publishedReports, summary } from '../lib/research';

export async function GET(context: { site: URL }) {
  const posts = (await getCollection('blog'))
    .filter((post) => !post.data.noindex)
    .sort((a, b) => b.data.date.valueOf() - a.data.date.valueOf());

  const items = [
    ...posts.map((post) => ({
      title: post.data.title,
      pubDate: post.data.date,
      description: post.data.description ?? excerpt(post.body ?? ''),
      link: `/blog/${post.id}/`,
    })),
    ...(await publishedReports()).map((report) => ({
      title: report.data.title,
      pubDate: report.data.date,
      description: summary(report, 300),
      link: `/research/${report.id}/`,
    })),
  ].sort((a, b) => b.pubDate.valueOf() - a.pubDate.valueOf());

  return rss({
    title: 'Lucas Wiman',
    description: 'Lucas Wiman on programming, Python, concurrency testing, and mathematics.',
    site: context.site,
    items,
  });
}
