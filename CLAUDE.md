# CLAUDE.md

Notes for Claude Code working in this repository.

## What this repo is

A personal blog built with **Astro 5** and deployed to GitHub Pages via
`.github/workflows/` on pushes to `master`. Posts live under
`src/content/blog/`, static assets under `public/`, layouts under
`src/layouts/`, and routes under `src/pages/`.

The build is a plain `npx astro build` producing static HTML in `dist/`
which is uploaded as the Pages artifact.

Footnotes open in a modal (`src/components/FootnoteModal.astro`, included by
`BaseLayout`) as well as appearing at the end of the page. The selectors for
the Markdown, pandoc, and hand-written markups are in `src/lib/footnotes.ts`.

## Subprojects

### `/nn-chess` — neural-network chess that learns from your gameplay

A browser-based chess agent (MCTS + small value/policy NN, trained from
the win/loss signal of games against the user) that ships at the
`/nn-chess` route on the deployed site. Source lives in the top-level
`nn-chess/` directory.

**Read `nn-chess/README.md` before doing any work on this subproject.**
It describes the goals, non-goals, architecture, library choices,
training-signal constraints, and the explicit list of things not to do
without discussion (e.g. "do not add any chess heuristic beyond
'avoid checkmate'").

Key invariants to preserve when editing nn-chess code:

- `nn-chess/core/` is pure TypeScript with no DOM, no React, no
  `localStorage`, no Astro. It is consumed by the UI, by tests, and
  (eventually) by a Node-based training harness.
- Persistence goes through an abstract `Storage` port. Adapters
  (`localStorage`, IndexedDB, in-memory for tests) live outside
  `core/`.
- The only hand-coded chess heuristic is "checkmate is terminal."
  Everything else is learned.
- Two networks coexist: the AI (`core/agent`, the one the user plays)
  and the player-imitator (`core/imitator`, a behaviour-clone of the
  user's moves). The AI trains on real games and on MCTS self-play
  against the imitator (`core/selfplay`). Pure self-play between two
  copies of the AI — i.e. self-play not gated by the user-imitator —
  is still out of scope; the imitator is the piece that keeps the
  AI's training signal tethered to the user.
- Core modules are unit-tested with `vitest`.
- The subproject is structured so it can be lifted into its own
  repository with minimal surgery.

## Research reports (`/research/`)

Papers and long-form reports are written in the private
`lucaswiman/research-reports` repo. Its CI builds each report (LaTeX/Markdown
→ HTML fragment via pandoc, PDF via latexmk, Lean checked with `lake build`)
and pushes the result here with a deploy key, which triggers the normal Astro
deploy.

- `src/content/research/<slug>/{meta.json,body.html}` and
  `public/research/<slug>/` are **generated**: the publish step deletes and
  rewrites both directories wholesale. Don't edit them here; change the
  source report instead.
- `src/content.config.ts` defines the `research` collection with a small
  custom loader (meta.json is the data, body.html the rendered content).
- Pages: `src/pages/research/index.astro` (list, same markup as the home
  page post list) and `src/pages/research/[slug].astro` via
  `src/layouts/ReportLayout.astro`. Styles live in the "Research reports"
  section of `src/styles/main.scss`. `ReportLayout.astro` renders a global
  responsive section TOC (sticky sidebar with scrollspy underline on wide
  screens, top navigation block on narrow/mobile screens), keeps only
  full-paper PDF link(s) in the top header, and places data/code assets,
  source/Lean archives, and external links in the bottom "Appendix: Data &
  Code Manifest" section.
- Drafts (`"draft": true` in meta.json) render at `/research/drafts/<slug>/`
  and are listed at `/research/drafts/`: unlinked, `noindex`, and excluded
  from the sitemap and feed. Their files are under `public/research/drafts/`.
  The "Research" nav link (BaseLayout) and the `/research/` sitemap entry
  only appear once at least one report is not a draft.
- Math in body.html is left as `\( \)` / `\[ \]` and typeset by the KaTeX
  auto-render in `BaseLayout.astro`, like blog posts.
