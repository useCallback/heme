# Heme website

[Astro Starlight](https://starlight.astro.build) site, deployed to GitHub Pages
by `.github/workflows/docs.yml`. Needs Node 22.12+.

```sh
npm ci
npm run dev       # local server
npm run build     # build into dist/ and check every internal link
```

Do not write documentation here. `scripts/sync.mjs` generates the pages from the
repository's `docs/`, `examples/`, `skills/` and top-level Markdown files, along
with `llms.txt`, `llms-full.txt` and a `.md` copy of each page. A new
`docs/*.md` file appears under "More" in the sidebar until it is given a place in
the `groups` list of that script.

The landing page and the Overview page take text from sections of the root
`README.md`. Renaming one of those headings fails the build with a message.

The one page written for the site is `pages/ai-agents.md`.
