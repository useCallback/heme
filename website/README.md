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

The pages written for the site are `pages/ai-agents.md` and
`pages/agent-skills.md`; the landing page takes its install commands from the
latter. Samples and numbers on the landing page come from `README.md`,
`docs/serving.md`, `examples/` and the binding READMEs. If an optional one moves,
the build warns and leaves that block out.
