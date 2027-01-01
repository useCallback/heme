# Using these docs with AI agents

Everything on this site is also plain Markdown, so a coding agent does not have
to scrape HTML.

| What | Where |
|---|---|
| Index of the docs, in the [llms.txt](https://llmstxt.org) format | [llms.txt](https://usecallback.github.io/heme/llms.txt) |
| The whole documentation in one file | [llms-full.txt](https://usecallback.github.io/heme/llms-full.txt) |
| One page as Markdown | the page address without the final `/`, plus `.md`, such as [getting-started.md](https://usecallback.github.io/heme/getting-started.md) |

Every page has **Copy as Markdown** and **View Markdown** buttons under its
title.

## In the repository

- [`AGENTS.md`](../../AGENTS.md): commands, layout, rules and Blood pitfalls for
  an agent changing Heme.
- Two skills: [using Heme](../../skills/heme/SKILL.md) and
  [developing Heme](../../skills/heme-dev/SKILL.md). Copy them to where your
  agent looks, for example:

```sh
mkdir -p .claude/skills && cp -r skills/* .claude/skills/
```

Heme is written in Blood, a pre-alpha language. An agent should not guess its
syntax from Rust: `blood guide`, `blood guide traps` and `blood guide std`
describe it.
