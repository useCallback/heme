# Agent skills

Heme ships two [Agent Skills](https://agentskills.io): folders with a `SKILL.md`
that a coding agent loads when the task calls for it.

| Skill | Teaches an agent to |
|---|---|
| [`heme`](../../skills/heme/SKILL.md) | use the library and the `heme` command: train, fine-tune, serve, convert |
| [`heme-dev`](../../skills/heme-dev/SKILL.md) | change Heme itself: recipes for operators, architectures, formats and the server |

Skills are instructions that your agent will follow. Read them before you install
them.

## With the skills CLI

The [`skills` CLI](https://github.com/vercel-labs/skills) needs Node.js. Run this
in your project and pick the skills and agents when asked:

```sh
npx skills add useCallback/heme
```

Or say everything up front, here for Claude Code, Codex and Cursor:

```sh
npx skills add useCallback/heme --skill heme --skill heme-dev -a claude-code -a codex -a cursor -y
```

Add `-g` to install for your user instead of the current project.

## Without Node.js

Each agent reads skills from a folder in your project. Download the files there.

### Claude Code

Claude Code reads `.claude/skills/`.

```sh
url=https://raw.githubusercontent.com/useCallback/heme/main/skills
for s in heme heme-dev; do
  curl -fsSL --create-dirs -o .claude/skills/$s/SKILL.md $url/$s/SKILL.md
done
```

### Codex and Cursor

Codex and Cursor both read `.agents/skills/`.

```sh
url=https://raw.githubusercontent.com/useCallback/heme/main/skills
for s in heme heme-dev; do
  curl -fsSL --create-dirs -o .agents/skills/$s/SKILL.md $url/$s/SKILL.md
done
```

### Windows PowerShell

Set `$dir` to `.claude/skills` for Claude Code, or `.agents/skills` for Codex and
Cursor.

```powershell
$dir = ".claude/skills"
$url = "https://raw.githubusercontent.com/useCallback/heme/main/skills"
foreach ($s in "heme", "heme-dev") {
  curl.exe -fsSL --create-dirs -o "$dir/$s/SKILL.md" "$url/$s/SKILL.md"
}
```

To install for your user instead of one project, use the same folders under your
home directory.

## Check that it worked

Ask your agent "How do I fine-tune a model with Heme?". It should load the `heme`
skill and answer with `heme finetune`.

Without skills, an agent can still read [llms.txt](https://usecallback.github.io/heme/llms.txt):
see [using these docs with AI agents](ai-agents.md).
