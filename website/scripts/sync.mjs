// Generates the site's content from the repository's Markdown, so that the docs
// have one source of truth. Everything this writes is gitignored.
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import GithubSlugger from 'github-slugger';
import sharp from 'sharp';
import { BASE, BRANCH, REPO, SITE } from '../site.config.mjs';

const web = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const repo = path.resolve(web, '..');
const contentDir = path.join(web, 'src/content/docs');
const generated = path.join(web, 'src/generated');
const publicDir = path.join(web, 'public');

const read = (file) => fs.readFileSync(path.join(repo, file), 'utf8').replace(/\r\n/g, '\n');
const exists = (file) => fs.existsSync(path.join(repo, file));
const write = (file, text) => {
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, text);
};

// ---- which files become which pages -------------------------------------

// Sidebar order. A docs/*.md not listed here still gets a page, under "More".
const groups = [
  ['Start', ['docs/README.md', 'README.md', 'docs/getting-started.md', 'docs/cli.md']],
  ['Guides', ['docs/training.md', 'docs/rl.md', 'docs/rl-selfplay.md', 'docs/serving.md', 'docs/custom-model.md', 'docs/library.md', 'docs/bindings.md']],
  ['Reference', ['docs/formats.md', 'docs/roadmap.md', 'CHANGELOG.md']],
  ['Examples', ['examples/README.md']],
  ['For AI agents', ['website/pages/agent-skills.md', 'website/pages/ai-agents.md', 'AGENTS.md', 'skills/heme/SKILL.md', 'skills/heme-dev/SKILL.md']],
  ['Project', ['docs/architecture.md', 'docs/testing.md', 'CONTRIBUTING.md', 'SECURITY.md']],
];
const overrides = {
  'README.md': { slug: 'overview', title: 'Overview', label: 'Overview' },
  'docs/README.md': { slug: 'docs', title: 'Documentation', label: 'Documentation' },
  'examples/README.md': { slug: 'examples', label: 'All examples' },
  'CHANGELOG.md': { slug: 'changelog' },
  'CONTRIBUTING.md': { slug: 'contributing' },
  'SECURITY.md': { slug: 'security' },
  'AGENTS.md': { slug: 'agents', title: 'Agent guide' },
  'skills/heme/SKILL.md': { slug: 'skills/heme', title: 'Skill: using Heme' },
  'skills/heme-dev/SKILL.md': { slug: 'skills/heme-dev', title: 'Skill: developing Heme' },
  'website/pages/ai-agents.md': { slug: 'ai-agents' },
  'website/pages/agent-skills.md': { slug: 'agent-skills' },
};

const pages = new Map(); // source path -> page
function addPage(source, group) {
  if (!exists(source) || pages.has(source)) return;
  const o = overrides[source] ?? {};
  const slug = o.slug ?? path.posix.basename(source, '.md').toLowerCase();
  pages.set(source, { source, group, slug, ...o });
}
for (const [group, sources] of groups) sources.forEach((s) => addPage(s, group));
for (const name of fs.readdirSync(path.join(repo, 'docs')).sort()) {
  if (name.endsWith('.md')) addPage(`docs/${name}`, 'More');
}
const examples = fs.readdirSync(path.join(repo, 'examples')).filter((f) => f.endsWith('.blood') && f !== 'package.blood').sort();
for (const name of examples) {
  const source = `examples/${name}`;
  const stem = name.slice(0, -'.blood'.length);
  pages.set(source, { source, group: 'Examples', slug: `examples/${stem.replaceAll('_', '-')}`, title: stem, label: stem, code: true });
}

// ---- links ---------------------------------------------------------------

const siteUrl = (page) => `${BASE}/${page.slug}/`;
const markdownUrl = (page) => `${SITE}${BASE}/${page.slug}.md`;

/** Rewrites one link found in `from`. `raw` selects absolute Markdown URLs. */
function rewrite(target, from, raw) {
  if (/^[a-z][a-z+.-]*:/i.test(target) || target.startsWith('//')) return target;
  const [file, anchor] = target.split('#');
  const hash = anchor ? `#${anchor}` : '';
  if (!file) return target;
  let resolved = path.posix.normalize(path.posix.join(path.posix.dirname(from), file)).replace(/\/$/, '');
  if (resolved === '.') resolved = '';
  if (resolved.startsWith('..') || !exists(resolved)) throw new Error(`${from}: broken link "${target}"`);
  const page = pages.get(resolved) ?? pages.get(resolved ? `${resolved}/README.md` : 'README.md');
  // README is published in parts, so links into one of its sections go to GitHub.
  if (page && !(page.source === 'README.md' && hash)) return (raw ? markdownUrl(page) : siteUrl(page)) + hash;
  const kind = fs.statSync(path.join(repo, resolved)).isDirectory() ? 'tree' : 'blob';
  return `${REPO}/${kind}/${BRANCH}/${resolved}${hash}`;
}

/** Applies `text` to Markdown outside fenced code and `code` to whole fences. */
function mapMarkdown(markdown, text, code = (block) => block) {
  return markdown
    .split(/(^[ \t]*```[^\n]*\n[\s\S]*?^[ \t]*```[ \t]*$)/m)
    .map((part, i) => (i % 2 ? code(part) : text(part)))
    .join('');
}

const rewriteLinks = (markdown, from, raw) =>
  mapMarkdown(markdown, (text) =>
    text
      .replace(/\]\(([^)\s]+)\)/g, (_, t) => `](${rewrite(t, from, raw)})`)
      .replace(/\b(href|src)="([^"]+)"/g, (_, a, t) => `${a}="${rewrite(t, from, raw)}"`),
  );

const escapeHtml = (s) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// Blank lines would end the HTML block, and Mermaid ignores them anyway.
const mermaid = (block) => {
  const match = block.match(/^```mermaid\n([\s\S]*?)\n```$/);
  if (!match) return block;
  return `<pre class="mermaid not-content">\n${escapeHtml(match[1].replace(/\n\s*\n/g, '\n'))}\n</pre>`;
};

// Markup is removed outside code spans only, so `<name>` and `a_b` survive.
const plain = (s) =>
  s.split(/`([^`]*)`/)
    .map((part, i) => (i % 2 ? part : part.replace(/!?\[([^\]]*)\]\([^)]*\)/g, '$1').replace(/<[^>]+>/g, '').replace(/\*/g, '')))
    .join('').replace(/\s+/g, ' ').trim();

// The introduction if a page has one, otherwise the names of its sections.
function describe(body) {
  const [introduction] = body.split(/^## /m);
  const found = introduction.split(/\n\s*\n/).map((p) => p.trim()).find((p) => p && !/^(#|\||```|<|[-*>] |\d+\. )/.test(p));
  const sections = [...body.matchAll(/^## (.+)$/gm)].map((m) => plain(m[1])).join(', ');
  const text = found ? plain(found) : sections;
  if (!text) return undefined;
  return text.length > 160 ? `${text.slice(0, 157).replace(/\s+\S*$/, '')}...` : text;
}

// ---- README sections -------------------------------------------------------

const readme = read('README.md');
function section(name) {
  const slugger = new GithubSlugger();
  const parts = readme.split(/^## /m).slice(1);
  const found = parts.find((p) => slugger.slug(p.split('\n')[0]).includes(name));
  if (!found) throw new Error(`README.md: no "## ${name}" section; update website/scripts/sync.mjs`);
  const [heading, ...rest] = found.split('\n');
  return { title: heading.replace(/^[^\p{L}\p{N}]+/u, ''), body: rest.join('\n').trim() };
}

const status = readme.match(/^> \*\*Project status:\*\*[\s\S]*?(?=\n\n)/m)?.[0] ?? '';
const intro = readme.match(/^---\n\n([\s\S]*?)\n\n<table>/m)?.[1];
if (!intro) throw new Error('README.md: intro paragraph not found; update website/scripts/sync.mjs');

function overviewBody() {
  const out = [intro];
  if (status) out.push(status);
  for (const name of ['everything', 'speed', 'verified', 'vision']) {
    const s = section(name);
    out.push(`## ${s.title}\n\n${s.body.replace(status, '').trim()}`);
  }
  return out.join('\n\n');
}

// ---- pages -----------------------------------------------------------------

function lastUpdated(source) {
  try {
    const date = execFileSync('git', ['log', '-1', '--format=%cI', '--', source], { cwd: repo, encoding: 'utf8' }).trim();
    return date || undefined;
  } catch {
    return undefined;
  }
}

function load(page) {
  if (page.code) {
    const source = read(page.source);
    const comment = source.split('\n').slice(1).join('\n').match(/^\s*((?:\/\/[^\n]*\n)+)/)?.[1] ?? '';
    const text = comment.replace(/^\/\/ ?/gm, '').split(/\n\s*\n/)[0].trim().replace(/\n/g, ' ');
    const run = source.match(/blood run ([\w.]+)/)?.[1] ?? source.match(/^namespace ([\w.]+)/m)?.[1].concat('.main');
    const body = `${text}\n\nRun it from the repository root:\n\n\`\`\`sh\nblood run ${run}\n\`\`\`\n\n\`\`\`blood title="${page.source}"\n${source.trimEnd()}\n\`\`\`\n`;
    return { ...page, body, description: text ? describe(text) : `The ${page.title} example.` };
  }
  let text = page.source === 'README.md' ? overviewBody() : read(page.source);
  let front = '';
  text = text.replace(/^---\n([\s\S]*?)\n---\n/, (_, f) => ((front = f), ''));
  let title = page.title;
  text = text.replace(/^\s*# (.+)\n/, (_, h) => ((title ??= plain(h)), ''));
  title ??= page.slug;
  const description = front.match(/^description:\s*(.+)$/m)?.[1]?.replace(/^(["'])(.*)\1$/, '$2') ?? describe(text);
  return { ...page, title, body: `${text.trim()}\n`, description };
}

fs.rmSync(contentDir, { recursive: true, force: true });
fs.rmSync(generated, { recursive: true, force: true });
for (const name of fs.readdirSync(publicDir)) {
  if (name !== 'favicon.svg') fs.rmSync(path.join(publicDir, name), { recursive: true, force: true });
}

const loaded = [...pages.values()].map(load);
for (const page of loaded) {
  const updated = lastUpdated(page.source);
  const front = [
    '---',
    `title: ${JSON.stringify(page.title)}`,
    page.description && `description: ${JSON.stringify(page.description)}`,
    page.code && 'tableOfContents: false',
    `slug: ${page.slug}`,
    `editUrl: ${REPO}/edit/${BRANCH}/${page.source}`,
    updated && `lastUpdated: ${updated}`,
    'head:',
    `  - tag: link`,
    `    attrs: { rel: alternate, type: text/markdown, href: "${BASE}/${page.slug}.md" }`,
    '---',
  ].filter(Boolean).join('\n');
  const html = mapMarkdown(rewriteLinks(page.body, page.source, false), (t) => t, mermaid);
  write(path.join(contentDir, `${page.slug}.md`), `${front}\n\n${html}`);
  page.markdown = `# ${page.title}\n\n${rewriteLinks(page.body, page.source, true).replace(/^```blood title="[^"]*"$/m, '```blood')}`;
  write(path.join(publicDir, `${page.slug}.md`), page.markdown);
}

// ---- sidebar ---------------------------------------------------------------

const sidebar = [];
for (const page of loaded) {
  let group = sidebar.find((g) => g.label === page.group);
  if (!group) sidebar.push((group = { label: page.group, items: [] }));
  const item = page.label ? { slug: page.slug, label: page.label } : { slug: page.slug };
  group.items.push(item);
}
const order = [...groups.map((g) => g[0]), 'More'];
sidebar.sort((a, b) => order.indexOf(a.label) - order.indexOf(b.label));
for (const group of sidebar) if (['Examples', 'For AI agents', 'Project'].includes(group.label)) group.collapsed = group.label !== 'For AI agents';
write(path.join(generated, 'sidebar.json'), JSON.stringify(sidebar, null, 2));

// ---- landing page data, all from README ------------------------------------

const inline = (s) =>
  escapeHtml(s)
    .replace(/`([^`]+)`/g, '<code>$1</code>')
    .replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>')
    .replace(/\[([^\]]+)\]\(([^)]+)\)/g, (_, label, t) => `<a href="${rewrite(t, 'README.md', false)}">${label}</a>`);
const table = (body) =>
  body.split('\n').filter((l) => l.startsWith('|')).slice(2)
    .map((l) => l.split('|').slice(1, -1).map((c) => inline(c.trim())));
const fences = (body, lang) => [...body.matchAll(new RegExp('```' + lang + '\\n([\\s\\S]*?)\\n```', 'g'))].map((m) => m[1]);
const need = (value, what) => {
  if (!value?.length) throw new Error(`README.md: ${what} not found; update website/scripts/sync.mjs`);
  return value;
};

// The README is required to have these. Everything read from other files is
// optional: if it moves, the tab or block is left out with a warning.
const optional = (value, what) => {
  if (!value?.length) console.warn(`warning: ${what} not found; left off the landing page`);
  return value?.length ? value : undefined;
};
const firstFence = (file, lang, what) => optional(exists(file) ? fences(read(file), lang)[0] : undefined, what);

const quick = section('quick-start').body;
const install = need(fences(quick, 'sh')[0], 'install commands');

// "./scripts/install.sh   # Windows PowerShell: .\scripts\install.ps1" becomes
// one tab per operating system.
function installTabs(code) {
  const match = code.match(/^(.*?\S)[ \t]+# Windows PowerShell: (.+)$/m);
  if (!match) return [{ label: 'Linux and Windows', lang: 'sh', code }];
  const windows = code.replace(match[0], match[2]).replace(/ && /g, '\n');
  return [
    { label: 'Linux', lang: 'sh', code: code.replace(match[0], match[1]).replace(/ && /g, '\n') },
    { label: 'Windows', lang: 'powershell', code: windows },
  ];
}

const tab = (label, lang, code, href, link) => code && { label, lang, code, href, link };
const page = (slug) => [...pages.values()].some((p) => p.slug === slug) ? `${BASE}/${slug}/` : undefined;
const example = (name) => (exists(`examples/${name}.blood`) ? read(`examples/${name}.blood`).trimEnd() : undefined);

const build = [
  tab('Command line', 'sh', need(fences(quick, 'sh')[1], 'workflow commands'), page('cli'), 'Every command'),
  tab('Training step', 'blood', need(fences(section('use-it-as-a-library').body, 'blood')[0], 'library sample'), page('custom-model'), 'Build your own model'),
  tab('Character GPT', 'blood', optional(example('char_gpt'), 'examples/char_gpt.blood'), page('examples/char-gpt'), 'This example'),
  tab('Reinforcement learning', 'blood', optional(example('rl'), 'examples/rl.blood'), page('rl') ?? page('examples/rl'), 'Reinforcement learning'),
  tab('API server', 'sh', firstFence('docs/serving.md', 'sh', 'server command'), page('serving'), 'Serving guide'),
  tab('Call the server', 'sh', optional(exists('docs/serving.md') ? fences(read('docs/serving.md'), 'sh').find((c) => c.includes('curl ')) : undefined, 'server request'), page('serving'), 'Serving guide'),
].filter(Boolean);

const bindings = [
  tab('Python', 'python', firstFence('bindings/python/README.md', 'python', 'Python sample'), page('bindings'), 'All bindings'),
  tab('Node.js', 'js', firstFence('bindings/node/README.md', 'js', 'Node.js sample'), page('bindings'), 'All bindings'),
].filter(Boolean);

// ---- speed: the table, chart and caveats exactly as README states them ---

function speedData() {
  const { body } = section('speed');
  const prose = body.replace(/```[\s\S]*?```/g, '').replace(/<sub>[\s\S]*?<\/sub>/g, '')
    .split(/\n\s*\n/).map((p) => p.trim()).filter((p) => p && !p.startsWith('|'));
  const rows = body.split('\n').filter((l) => l.startsWith('|'))
    .map((l) => l.split('|').slice(1, -1).map((c) => inline(c.trim())));
  const names = body.match(/x-axis \[(.+)\]/)?.[1].split(',').map((n) => n.trim().replace(/^"|"$/g, ''));
  const values = body.match(/^\s*bar \[(.+)\]/m)?.[1].split(',').map(Number);
  return {
    intro: inline((prose[0] ?? '').replace(/\n/g, ' ')),
    after: inline(prose.slice(1).join(' ').replace(/\n/g, ' ')),
    head: rows[0],
    rows: rows.slice(2),
    chartTitle: body.match(/title "(.+)"/)?.[1],
    bars: names && values?.length === names.length ? names.map((name, i) => ({ name, value: values[i] })) : [],
    note: inline((body.match(/<sub>([\s\S]*?)<\/sub>/)?.[1] ?? '').replace(/\n/g, ' ').trim()),
  };
}

// ---- skill install commands, from the Agent skills page ------------------

const skillsPage = read('website/pages/agent-skills.md');
const under = (heading, lang = 'sh') => fences(skillsPage.split(new RegExp(`^##+ ${heading}$`, 'm'))[1] ?? '', lang)[0];
const skills = [
  tab('skills CLI', 'sh', under('With the skills CLI')),
  tab('Claude Code', 'sh', under('Claude Code')),
  tab('Codex and Cursor', 'sh', under('Codex and Cursor')),
  tab('PowerShell', 'powershell', under('Windows PowerShell', 'powershell')),
].filter(Boolean);

const home = {
  intro: inline(intro.replace(/\n/g, ' ')),
  status: inline(plain(status.replace(/^> /gm, '').replace('**Project status:**', '')).replace(/^./, (c) => c.toUpperCase())),
  install: installTabs(install),
  build,
  bindings,
  skills: need(skills, 'skill install commands'),
  speed: speedData(),
  features: need(table(section('everything').body), 'feature table'),
  checks: need(table(section('verified').body), 'verification table'),
};
write(path.join(generated, 'home.json'), JSON.stringify(home, null, 2));

// ---- llms.txt, llms-full.txt, social image ----------------------------------

const blurb = read('llms.txt').match(/^> .+$/m)?.[0] ?? '> Machine learning library written in the Blood language.';
const llms = [
  '# Heme',
  '',
  blurb,
  '',
  `Source: ${REPO}. Each link below is the raw Markdown of a page; the whole site in one file is ${SITE}${BASE}/llms-full.txt`,
];
for (const group of sidebar) {
  llms.push('', `## ${group.label}`, '');
  for (const item of group.items) {
    const page = loaded.find((p) => p.slug === item.slug);
    llms.push(`- [${page.title}](${markdownUrl(page)})${page.description ? `: ${page.description}` : ''}`);
  }
}
write(path.join(publicDir, 'llms.txt'), `${llms.join('\n')}\n`);
const full = sidebar.flatMap((g) => g.items).map((i) => loaded.find((p) => p.slug === i.slug))
  .map((p) => `<!-- ${markdownUrl(p)} -->\n\n${p.markdown.trim()}\n`);
write(path.join(publicDir, 'llms-full.txt'), `# Heme documentation\n\n${blurb}\n\n${full.join('\n---\n\n')}`);
write(path.join(publicDir, 'index.md'), `# Heme\n\n${rewriteLinks(overviewBody(), 'README.md', true)}\n`);

const banner = await sharp(path.join(repo, 'assets/banner.svg'), { density: 96 }).resize(1200).png().toBuffer();
await sharp({ create: { width: 1200, height: 630, channels: 4, background: '#14080b' } })
  .composite([{ input: banner, gravity: 'centre' }])
  .png()
  .toFile(path.join(publicDir, 'og.png'));

console.log(`synced ${loaded.length} pages`);
