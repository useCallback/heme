// Fails on any internal link, asset or anchor in dist/ that does not resolve.
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { BASE, SITE } from '../site.config.mjs';

const dist = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../dist');
const files = fs.readdirSync(dist, { recursive: true }).map((f) => f.replaceAll('\\', '/'));
const ids = new Map();
const idsOf = (file) => {
  if (!ids.has(file)) {
    const html = fs.readFileSync(path.join(dist, file), 'utf8');
    ids.set(file, new Set([...html.matchAll(/\sid="([^"]+)"/g)].map((m) => m[1])));
  }
  return ids.get(file);
};
const resolve = (pathname) => {
  const rel = decodeURIComponent(pathname.slice(BASE.length + 1));
  const file = rel === '' || rel.endsWith('/') ? `${rel}index.html` : rel;
  return fs.existsSync(path.join(dist, file)) ? file : undefined;
};

const broken = [];
let checked = 0;
for (const file of files.filter((f) => /\.(html|md|txt)$/.test(f))) {
  const html = file.endsWith('.html');
  let text = fs.readFileSync(path.join(dist, file), 'utf8');
  // Links inside code samples are text, not links.
  text = html ? text.replace(/<pre[\s\S]*?<\/pre>|<code[\s\S]*?<\/code>/g, '') : text.replace(/^```[\s\S]*?^```/gm, '').replace(/`[^`\n]*`/g, '');
  const links = html ? text.matchAll(/\s(?:href|src)="([^"]*)"/g) : text.matchAll(/\]\(([^)\s]+)\)|(https:\/\/usecallback\.github\.io\/heme\/[^\s)>]*)/g);
  const here = `${SITE}${BASE}/${file.replace(/index\.html$/, '')}`;
  for (const match of links) {
    const link = (match[1] ?? match[2]).replaceAll('&amp;', '&').replace(/[.,]$/, '');
    const url = new URL(link, here);
    if (url.origin !== SITE) continue;
    checked++;
    // The 404 page is served from any address, and Astro gives it no canonical file.
    if (file === '404.html' && url.pathname.endsWith('/404/')) continue;
    const target = url.pathname.startsWith(`${BASE}/`) ? resolve(url.pathname) : undefined;
    const anchor = decodeURIComponent(url.hash.slice(1));
    if (!target) broken.push(`${file}: ${link}`);
    else if (anchor && anchor !== '_top' && target.endsWith('.html') && !idsOf(target).has(anchor)) broken.push(`${file}: ${link} (no anchor)`);
  }
}
if (broken.length) {
  console.error(`${broken.length} broken internal links:\n${[...new Set(broken)].join('\n')}`);
  process.exit(1);
}
console.log(`links ok: ${checked} internal links checked`);
