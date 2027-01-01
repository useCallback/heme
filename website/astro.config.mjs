import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { BASE, REPO, SITE } from './site.config.mjs';
import sidebar from './src/generated/sidebar.json';

export default defineConfig({
  site: SITE,
  base: BASE,
  trailingSlash: 'always',
  integrations: [
    starlight({
      title: 'Heme',
      description: 'Machine learning library and command written in the Blood language.',
      logo: { src: './src/assets/logo.svg' },
      favicon: '/favicon.svg',
      social: [{ icon: 'github', label: 'GitHub', href: REPO }],
      customCss: [
        '@fontsource-variable/inter',
        '@fontsource-variable/sora',
        '@fontsource-variable/jetbrains-mono',
        './src/styles/custom.css',
      ],
      components: {
        PageTitle: './src/components/PageTitle.astro',
        Footer: './src/components/Footer.astro',
      },
      head: [
        { tag: 'meta', attrs: { property: 'og:image', content: `${SITE}${BASE}/og.png` } },
        { tag: 'meta', attrs: { name: 'twitter:image', content: `${SITE}${BASE}/og.png` } },
      ],
      sidebar,
    }),
  ],
});
