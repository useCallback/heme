import { defineEcConfig } from '@astrojs/starlight/expressive-code';
import blood from './src/grammars/blood.json' with { type: 'json' };

export default defineEcConfig({
  shiki: { langs: [blood] },
  styleOverrides: { borderRadius: '0.6rem', codeFontFamily: "'JetBrains Mono Variable', monospace" },
});
