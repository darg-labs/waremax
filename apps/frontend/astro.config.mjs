import { defineConfig } from 'astro/config';
import vue from '@astrojs/vue';

// Tailwind 3 is applied through PostCSS (postcss.config.mjs); the
// @astrojs/tailwind integration does not support Astro >= 6.
export default defineConfig({
  site: 'https://waremax.skelfresearch.com',
  integrations: [vue()],
  output: 'static',
});
