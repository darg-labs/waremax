import { defineConfig } from 'astro/config';
import vue from '@astrojs/vue';

// Tailwind 3 is applied through PostCSS (postcss.config.mjs); the
// @astrojs/tailwind integration does not support Astro >= 6.
export default defineConfig({
  // Public URL of your deployment (canonical links); set SITE_URL at build
  // time. Optional: nothing breaks when it is unset.
  site: process.env.SITE_URL || undefined,
  integrations: [vue()],
  output: 'static',
});
