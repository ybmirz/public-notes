# miru (site plugin for notes.mirzahiday.at)

Local Quartz 5 plugin, loaded from `quartz.config.yaml` as `source: ./plugins/miru`.

- `BookNav` component: FI5131 book navigation (chapter crumb, authors + NIM, download link, prev/next).
- `Redirects` emitter: `options.redirects` maps old published paths to new ones.

Edit `src/`, then `npm install && npm run build` and commit `dist/` (the site build uses the committed `dist/`).
