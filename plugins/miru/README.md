# miru (site plugin for notes.mirzahiday.at)

Local Quartz 5 plugin, loaded from `quartz.config.yaml` as `source: ./plugins/miru`.

- `Miru` component (beforeBody): the "now" block on the home page (from the `now:` list in
  `content/now.md`'s frontmatter), the FI5131 chapter bar (`BookNav`) on class-work articles.
  Quartz places one component per plugin entry, hence one component that picks.
- `Sidenotes` transformer: copies each GFM footnote next to its reference as `<span class="sidenote">`;
  `custom.scss` floats them into the margin on wide screens and hides the footnote list there.
- `Redirects` emitter: `options.redirects` maps old published paths to new ones.

Edit `src/`, then `npm install && npm run build` and commit `dist/` (the site build uses the committed `dist/`).
