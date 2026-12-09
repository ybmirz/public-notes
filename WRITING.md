# Writing workflow (notes.mirzahiday.at)

Posts live in `content/Writing/`. One file per post, file name = post title (it becomes the URL), no date prefix.

## Write
1. In Obsidian, new note in `Writing/` from the **Template, Post** template (`content/Resources/Template, Post.md`; templates are never published).
2. Fill the frontmatter:
   - `title`: the headline.
   - `date`: publish date. Posts are listed newest first by this.
   - `description`: 1–2 sentences, **with your name and the subject in it** ("Mirza Hidayat on …"). This is the Google snippet and what AI answer engines quote.
   - `tags`: always `writing` plus a series tag: `iotwatt`, `physics`, `tooling`, `coffee`.
   - `draft: true` until it's ready.
3. Write it like the existing posts: a lowercase italic hook, short sections, bold takeaways, a "What's next", and a link back to [[about]].

## Publish
- Flip `draft: false` and run `npx quartz sync`, or open a PR into `v4`. Merge → `deploy.yml` publishes in ~2 min.
- In Search Console: URL Inspection → Request indexing for the new post (optional; the sitemap covers it).

## Search (SEO/AEO) checklist per post
- Name + employer/school in `description` where relevant ("technical lead of IoTWatt at Saturn Pyro", "Magister Fisika at ITB").
- One clear H3 per idea; state facts plainly in the first sentence of a section (answer engines lift these).
- Link to at least one related note and to `about`.
- No client names, colleague names, internal hosts, issue IDs or security details.

## Series
Building IoTWatt (`iotwatt`) · Physics at ITB (`physics`) · Tools I build (`tooling`) · Coffee (`coffee`).
Ideas backlog: `content/Resources/Writing Logs.md` (draft, not published).
