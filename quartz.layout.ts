import { PageLayout, SharedLayout } from "./quartz/cfg"
import * as Component from "./quartz/components"

// Explorer order. Names with a two-digit prefix ("00 Pengantar", "01 Deposisi Fisis (PVD)",
// "02 PECVD") sort by that prefix, before unnumbered siblings, so the FI5131 book keeps its
// reading order even though folder titles come from their index pages. Everything else keeps
// Quartz's default: folders first, then alphabetical by title.
const explorerOpts: Parameters<typeof Component.Explorer>[0] = {
  sortFn: (a, b) => {
    const numbered = (n: { name: string }) => /^\d\d[ -]/.test(n.name)
    if (numbered(a) || numbered(b)) {
      if (numbered(a) && numbered(b)) {
        return a.name.localeCompare(b.name, undefined, { numeric: true })
      }
      return numbered(a) ? -1 : 1
    }
    if ((!a.file && !b.file) || (a.file && b.file)) {
      return a.displayName.localeCompare(b.displayName, undefined, {
        numeric: true,
        sensitivity: "base",
      })
    }
    return a.file && !b.file ? 1 : -1
  },
}

// components shared across all pages
export const sharedPageComponents: SharedLayout = {
  head: Component.Head(),
  header: [],
  afterBody: [],
  footer: Component.Footer({
    links: {
      GitHub: "https://github.com/ybmirz",
    },
  }),
}

// components for pages that display a single page (e.g. a single note)
export const defaultContentPageLayout: PageLayout = {
  beforeBody: [
    Component.Breadcrumbs(),
    Component.ArticleTitle(),
    Component.ContentMeta(),
    Component.BookNav(),
    Component.TagList(),
  ],
  left: [
    Component.PageTitle(),
    Component.MobileOnly(Component.Spacer()),
    Component.Search(),
    Component.Darkmode(),
    Component.DesktopOnly(Component.Explorer(explorerOpts)),
  ],
  right: [
    Component.Graph(),
    Component.DesktopOnly(Component.TableOfContents()),
    Component.DesktopOnly(Component.Backlinks()),
    Component.MobileOnly(Component.Explorer(explorerOpts)),
  ],
}

// components for pages that display lists of pages  (e.g. tags or folders)
export const defaultListPageLayout: PageLayout = {
  beforeBody: [Component.Breadcrumbs(), Component.ArticleTitle(), Component.ContentMeta()],
  left: [
    Component.PageTitle(),
    Component.MobileOnly(Component.Spacer()),
    Component.Search(),
    Component.Darkmode(),
    Component.DesktopOnly(Component.Explorer(explorerOpts)),
  ],
  right: [],
}
