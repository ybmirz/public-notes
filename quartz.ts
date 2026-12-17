import { loadQuartzConfig, loadQuartzLayout } from "./quartz/plugins/loader/config-loader"
import * as ExternalPlugin from "./.quartz/plugins"

// Explorer order. Names with a two-digit prefix ("00 Pengantar", "01 Deposisi Fisis (PVD)",
// "02 PECVD") sort by that prefix, before unnumbered siblings, so the FI5131 book keeps its
// reading order even though folder titles come from their index pages. Everything else keeps
// Quartz's default: folders first, then by title in natural order.
// sortFn is serialised and run in the browser: no inner named functions (the bundler would
// wrap them in __name(), which doesn't exist there), no imports.
ExternalPlugin.Explorer({
  sortFn: (a, b) => {
    const sa = a.slugSegment ?? ""
    const sb = b.slugSegment ?? ""
    const na = /^\d\d[ -]/.test(sa)
    const nb = /^\d\d[ -]/.test(sb)
    if (na && nb) return sa.localeCompare(sb, undefined, { numeric: true })
    if (na !== nb) return na ? -1 : 1
    if (a.isFolder === b.isFolder) {
      return (a.displayName ?? "").localeCompare(b.displayName ?? "", undefined, {
        numeric: true,
        sensitivity: "base",
      })
    }
    return a.isFolder ? -1 : 1
  },
})

const config = await loadQuartzConfig()
export default config
export const layout = await loadQuartzLayout()
