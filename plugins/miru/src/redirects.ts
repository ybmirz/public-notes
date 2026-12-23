import fs from "fs/promises";
import path from "path";
import type { FilePath, QuartzEmitterPlugin } from "@quartz-community/types";

export interface RedirectsOptions {
  /** old path (as it was published, no leading slash, no .html) → new path */
  redirects: Record<string, string>;
}

const esc = (s: string) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");

// Writes `<old>.html` pages that send visitors (and search engines, via canonical +
// meta refresh) to the new address. For URLs Quartz's own alias and case redirects
// can't produce, e.g. folder notes that became folder pages in Quartz 5.
export const Redirects: QuartzEmitterPlugin<Partial<RedirectsOptions>> = (opts) => {
  const redirects = opts?.redirects ?? {};
  return {
    name: "MiruRedirects",
    async emit(ctx) {
      const written: FilePath[] = [];
      for (const [from, to] of Object.entries(redirects)) {
        const rel = from.replace(/^\/+|\/+$/g, "");
        const file = path.join(ctx.argv.output, `${rel}.html`);
        const depth = rel.split("/").length - 1;
        const href = (depth > 0 ? "../".repeat(depth) : "./") + to.replace(/^\/+/, "");
        const canonical = `https://${ctx.cfg.configuration.baseUrl}/${to.replace(/^\/+/, "")}`;
        await fs.mkdir(path.dirname(file), { recursive: true });
        await fs.writeFile(
          file,
          `<!DOCTYPE html><html lang="en"><head><title>${esc(to)}</title>` +
            `<link rel="canonical" href="${esc(canonical)}">` +
            `<meta name="robots" content="noindex">` +
            `<meta charset="utf-8"><meta http-equiv="refresh" content="0; url=${esc(href)}">` +
            `</head></html>`,
        );
        written.push(file as FilePath);
      }
      return written;
    },
  };
};
