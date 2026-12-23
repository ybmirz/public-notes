import type {
  QuartzComponent,
  QuartzComponentConstructor,
  QuartzComponentProps,
} from "@quartz-community/types";
import { resolveRelative, type FullSlug } from "@quartz-community/utils/path";
import { classNames } from "../util/lang";
import style from "./styles/now.scss";

export interface NowOptions {
  /** slug of the page whose frontmatter `now:` list is shown */
  page: string;
  title: string;
}

type NowItem = { label?: string; text?: string };

// "# now" block (ellie.wtf / nownownow.com): what Mirza is doing right now, read from the
// `now:` list in now.md's frontmatter, with a link to that page.
export default ((opts?: Partial<NowOptions>) => {
  const { page = "now", title = "now" } = opts ?? {};

  const Now: QuartzComponent = ({ fileData, allFiles, displayClass }: QuartzComponentProps) => {
    const src = (allFiles as Array<Record<string, any>>).find((f) => f.slug === page);
    const items = (src?.frontmatter?.now ?? []) as NowItem[];
    if (!src || items.length === 0 || !fileData.slug) return null;
    const href = resolveRelative(fileData.slug as FullSlug, page as FullSlug);
    const updated = src.frontmatter?.updated ? String(src.frontmatter.updated) : "";

    return (
      <section class={classNames(displayClass, "now-block")}>
        <header>
          <h3>{title}</h3>
          <a class="internal now-more" href={href}>
            ~/{page}
          </a>
        </header>
        <ul>
          {items.map((it) => (
            <li>
              <span class="now-label">{it.label}</span>
              <span class="now-arrow"> → </span>
              <span class="now-text">{it.text}</span>
            </li>
          ))}
        </ul>
        {updated && <p class="now-updated">updated {updated}</p>}
      </section>
    );
  };

  Now.css = style;
  return Now;
}) satisfies QuartzComponentConstructor<Partial<NowOptions>>;
