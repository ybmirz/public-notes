import type {
  QuartzComponent,
  QuartzComponentConstructor,
  QuartzComponentProps,
} from "@quartz-community/types";
import BookNavCtor from "./BookNav";
import NowCtor, { type NowOptions } from "./Now";

export interface MiruOptions {
  now?: Partial<NowOptions>;
}

// Quartz places one component per plugin entry, so this plugin's single component picks
// what to show: the "now" block on the home page, the chapter bar on FI5131 articles.
export default ((opts?: MiruOptions) => {
  const BookNav = BookNavCtor();
  const Now = NowCtor(opts?.now);

  const Miru: QuartzComponent = (props: QuartzComponentProps) => {
    if (props.fileData.slug === "index") return Now(props);
    return BookNav(props);
  };

  Miru.css = [BookNav.css, Now.css].filter(Boolean).join("\n");
  return Miru;
}) satisfies QuartzComponentConstructor<MiruOptions>;
