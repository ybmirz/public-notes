import { QuartzComponent } from '@quartz-community/types';

interface NowOptions {
    /** slug of the page whose frontmatter `now:` list is shown */
    page: string;
    title: string;
}
declare const _default$2: (opts?: Partial<NowOptions>) => QuartzComponent;

interface MiruOptions {
    now?: Partial<NowOptions>;
}
declare const _default$1: (opts?: MiruOptions) => QuartzComponent;

declare const _default: () => QuartzComponent;

export { _default as BookNav, _default$1 as Miru, _default$2 as Now };
