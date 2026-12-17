import { QuartzEmitterPlugin, QuartzTransformerPlugin } from '@quartz-community/types';
export { BookNav, Miru, Now } from './components/index.js';

interface RedirectsOptions {
    /** old path (as it was published, no leading slash, no .html) → new path */
    redirects: Record<string, string>;
}
declare const Redirects: QuartzEmitterPlugin<Partial<RedirectsOptions>>;

declare const Sidenotes: QuartzTransformerPlugin;

export { Redirects, type RedirectsOptions, Sidenotes };
