import { QuartzEmitterPlugin } from '@quartz-community/types';
export { BookNav } from './components/index.js';

interface RedirectsOptions {
    /** old path (as it was published, no leading slash, no .html) → new path */
    redirects: Record<string, string>;
}
declare const Redirects: QuartzEmitterPlugin<Partial<RedirectsOptions>>;

export { Redirects, type RedirectsOptions };
