// Site-specific plugin for notes.mirzahiday.at.
// Processing parts are found by the instance each exported factory returns
// (Redirects: emitter, Sidenotes: transformer). Components are loaded from the
// "./components" export by the names in package.json → quartz.components.
export { Redirects } from "./redirects";
export type { RedirectsOptions } from "./redirects";
export { Sidenotes } from "./sidenotes";
export { Miru, BookNav, Now } from "./components/index";
