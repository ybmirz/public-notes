import { createRequire } from 'module';
import { jsxs, jsx } from 'preact/jsx-runtime';

createRequire(import.meta.url);
function simplifySlug(fp) {
  const res = stripSlashes(trimSuffix(fp, "index"), true);
  return res.length === 0 ? "/" : res;
}
function slugifyFilePath(fp, excludeExt) {
  fp = stripSlashes(fp);
  const ext = getFileExtension(fp);
  const withoutFileExt = fp.replace(new RegExp(ext + "$"), "");
  const finalExt = [".md", ".html", void 0].includes(ext) ? "" : ext;
  let slug2 = _sluggify(withoutFileExt);
  if (endsWith(slug2, "_index")) {
    slug2 = slug2.replace(/_index$/, "index");
  }
  const segments = slug2.split("/");
  if (segments.length >= 2 && segments[segments.length - 1] === segments[segments.length - 2]) {
    segments[segments.length - 1] = "index";
    slug2 = segments.join("/");
  }
  return slug2 + (finalExt ?? "");
}
function joinSegments(...args) {
  if (args.length === 0) {
    return "";
  }
  let joined = args.filter((segment) => segment !== "" && segment !== "/").map((segment) => stripSlashes(segment)).join("/");
  const first = args[0];
  const last = args[args.length - 1];
  if (first?.startsWith("/")) {
    joined = "/" + joined;
  }
  if (last?.endsWith("/")) {
    joined = joined + "/";
  }
  return joined;
}
function endsWith(s, suffix) {
  return s === suffix || s.endsWith("/" + suffix);
}
function trimSuffix(s, suffix) {
  if (endsWith(s, suffix)) {
    s = s.slice(0, -suffix.length);
  }
  return s;
}
function stripSlashes(s, onlyStripPrefix) {
  if (s.startsWith("/")) {
    s = s.substring(1);
  }
  if (!onlyStripPrefix && s.endsWith("/")) {
    s = s.slice(0, -1);
  }
  return s;
}
function getFileExtension(s) {
  return s.match(/\.[A-Za-z0-9]+$/)?.[0];
}
function pathToRoot(slug2) {
  let rootPath = slug2.split("/").filter((x) => x !== "").slice(0, -1).map((_) => "..").join("/");
  if (rootPath.length === 0) {
    rootPath = ".";
  }
  return rootPath;
}
function resolveRelative(current, target) {
  const res = joinSegments(pathToRoot(current), simplifySlug(target));
  return res;
}
function slugifyPath(s) {
  return s.split("/").map(
    (segment) => segment.replace(/\s/g, "-").replace(/&/g, "-and-").replace(/%/g, "-percent").replace(/\?/g, "").replace(/#/g, "").replace(/[<>:"|*]/g, "").toLowerCase()
  ).join("/").replace(/\/$/, "");
}
function _sluggify(s) {
  return slugifyPath(s);
}

// node_modules/@quartz-community/utils/dist/lang.js
function classNames(...classes) {
  return classes.filter(Boolean).join(" ");
}

// src/components/styles/booknav.scss
var booknav_default = ".book-nav {\n  margin: 0.5rem 0 1rem 0;\n  font-size: 0.9rem;\n  color: var(--darkgray);\n}\n.book-nav .book-crumb {\n  color: var(--gray);\n}\n.book-nav .book-meta {\n  display: flex;\n  flex-wrap: wrap;\n  gap: 0.25rem 1rem;\n  margin-top: 0.25rem;\n}\n.book-nav .book-prevnext {\n  display: flex;\n  justify-content: space-between;\n  gap: 1rem;\n  margin-top: 0.5rem;\n  padding-top: 0.5rem;\n  border-top: 1px solid var(--lightgray);\n}\n.book-nav .book-prevnext a:last-child {\n  text-align: right;\n  margin-left: auto;\n}";
var CHAPTERS = {
  pvd: { order: 1, label: "Bab 1 \xB7 Deposisi Fisis" },
  cvd: { order: 2, label: "Bab 2 \xB7 Deposisi Kimia" },
  ecd: { order: 3, label: "Bab 3 \xB7 Deposisi Elektrokimia" }
};
var NO_NIM = /* @__PURE__ */ new Set(["", "TBD", "00000000"]);
var dirOf = (s) => s.slice(0, s.lastIndexOf("/"));
var BookNav_default = (() => {
  const BookNav = ({ fileData, allFiles, displayClass }) => {
    const fm = fileData.frontmatter ?? {};
    const chapter = CHAPTERS[String(fm.chapter ?? "")];
    if (!chapter || !fileData.slug || !fileData.relativePath) return null;
    const here = fileData.slug;
    const sectionDir = dirOf(here);
    const chapterIndex = `${dirOf(sectionDir)}/index`;
    const authors = (fm.authors ?? []).map((a) => {
      const nim = String(a?.nim ?? "").trim();
      return `${a?.name ?? ""} \xB7 ${NO_NIM.has(nim) ? "NIM menyusul" : nim}`;
    });
    const src = fm.source_file ? String(fm.source_file) : "";
    const srcHref = src ? resolveRelative(
      here,
      slugifyFilePath(
        `${dirOf(String(fileData.relativePath))}/${src}`
      )
    ) : "";
    const book = allFiles.filter((f) => CHAPTERS[String(f.frontmatter?.chapter ?? "")] && f.slug).sort((a, b) => {
      const fa = a.frontmatter;
      const fb = b.frontmatter;
      return CHAPTERS[fa.chapter].order - CHAPTERS[fb.chapter].order || dirOf(a.slug).localeCompare(dirOf(b.slug)) || (Number(fa.order) || 0) - (Number(fb.order) || 0) || String(fa.title).localeCompare(String(fb.title));
    });
    const i = book.findIndex((f) => f.slug === here);
    const prev = i > 0 ? book[i - 1] : void 0;
    const next = i >= 0 && i < book.length - 1 ? book[i + 1] : void 0;
    return /* @__PURE__ */ jsxs("div", { class: classNames(displayClass, "book-nav"), "data-chapter": fm.chapter, children: [
      /* @__PURE__ */ jsxs("div", { class: "book-crumb", children: [
        /* @__PURE__ */ jsx("a", { href: resolveRelative(here, chapterIndex), class: "internal", children: chapter.label }),
        /* @__PURE__ */ jsx("span", { class: "sep", children: " \u203A " }),
        /* @__PURE__ */ jsx("span", { children: String(fm.section ?? "") })
      ] }),
      /* @__PURE__ */ jsxs("div", { class: "book-meta", children: [
        authors.length > 0 && /* @__PURE__ */ jsx("span", { class: "book-authors", children: authors.join("; ") }),
        srcHref && /* @__PURE__ */ jsx("a", { class: "book-source", href: srcHref, download: true, children: "Unduh berkas asli" })
      ] }),
      (prev || next) && /* @__PURE__ */ jsxs("div", { class: "book-prevnext", children: [
        prev ? /* @__PURE__ */ jsxs("a", { class: "internal", rel: "prev", href: resolveRelative(here, prev.slug), children: [
          "\u2190 ",
          prev.frontmatter?.title
        ] }) : /* @__PURE__ */ jsx("span", {}),
        next ? /* @__PURE__ */ jsxs("a", { class: "internal", rel: "next", href: resolveRelative(here, next.slug), children: [
          next.frontmatter?.title,
          " \u2192"
        ] }) : /* @__PURE__ */ jsx("span", {})
      ] })
    ] });
  };
  BookNav.css = booknav_default;
  return BookNav;
});

// src/components/styles/now.scss
var now_default = '.now-block {\n  font-family: var(--oxo-mono, monospace);\n  font-size: 0.85rem;\n}\n.now-block header {\n  display: flex;\n  align-items: baseline;\n  justify-content: space-between;\n  gap: 1rem;\n}\n.now-block h3 {\n  margin: 0 0 0.4rem;\n  font-size: 1rem;\n}\n.now-block h3::before {\n  content: "# ";\n  color: var(--oxo-pink, var(--tertiary));\n}\n.now-block .now-more {\n  color: var(--gray);\n  font-size: 0.8rem;\n}\n.now-block ul {\n  list-style: none;\n  margin: 0;\n  padding: 0 0 0 0.8rem;\n  border-left: 1px solid var(--lightgray);\n}\n.now-block li {\n  margin: 0.2rem 0;\n}\n.now-block .now-label {\n  color: var(--gray);\n}\n.now-block .now-arrow {\n  color: var(--lightgray);\n}\n.now-block .now-text {\n  color: var(--darkgray);\n}\n.now-block .now-updated {\n  color: var(--gray);\n  font-size: 0.75rem;\n  margin: 0.4rem 0 0 0.8rem;\n}';
var Now_default = ((opts) => {
  const { page = "now", title = "now" } = opts ?? {};
  const Now = ({ fileData, allFiles, displayClass }) => {
    const src = allFiles.find((f) => f.slug === page);
    const items = src?.frontmatter?.now ?? [];
    if (!src || items.length === 0 || !fileData.slug) return null;
    const href = resolveRelative(fileData.slug, page);
    const updated = src.frontmatter?.updated ? String(src.frontmatter.updated) : "";
    return /* @__PURE__ */ jsxs("section", { class: classNames(displayClass, "now-block"), children: [
      /* @__PURE__ */ jsxs("header", { children: [
        /* @__PURE__ */ jsx("h3", { children: title }),
        /* @__PURE__ */ jsxs("a", { class: "internal now-more", href, children: [
          "~/",
          page
        ] })
      ] }),
      /* @__PURE__ */ jsx("ul", { children: items.map((it) => /* @__PURE__ */ jsxs("li", { children: [
        /* @__PURE__ */ jsx("span", { class: "now-label", children: it.label }),
        /* @__PURE__ */ jsx("span", { class: "now-arrow", children: " \u2192 " }),
        /* @__PURE__ */ jsx("span", { class: "now-text", children: it.text })
      ] })) }),
      updated && /* @__PURE__ */ jsxs("p", { class: "now-updated", children: [
        "updated ",
        updated
      ] })
    ] });
  };
  Now.css = now_default;
  return Now;
});

// src/components/Miru.tsx
var Miru_default = ((opts) => {
  const BookNav = BookNav_default();
  const Now = Now_default(opts?.now);
  const Miru = (props) => {
    if (props.fileData.slug === "index") return Now(props);
    return BookNav(props);
  };
  Miru.css = [BookNav.css, Now.css].filter(Boolean).join("\n");
  return Miru;
});

export { BookNav_default as BookNav, Miru_default as Miru, Now_default as Now };
//# sourceMappingURL=index.js.map
//# sourceMappingURL=index.js.map