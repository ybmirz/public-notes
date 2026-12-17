import { createRequire } from 'module';
import fs from 'fs/promises';
import path from 'path';
import { jsxs, jsx } from 'preact/jsx-runtime';

createRequire(import.meta.url);
var esc = (s) => s.replace(/&/g, "&amp;").replace(/"/g, "&quot;").replace(/</g, "&lt;");
var Redirects = (opts) => {
  const redirects = opts?.redirects ?? {};
  return {
    name: "MiruRedirects",
    async emit(ctx) {
      const written = [];
      for (const [from, to] of Object.entries(redirects)) {
        const rel = from.replace(/^\/+|\/+$/g, "");
        const file = path.join(ctx.argv.output, `${rel}.html`);
        const depth = rel.split("/").length - 1;
        const href = (depth > 0 ? "../".repeat(depth) : "./") + to.replace(/^\/+/, "");
        const canonical = `https://${ctx.cfg.configuration.baseUrl}/${to.replace(/^\/+/, "")}`;
        await fs.mkdir(path.dirname(file), { recursive: true });
        await fs.writeFile(
          file,
          `<!DOCTYPE html><html lang="en"><head><title>${esc(to)}</title><link rel="canonical" href="${esc(canonical)}"><meta name="robots" content="noindex"><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=${esc(href)}"></head></html>`
        );
        written.push(file);
      }
      return written;
    }
  };
};

// node_modules/unist-util-is/lib/index.js
var convert = (
  // Note: overloads in JSDoc can’t yet use different `@template`s.
  /**
   * @type {(
   *   (<Condition extends string>(test: Condition) => (node: unknown, index?: number | null | undefined, parent?: Parent | null | undefined, context?: unknown) => node is Node & {type: Condition}) &
   *   (<Condition extends Props>(test: Condition) => (node: unknown, index?: number | null | undefined, parent?: Parent | null | undefined, context?: unknown) => node is Node & Condition) &
   *   (<Condition extends TestFunction>(test: Condition) => (node: unknown, index?: number | null | undefined, parent?: Parent | null | undefined, context?: unknown) => node is Node & Predicate<Condition, Node>) &
   *   ((test?: null | undefined) => (node?: unknown, index?: number | null | undefined, parent?: Parent | null | undefined, context?: unknown) => node is Node) &
   *   ((test?: Test) => Check)
   * )}
   */
  /**
   * @param {Test} [test]
   * @returns {Check}
   */
  (function(test) {
    if (test === null || test === void 0) {
      return ok;
    }
    if (typeof test === "function") {
      return castFactory(test);
    }
    if (typeof test === "object") {
      return Array.isArray(test) ? anyFactory(test) : (
        // Cast because `ReadonlyArray` goes into the above but `isArray`
        // narrows to `Array`.
        propertiesFactory(
          /** @type {Props} */
          test
        )
      );
    }
    if (typeof test === "string") {
      return typeFactory(test);
    }
    throw new Error("Expected function, string, or object as test");
  })
);
function anyFactory(tests) {
  const checks = [];
  let index = -1;
  while (++index < tests.length) {
    checks[index] = convert(tests[index]);
  }
  return castFactory(any);
  function any(...parameters) {
    let index2 = -1;
    while (++index2 < checks.length) {
      if (checks[index2].apply(this, parameters)) return true;
    }
    return false;
  }
}
function propertiesFactory(check) {
  const checkAsRecord = (
    /** @type {Record<string, unknown>} */
    check
  );
  return castFactory(all);
  function all(node) {
    const nodeAsRecord = (
      /** @type {Record<string, unknown>} */
      /** @type {unknown} */
      node
    );
    let key;
    for (key in check) {
      if (nodeAsRecord[key] !== checkAsRecord[key]) return false;
    }
    return true;
  }
}
function typeFactory(check) {
  return castFactory(type);
  function type(node) {
    return node && node.type === check;
  }
}
function castFactory(testFunction) {
  return check;
  function check(value, index, parent) {
    return Boolean(
      looksLikeANode(value) && testFunction.call(
        this,
        value,
        typeof index === "number" ? index : void 0,
        parent || void 0
      )
    );
  }
}
function ok() {
  return true;
}
function looksLikeANode(value) {
  return value !== null && typeof value === "object" && "type" in value;
}

// node_modules/unist-util-visit-parents/lib/color.node.js
function color(d) {
  return "\x1B[33m" + d + "\x1B[39m";
}

// node_modules/unist-util-visit-parents/lib/index.js
var empty = [];
var CONTINUE = true;
var EXIT = false;
var SKIP = "skip";
function visitParents(tree, test, visitor, reverse) {
  let check;
  if (typeof test === "function" && typeof visitor !== "function") {
    reverse = visitor;
    visitor = test;
  } else {
    check = test;
  }
  const is2 = convert(check);
  const step = reverse ? -1 : 1;
  factory(tree, void 0, [])();
  function factory(node, index, parents) {
    const value = (
      /** @type {Record<string, unknown>} */
      node && typeof node === "object" ? node : {}
    );
    if (typeof value.type === "string") {
      const name = (
        // `hast`
        typeof value.tagName === "string" ? value.tagName : (
          // `xast`
          typeof value.name === "string" ? value.name : void 0
        )
      );
      Object.defineProperty(visit2, "name", {
        value: "node (" + color(node.type + (name ? "<" + name + ">" : "")) + ")"
      });
    }
    return visit2;
    function visit2() {
      let result = empty;
      let subresult;
      let offset;
      let grandparents;
      if (!test || is2(node, index, parents[parents.length - 1] || void 0)) {
        result = toResult(visitor(node, parents));
        if (result[0] === EXIT) {
          return result;
        }
      }
      if ("children" in node && node.children) {
        const nodeAsParent = (
          /** @type {UnistParent} */
          node
        );
        if (nodeAsParent.children && result[0] !== SKIP) {
          offset = (reverse ? nodeAsParent.children.length : -1) + step;
          grandparents = parents.concat(nodeAsParent);
          while (offset > -1 && offset < nodeAsParent.children.length) {
            const child = nodeAsParent.children[offset];
            subresult = factory(child, offset, grandparents)();
            if (subresult[0] === EXIT) {
              return subresult;
            }
            offset = typeof subresult[1] === "number" ? subresult[1] : offset + step;
          }
        }
      }
      return result;
    }
  }
}
function toResult(value) {
  if (Array.isArray(value)) {
    return value;
  }
  if (typeof value === "number") {
    return [CONTINUE, value];
  }
  return value === null || value === void 0 ? empty : [value];
}

// node_modules/unist-util-visit/lib/index.js
function visit(tree, testOrVisitor, visitorOrReverse, maybeReverse) {
  let reverse;
  let test;
  let visitor;
  {
    test = testOrVisitor;
    visitor = visitorOrReverse;
    reverse = maybeReverse;
  }
  visitParents(tree, test, overload, reverse);
  function overload(node, parents) {
    const parent = parents[parents.length - 1];
    const index = parent ? parent.children.indexOf(node) : void 0;
    return visitor(node, index, parent);
  }
}

// src/sidenotes.ts
var isEl = (n, tag) => !!n && n.type === "element" && (!tag || n.tagName === tag);
var isBackref = (n) => isEl(n, "a") && (n.properties?.dataFootnoteBackref !== void 0 || String(n.properties?.className ?? "").includes("data-footnote-backref"));
var BLOCK = /* @__PURE__ */ new Set(["ul", "ol", "pre", "blockquote", "div", "table"]);
function inlineContent(li) {
  const out = [];
  for (const child of li.children) {
    if (isEl(child, "p")) {
      if (out.length > 0) out.push({ type: "text", value: " " });
      out.push(...child.children.filter((c) => !isBackref(c)));
    } else if (child.type === "text" && child.value.trim() === "") {
      continue;
    } else {
      const block = isEl(child) && BLOCK.has(child.tagName);
      if (!block && !isBackref(child)) out.push(child);
    }
  }
  return structuredClone(out);
}
var Sidenotes = () => ({
  name: "Sidenotes",
  htmlPlugins() {
    return [
      () => (tree) => {
        const notes = /* @__PURE__ */ new Map();
        visit(tree, "element", (node) => {
          if (isEl(node, "li") && typeof node.properties?.id === "string") {
            if (node.properties.id.includes("fn-")) notes.set(node.properties.id, node);
          }
        });
        if (notes.size === 0) return;
        visit(tree, "element", (node, index, parent) => {
          if (!isEl(node, "sup") || !parent || index === void 0) return;
          const a = node.children.find((c) => isEl(c, "a"));
          const href = a ? String(a.properties?.href ?? "") : "";
          if (!a || !href.startsWith("#")) return;
          const li = notes.get(decodeURIComponent(href.slice(1)));
          if (!li) return;
          const num = a.children.map((c) => c.type === "text" ? c.value : "").join("");
          const side = {
            type: "element",
            tagName: "span",
            properties: { className: ["sidenote"], role: "note" },
            children: [
              { type: "element", tagName: "span", properties: { className: ["sidenote-num"] }, children: [{ type: "text", value: num }] },
              { type: "text", value: " " },
              ...inlineContent(li)
            ]
          };
          parent.children.splice(index + 1, 0, side);
          return [SKIP, index + 2];
        });
      }
    ];
  }
});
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

export { BookNav_default as BookNav, Miru_default as Miru, Now_default as Now, Redirects, Sidenotes };
//# sourceMappingURL=index.js.map
//# sourceMappingURL=index.js.map