import type { QuartzTransformerPlugin } from "@quartz-community/types";
import type { Element, ElementContent, Root } from "hast";
import { visit, SKIP } from "unist-util-visit";

// Tufte-style sidenotes from GFM footnotes. Each footnote reference gets a copy of its
// footnote text right after it, in a <span class="sidenote">; CSS floats these into the
// margin on wide screens and hides them elsewhere, where the footnote list stays.
const isEl = (n: unknown, tag?: string): n is Element =>
  !!n && (n as Element).type === "element" && (!tag || (n as Element).tagName === tag);

const isBackref = (n: ElementContent) =>
  isEl(n, "a") &&
  (n.properties?.dataFootnoteBackref !== undefined ||
    String(n.properties?.className ?? "").includes("data-footnote-backref"));

const BLOCK = new Set(["ul", "ol", "pre", "blockquote", "div", "table"]);

// Block content (p, ul, …) can't sit inside a <span>: keep inline children, paragraphs joined.
function inlineContent(li: Element): ElementContent[] {
  const out: ElementContent[] = [];
  for (const child of li.children) {
    if (isEl(child, "p")) {
      if (out.length > 0) out.push({ type: "text", value: " " });
      out.push(...child.children.filter((c) => !isBackref(c)));
    } else if (child.type === "text" && child.value.trim() === "") {
      continue;
    } else {
      const block = isEl(child) && BLOCK.has((child as Element).tagName);
      if (!block && !isBackref(child as ElementContent)) out.push(child as ElementContent);
    }
  }
  return structuredClone(out);
}

export const Sidenotes: QuartzTransformerPlugin = () => ({
  name: "Sidenotes",
  htmlPlugins() {
    return [
      () => (tree: Root) => {
        const notes = new Map<string, Element>();
        visit(tree, "element", (node: Element) => {
          if (isEl(node, "li") && typeof node.properties?.id === "string") {
            if (node.properties.id.includes("fn-")) notes.set(node.properties.id, node);
          }
        });
        if (notes.size === 0) return;

        visit(tree, "element", (node: Element, index, parent) => {
          if (!isEl(node, "sup") || !parent || index === undefined) return;
          const a = node.children.find((c): c is Element => isEl(c, "a"));
          const href = a ? String(a.properties?.href ?? "") : "";
          if (!a || !href.startsWith("#")) return;
          const li = notes.get(decodeURIComponent(href.slice(1)));
          if (!li) return;
          const num = a.children.map((c) => (c.type === "text" ? c.value : "")).join("");
          const side: Element = {
            type: "element",
            tagName: "span",
            properties: { className: ["sidenote"], role: "note" },
            children: [
              { type: "element", tagName: "span", properties: { className: ["sidenote-num"] }, children: [{ type: "text", value: num }] },
              { type: "text", value: " " },
              ...inlineContent(li),
            ],
          };
          parent.children.splice(index + 1, 0, side);
          return [SKIP, index + 2];
        });
      },
    ];
  },
});
