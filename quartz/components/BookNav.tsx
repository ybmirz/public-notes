import { QuartzComponent, QuartzComponentConstructor, QuartzComponentProps } from "./types"
import { classNames } from "../util/lang"
import { FilePath, FullSlug, resolveRelative, slugifyFilePath } from "../util/path"

// Book navigation for the FI5131 class-work articles. Renders only when the frontmatter has `chapter`.
const CHAPTERS: Record<string, { order: number; label: string }> = {
  pvd: { order: 1, label: "Bab 1 · Deposisi Fisis" },
  cvd: { order: 2, label: "Bab 2 · Deposisi Kimia" },
  ecd: { order: 3, label: "Bab 3 · Deposisi Elektrokimia" },
}
const NO_NIM = new Set(["", "TBD", "00000000"])

type Fm = Record<string, any>

const dirOf = (s: string) => s.slice(0, s.lastIndexOf("/"))

const BookNav: QuartzComponent = ({ fileData, allFiles, displayClass }: QuartzComponentProps) => {
  const fm = (fileData.frontmatter ?? {}) as Fm
  const chapter = CHAPTERS[String(fm.chapter ?? "")]
  if (!chapter || !fileData.slug || !fileData.relativePath) return null
  const here = fileData.slug as FullSlug

  const sectionDir = dirOf(here)
  const chapterIndex = `${dirOf(sectionDir)}/index` as FullSlug

  const authors = ((fm.authors ?? []) as Fm[]).map((a) => {
    const nim = String(a?.nim ?? "").trim()
    return `${a?.name ?? ""} · ${NO_NIM.has(nim) ? "NIM menyusul" : nim}`
  })

  const src = fm.source_file ? String(fm.source_file) : ""
  const srcHref = src
    ? resolveRelative(
        here,
        slugifyFilePath(`${dirOf(fileData.relativePath)}/${src}` as FilePath) as unknown as FullSlug,
      )
    : ""

  const book = allFiles
    .filter((f) => CHAPTERS[String((f.frontmatter as Fm | undefined)?.chapter ?? "")] && f.slug)
    .sort((a, b) => {
      const fa = a.frontmatter as Fm
      const fb = b.frontmatter as Fm
      return (
        CHAPTERS[fa.chapter].order - CHAPTERS[fb.chapter].order ||
        dirOf(a.slug!).localeCompare(dirOf(b.slug!)) ||
        (Number(fa.order) || 0) - (Number(fb.order) || 0) ||
        String(fa.title).localeCompare(String(fb.title))
      )
    })
  const i = book.findIndex((f) => f.slug === here)
  const prev = i > 0 ? book[i - 1] : undefined
  const next = i >= 0 && i < book.length - 1 ? book[i + 1] : undefined

  return (
    <div class={classNames(displayClass, "book-nav")}>
      <div class="book-crumb">
        <a href={resolveRelative(here, chapterIndex)} class="internal">
          {chapter.label}
        </a>
        <span class="sep"> › </span>
        <span>{String(fm.section ?? "")}</span>
      </div>
      <div class="book-meta">
        {authors.length > 0 && <span class="book-authors">{authors.join("; ")}</span>}
        {srcHref && (
          <a class="book-source" href={srcHref} download>
            Unduh berkas asli
          </a>
        )}
      </div>
      {(prev || next) && (
        <div class="book-prevnext">
          {prev ? (
            <a class="internal" rel="prev" href={resolveRelative(here, prev.slug!)}>
              ← {prev.frontmatter?.title}
            </a>
          ) : (
            <span />
          )}
          {next ? (
            <a class="internal" rel="next" href={resolveRelative(here, next.slug!)}>
              {next.frontmatter?.title} →
            </a>
          ) : (
            <span />
          )}
        </div>
      )}
    </div>
  )
}

BookNav.css = `
.book-nav {
  margin: 0.5rem 0 1rem 0;
  font-size: 0.9rem;
  color: var(--darkgray);
}
.book-nav .book-crumb {
  color: var(--gray);
}
.book-nav .book-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 0.25rem 1rem;
  margin-top: 0.25rem;
}
.book-nav .book-prevnext {
  display: flex;
  justify-content: space-between;
  gap: 1rem;
  margin-top: 0.5rem;
  padding-top: 0.5rem;
  border-top: 1px solid var(--lightgray);
}
.book-nav .book-prevnext a:last-child {
  text-align: right;
  margin-left: auto;
}
`

export default (() => BookNav) satisfies QuartzComponentConstructor
