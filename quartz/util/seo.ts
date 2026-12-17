// Structured data (schema.org JSON-LD) for search engines and AI answer engines.
// One Person entity (Mirza) is referenced from every page by @id, so Google can tie
// the site, the about page, posts and notes to the same person.
import { QuartzPluginData } from "../plugins/vfile"

const SITE = "https://notes.mirzahiday.at"
export const PERSON_ID = `${SITE}/about#person`

export const PERSON = {
  "@type": "Person",
  "@id": PERSON_ID,
  name: "Mirza Hidayat",
  alternateName: ["miru", "xenonial"],
  url: `${SITE}/about`,
  email: "mailto:me@mirzahiday.at",
  jobTitle: "Technical Lead, IoTWatt",
  worksFor: {
    "@type": "Organization",
    name: "Saturn Pyro Sdn. Bhd.",
    brand: { "@type": "Brand", name: "IoTWatt", url: "https://iotwatt.io" },
  },
  alumniOf: {
    "@type": "CollegeOrUniversity",
    name: "University of Nottingham Malaysia",
  },
  affiliation: {
    "@type": "CollegeOrUniversity",
    name: "Institut Teknologi Bandung (ITB)",
    description: "Magister Fisika (Master of Physics) student",
  },
  knowsAbout: [
    "Energy management systems",
    "IoT energy monitoring",
    "Software engineering leadership",
    "AI agents for software engineering",
    "Quantum computing",
    "Quantum machine learning",
    "Photonic quantum computing",
    "Thin-film deposition",
    "Electronic materials",
    "Specialty coffee",
  ],
  sameAs: ["https://github.com/ybmirz"],
  subjectOf: { "@type": "SoftwareSourceCode", name: "The Learning Space (public)", codeRepository: "https://github.com/ybmirz/learning-space-public" },
}

const toIso = (d: unknown): string | undefined =>
  d instanceof Date && !isNaN(d.getTime()) ? d.toISOString() : undefined

export function buildJsonLd(
  fileData: QuartzPluginData,
  canonicalUrl: string,
  title: string,
  description: string,
  siteName: string,
): string | null {
  const slug = (fileData.slug ?? "") as string
  if (slug === "404") return null
  const fm = (fileData.frontmatter ?? {}) as Record<string, any>
  const website = {
    "@type": "WebSite",
    "@id": `${SITE}/#website`,
    url: `${SITE}/`,
    name: siteName,
    author: { "@id": PERSON_ID },
    publisher: { "@id": PERSON_ID },
    inLanguage: ["en", "id"],
  }

  let graph: object[]
  if (slug === "index") {
    graph = [website, PERSON]
  } else if (slug === "about") {
    graph = [
      { "@type": "ProfilePage", "@id": canonicalUrl, url: canonicalUrl, name: title, mainEntity: { "@id": PERSON_ID }, isPartOf: { "@id": `${SITE}/#website` } },
      PERSON,
    ]
  } else if (slug.endsWith("/index") || slug.toLowerCase().startsWith("tags/")) {
    graph = [{ "@type": "CollectionPage", "@id": canonicalUrl, url: canonicalUrl, name: title, description, isPartOf: { "@id": `${SITE}/#website` } }]
  } else {
    // Class-work articles carry their own authors (name + NIM); everything else is Mirza's.
    const authors =
      Array.isArray(fm.authors) && fm.authors.length > 0
        ? fm.authors.map((a: any) => ({ "@type": "Person", name: String(a?.name ?? a) }))
        : [{ "@id": PERSON_ID }]
    graph = [
      {
        "@type": slug.toLowerCase().startsWith("writing/") ? "BlogPosting" : "Article",
        "@id": canonicalUrl,
        url: canonicalUrl,
        mainEntityOfPage: canonicalUrl,
        headline: (fm.title ?? title).toString().slice(0, 110),
        description,
        author: authors,
        publisher: { "@id": PERSON_ID },
        datePublished: toIso(fileData.dates?.created),
        dateModified: toIso(fileData.dates?.modified),
        inLanguage: fm.lang ?? undefined,
        keywords: Array.isArray(fm.tags) ? fm.tags.join(", ") : undefined,
        isPartOf: { "@id": `${SITE}/#website` },
      },
    ]
  }
  const json = JSON.stringify({ "@context": "https://schema.org", "@graph": graph })
  // keep "</script>" or "<!--" inside strings from ending the tag
  return json.replace(/</g, "\\u003c")
}
