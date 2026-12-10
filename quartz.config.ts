import { QuartzConfig } from "./quartz/cfg"
import * as Plugin from "./quartz/plugins"

/**
 * Quartz 4.0 Configuration
 *
 * See https://quartz.jzhao.xyz/configuration for more information.
 */
const config: QuartzConfig = {
  configuration: {
    pageTitle: "📖 miru's notes",
    pageTitleSuffix: " · Mirza Hidayat",
    enableSPA: true,
    enablePopovers: true,
    analytics: {
      provider: "plausible",
      host: "https://anal.mirzahiday.at",
    },
    locale: "en-US",
    baseUrl: "notes.mirzahiday.at",
    ignorePatterns: ["private", "templates", "**/Templates", "**/Template, *", ".obsidian"],
    defaultDateType: "created",
    generateSocialImages: false,
    theme: {
      fontOrigin: "googleFonts",
      cdnCaching: true,
      typography: {
        header: "IBM Plex Sans",
        body: "IBM Plex Sans",
        code: "IBM Plex Mono",
      },
      colors: {
        lightMode: {
          light: "#ffffff",
          lightgray: "#e0e0e0",
          gray: "#8d8d8d",
          darkgray: "#393939", // body text, 11.6:1
          dark: "#161616",
          secondary: "#0f62fe", // links, 5.0:1
          tertiary: "#ee5396",
          highlight: "rgba(15, 98, 254, 0.08)",
          textHighlight: "#ff7eb655",
        },
        darkMode: {
          light: "#161616",
          lightgray: "#262626",
          gray: "#525252",
          darkgray: "#dde1e6",
          dark: "#f2f4f8",
          secondary: "#78a9ff",
          tertiary: "#3ddbd9",
          highlight: "rgba(120, 169, 255, 0.12)",
          textHighlight: "#ee539655",
        },
      },
    },
  },
  plugins: {
    transformers: [
      Plugin.FrontMatter(),
      Plugin.CreatedModifiedDate({
        priority: ["frontmatter", "filesystem"],
      }),
      Plugin.SyntaxHighlighting({
        theme: {
          light: "github-light",
          dark: "github-dark",
        },
        keepBackground: false,
      }),
      // mermaid: false — Quartz 4.4 inlines the ~2.4 MB Mermaid bundle into every page when
      // enabled, and no note uses a mermaid diagram. Re-enable only if one is added.
      Plugin.ObsidianFlavoredMarkdown({ enableInHtmlEmbed: false, mermaid: false }),
      Plugin.GitHubFlavoredMarkdown(),
      Plugin.TableOfContents(),
      Plugin.CrawlLinks({ markdownLinkResolution: "shortest" }),
      Plugin.Description(),
      Plugin.Latex({ renderEngine: "katex" }),
    ],
    filters: [Plugin.RemoveDrafts(), Plugin.ExplicitPublish()],
    emitters: [
      Plugin.AliasRedirects(),
      Plugin.ComponentResources(),
      Plugin.ContentPage(),
      Plugin.FolderPage(),
      Plugin.TagPage(),
      Plugin.ContentIndex({
        enableSiteMap: true,
        enableRSS: true,
      }),
      Plugin.Assets(),
      Plugin.Static(),
      Plugin.NotFoundPage(),
    ],
  },
}

export default config
