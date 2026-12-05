// Shared helpers for the FI5131 interactive lab pages.
// Each lab page is a static HTML file shown inside an <iframe> on a Quartz page (same origin).
// - copies the site's theme colours (Oxocarbon CSS variables) from the parent page and follows
//   the light/dark toggle;
// - sizes its own <iframe> to the content height, so there is no inner scrollbar;
// - small canvas and slider helpers.
;(function () {
  const VARS = ["light", "lightgray", "gray", "darkgray", "dark", "secondary", "tertiary", "highlight"]
  const FALLBACK = {
    light: ["#ffffff", "#161616"], lightgray: ["#e0e0e0", "#262626"], gray: ["#8d8d8d", "#525252"],
    darkgray: ["#393939", "#dde1e6"], dark: ["#161616", "#f2f4f8"], secondary: ["#0f62fe", "#78a9ff"],
    tertiary: ["#ee5396", "#3ddbd9"], highlight: ["rgba(15,98,254,0.08)", "rgba(120,169,255,0.12)"],
  }
  const listeners = []
  let parentRoot = null
  try { parentRoot = window.parent !== window ? window.parent.document.documentElement : null } catch (e) {}

  function isDark() {
    const t = parentRoot && parentRoot.getAttribute("saved-theme")
    if (t) return t === "dark"
    return window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches
  }

  function applyTheme() {
    const dark = isDark()
    const cs = parentRoot ? getComputedStyle(parentRoot) : null
    const root = document.documentElement
    for (const v of VARS) {
      const val = (cs && cs.getPropertyValue("--" + v).trim()) || FALLBACK[v][dark ? 1 : 0]
      root.style.setProperty("--" + v, val)
    }
    root.dataset.theme = dark ? "dark" : "light"
    listeners.forEach((f) => f())
  }

  // Height of the content itself (not documentElement.scrollHeight, which is never smaller than
  // the iframe and would make the frame grow on every resize).
  let lastH = 0
  function fitFrame() {
    try {
      const fe = window.frameElement
      if (!fe) return
      const b = document.body
      const h = Math.ceil(b.getBoundingClientRect().height + parseFloat(getComputedStyle(b).marginTop) + parseFloat(getComputedStyle(b).marginBottom))
      if (Math.abs(h - lastH) > 1) { lastH = h; fe.style.height = h + "px" }
    } catch (e) {}
  }

  window.Lab = {
    color: (name) => getComputedStyle(document.documentElement).getPropertyValue("--" + name).trim(),
    onTheme: (f) => listeners.push(f),
    isDark,
    // canvas sized to its CSS width, sharp on HiDPI; returns the 2D context in CSS pixels
    canvas(el, cssHeight) {
      const dpr = window.devicePixelRatio || 1
      const w = el.clientWidth
      el.style.height = cssHeight + "px"
      el.width = Math.round(w * dpr)
      el.height = Math.round(cssHeight * dpr)
      const ctx = el.getContext("2d")
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0)
      return { ctx, w, h: cssHeight }
    },
    // <input type=range> + an <output> next to it; calls f(value) now and on every change
    slider(id, f, fmt) {
      const el = document.getElementById(id)
      const out = document.querySelector(`output[for="${id}"]`)
      const run = () => {
        const v = parseFloat(el.value)
        if (out) out.textContent = fmt ? fmt(v) : v
        f(v)
      }
      el.addEventListener("input", run)
      run()
      return el
    },
    fmt: (x, d = 2) => x.toLocaleString("id-ID", { maximumFractionDigits: d, minimumFractionDigits: d }),
    fitFrame,
  }

  if (parentRoot) {
    new MutationObserver(applyTheme).observe(parentRoot, { attributes: true, attributeFilter: ["saved-theme"] })
  } else if (window.matchMedia) {
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", applyTheme)
  }
  applyTheme()
  window.addEventListener("load", fitFrame)
  window.addEventListener("resize", () => { listeners.forEach((f) => f()); fitFrame() })
  if (window.ResizeObserver) new ResizeObserver(fitFrame).observe(document.body)
})()
