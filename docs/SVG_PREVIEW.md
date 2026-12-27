# SVG previews in chat code blocks

When a model answer contains a fenced Markdown code block labelled `svg`, the chat shows a
rendered SVG preview and the original source in the same message. The source is syntax
highlighted and has a copy button; the preview can be collapsed and expanded. Ordinary code
blocks (Python, C, JavaScript, HTML and the rest) are unchanged.

```svg
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 300 150">
  <rect width="300" height="150" rx="15" fill="#2563eb"/>
  <circle cx="150" cy="75" r="40" fill="#facc15"/>
</svg>
```

## Behaviour

- **Detection**: fenced blocks whose info string is `svg` (case-insensitive) use the SVG
  renderer. The closing fence is optional while a reply streams: an unfinished block shows the
  "Invalid SVG" notice, then the preview appears as soon as the root `</svg>` arrives.
- **Multiple blocks**: each `svg` block in one answer gets its own preview, highlighted source
  and copy button.
- **Source**: the code shown and copied is the exact block content (no rewriting), highlighted
  by a small built-in XML tokenizer (tags, attributes, values, comments).
- **Preview**: the sanitized SVG is rendered in an `<img>` through a
  `data:image/svg+xml` URL, not injected into the page DOM. An SVG loaded as an image cannot run
  scripts or load external resources, which isolates the preview in addition to sanitization.
  The canvas is responsive (`max-width:100%`, `object-fit:contain`), uses the page's theme
  tokens around a white tile, and the **Expand**/**Shrink** button removes the height cap.
- **Invalid SVG**: malformed XML, a non-`svg` root, a second root or unclosed elements show
  "Invalid SVG: ..." in place of the preview. The source and copy button still work.
- **Themes**: the preview frame, header and canvas use the existing light and dark CSS
  variables (`--surface`, `--surface-2`, `--line`, `--ink-muted`); the code block keeps the
  existing `--code-bg` palette in both themes.

## Sanitization

SVG content is untrusted. Before a preview is built, `svgSanitize()` (in `ui/index.html`,
between the `svg preview core` markers) parses the XML and rebuilds it from an allowlist:

- **Elements**: only standard drawing elements are kept (`svg`, `g`, `defs`, `symbol`, `use`,
  `switch`, `view`, `title`, `desc`, `path`, `rect`, `circle`, `ellipse`, `line`, `polyline`,
  `polygon`, `text`, `tspan`, `textPath`, gradients, stops, `pattern`, `clipPath`, `mask`,
  `filter` and filter primitives, `marker`). Everything else is dropped with its subtree,
  including `script`, `foreignObject`, `style`, `a`, `image`, `iframe`, `object`, `embed`,
  SMIL animation (`animate`, `animateTransform`, `set`), and `feImage`.
- **Attributes**: only allowlisted presentation and geometry attributes are kept. Every `on*`
  event handler is removed. Unknown attributes are removed.
- **External references**: `href` and `xlink:href` must be local fragments (`#id`). `url(...)`
  in presentation attributes or `style` is accepted only as a local fragment (`url(#id)`).
  `javascript:`, `vbscript:`, `data:`, `expression(`, `@import`, `behavior` and any
  `http(s)`/`ftp`/`file` URL are rejected. `xmlns` and `xmlns:xlink` are fixed to the official
  W3C namespace values when present.
- **Style attribute**: only safe SVG presentation properties are kept; CSS escapes, markup and
  unsafe values drop the whole attribute.
- **Limits**: 256 KiB source, 5000 nodes, 64 levels of nesting. `<!DOCTYPE` and `<!ENTITY` are
  refused before parsing.
- **Reporting**: when anything is removed, the preview header says so.

## Tests

`c/tests/test_ui_svg.py` extracts the pure SVG functions and `md()` from `ui/index.html` and
runs them with Node (skipped if Node is absent). It covers valid SVG with paths, circles,
rectangles, text, gradients, transforms and `viewBox`; malformed SVG; malicious SVG (scripts,
event handlers, `foreignObject`, external references, CSS attacks, animations, `data:` URLs);
multiple blocks; streaming/partial blocks; exact source preservation and highlighting; copy
button markup; ordinary code blocks; and theme-aware CSS.

```bash
cd c && python3 -m unittest discover -s tests -p 'test_ui_svg.py' -v
```

`c/tests/test_ui_svg_browser.py` is an optional Playwright test (skipped unless
`COLI_TEST_BROWSER=1`). It serves a fixed streamed answer from a fake gateway and checks the
rendered previews, invalid and malicious blocks, ordinary code blocks, copy, expand/collapse,
light/dark theme switching and reload persistence:

```bash
cd c && COLI_TEST_BROWSER=1 python3 -m unittest discover -s tests -p 'test_ui_svg_browser.py' -v
```
