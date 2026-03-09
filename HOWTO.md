# How to Write Posts

This guide covers how to write and preview blog posts for this Astro-based static site.

## Building and Previewing

### Development Mode (Recommended)

For writing and editing with live reload:

```bash
npm run dev
```

This starts a development server (usually on `http://localhost:3000`) where changes are reflected instantly as you edit.

### Production Build Preview

To test exactly what will be deployed:

```bash
npm run build
npm run preview
```

The `build` command generates the static HTML, and `preview` serves it locally so you can verify the final output before pushing.

---

## Frontmatter (Required Header)

Every blog post must start with YAML frontmatter that contains the post metadata:

```yaml
---
title: Your Post Title Here
date: 2026-03-09
categories:
  - tag1
  - tag2
---
```

**Required fields:**
- `title` - The post title (string)
- `date` - Publication date in `YYYY-MM-DD` format

**Optional fields:**
- `categories` - Array of category/tag labels

**Important:** The frontmatter must be the very first thing in the file, delimited by `---` on lines before and after.

---

## Markdown Syntax

This site uses a rich set of markdown plugins. All syntax features are documented below.

## Basic Markdown

All standard markdown syntax is supported (text formatting, links headings, etc.), including Horizontal Rules:

```markdown
---
```

---

## GitHub Flavored Markdown

The site supports all [GitHub Flavored Markdown](https://github.github.com/gfm/) (GFM) features.

### Tables

```markdown
| Column 1 | Column 2 | Column 3 |
|----------|----------|----------|
| A        | B        | C        |
| D        | E        | F        |
```

Renders as:

| Column 1 | Column 2 | Column 3 |
|----------|----------|----------|
| A        | B        | C        |
| D        | E        | F        |

You can control alignment:

```markdown
| Left | Center | Right |
|:-----|:------:|------:|
| L    |   C    |     R |
```

### Task Lists

```markdown
- [x] Completed task
- [ ] Incomplete task
- [x] Another completed task
```

### Autolinks

Bare URLs and email addresses are automatically converted to links:

```markdown
Visit https://example.com
Email me at user@example.com
```

---

## Footnotes

Footnotes use the GFM footnote syntax. They're especially useful for citations, additional context, and asides that shouldn't interrupt the main text.

### Basic Footnote Syntax

```markdown
This is some text with a footnote[^1].

Another sentence with a different footnote[^note].

[^1]: This is the footnote content.
[^note]: Footnotes can be referenced by name too.
```

### Footnote Features

- **Multiple references to same footnote**: You can reference the same footnote multiple times:
  ```markdown
  First mention[^1] and second mention[^1] of the same footnote.

  [^1]: Content shared between references.
  ```

- **Multi-paragraph footnotes**: Use indentation for multiple paragraphs:
  ```markdown
  See the note[^1].

  [^1]: First paragraph of the footnote.

      Second paragraph, indented with 4 spaces.

      Third paragraph also indented.
  ```

- **Footnotes with markdown**: Footnote content supports most markdown:
  ```markdown
  See the reference[^1].

  [^1]: This footnote includes **bold**, *italic*, and even [links](https://example.com).
  ```

- **Footnote numbering**: Footnotes are automatically numbered in the order they appear in the text, regardless of the order they're defined.

### Footnote Example

Here's a complete example:

```markdown
The sky appears blue due to Rayleigh scattering[^physics], a phenomenon first
explained scientifically in the 19th century[^history]. This has important
applications in optics[^physics].

[^physics]: Rayleigh scattering is inversely proportional to the fourth power
    of wavelength, which is why shorter wavelengths (blue) scatter more than
    longer wavelengths (red).

[^history]: While the phenomenon was observed and described much earlier,
    the mathematical explanation came through the work of physicists like
    Rayleigh and other scientists of that era.
```

### Footnote Best Practices

- Use descriptive reference names for clarity: `[^page_reference]` is better than `[^1]` when defining them explicitly
- Put footnote definitions at the end of your document for readability
- Keep footnotes concise; if content is critical, consider moving it to the main text
- Use footnotes for citations, asides, and supplementary information

---

## Mathematics

The site uses [KaTeX](https://katex.org/) for rendering mathematical expressions. Both LaTeX math and inline math are supported.

### Inline Math

Wrap math expressions with `$...$` or `\(...\)`:

```markdown
The quadratic formula is $x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}$.

Or using backslash notation: \(e = mc^2\).

Custom delimiter: [%\sin(\theta)%]
```

### Display Math

Display math uses `$$...$$`, `\[...\]`, or custom delimiters:

```markdown
$$
\int_0^\infty e^{-x^2} dx = \frac{\sqrt{\pi}}{2}
$$

Or:

\[
\begin{align}
a^2 + b^2 &= c^2 \\
x^2 + y^2 &= r^2
\end{align}
\]

Custom bracket delimiter:

[%
\sum_{i=1}^{n} i = \frac{n(n+1)}{2}
%]
```

### Supported Delimiters

- `$...$` - inline
- `$$...$$` - display
- `\(...\)` - inline
- `\[...\]` - display
- `[%...%]` - custom display (may be used in context where `$$` conflicts)

### KaTeX Limitations

Not all LaTeX commands are supported by KaTeX. Common limitations:

- **Macros**: User-defined macros via `\newcommand` are not supported by default
- **Complex drawing**: TikZ and similar packages are not available
- **Some AMS features**: Some advanced AMS environments may not be supported

For a complete list of supported functions, see the [KaTeX documentation](https://katex.org/docs/supported.html).

---

## Code Blocks

Code blocks use triple backticks with optional language specification for syntax highlighting.

### Basic Code Block

````markdown
```
Plain text code
```
````

### Language-Specific Syntax Highlighting

````markdown
```python
def hello_world():
    print("Hello, World!")
```

```javascript
function helloWorld() {
    console.log("Hello, World!");
}
```

```bash
#!/bin/bash
echo "Hello, World!"
```
````

### Supported Languages

Syntax highlighting is provided by [Shiki](https://shiki.matsu.io/) with the `github-dark` theme. Most common programming languages are supported, including:

- Python, JavaScript, TypeScript, Java, C++, C#, Go, Rust, Ruby, PHP, etc.
- Markup: HTML, CSS, SCSS, XML, JSON, YAML, TOML, etc.
- Shell: bash, sh, zsh, fish, etc.
- And many more

### Code Block Features

**Inline code**: Use backticks for inline code: `` `variable_name` ``

**Python code with output**: The site's custom styling highlights Python code blocks, especially when paired with plaintext output blocks.

**Jupyter notebook-style cells**: Code blocks wrapped in `<div class="codecell">` are styled similarly to notebook cells.

---

## Images and Figures

### Basic Images

```markdown
![Alt text](./path/to/image.png)
```

### Images with Captions

The site automatically wraps images in `<figure>` and `<figcaption>` elements:

```markdown
![A beautiful sunset over the ocean](./sunset.png)
*This is the caption shown below the image*
```

The system looks for paragraphs immediately following images and converts them to `<figcaption>` elements.

### Image Best Practices

- Always include descriptive alt text for accessibility
- Use relative paths: `./image.png` for images in the blog folder
- Store images in the `/images/` directory, organized by post date
- Use common formats: PNG (lossless), JPEG (photographs), WebP (modern)

---

## HTML

Raw HTML is allowed in markdown and will be passed through to the output:

```markdown
This is markdown with <span style="color: red;">raw HTML</span>.

<div class="custom-class">
  <p>HTML blocks work too</p>
</div>
```

### Microdata and Schema.org

Blog posts include [schema.org](https://schema.org/) metadata for better SEO and content discovery:

```html
<article class="h-entry" itemscope itemtype="https://schema.org/BlogPosting">
  <h1 itemprop="headline">Post Title</h1>
  <time itemprop="datePublished" datetime="2026-03-09">March 9, 2026</time>
  <div itemprop="articleBody">
    <!-- Post content -->
  </div>
</article>
```

---

## Additional Resources

- [Astro Markdown Guide](https://docs.astro.build/en/guides/markdown-content/)
- [GitHub Flavored Markdown](https://github.github.com/gfm/)
- [KaTeX Documentation](https://katex.org/docs/supported.html)
- [CommonMark Reference](https://spec.commonmark.org/)
