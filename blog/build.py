import hashlib
import json
import re
import subprocess
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
BLOG = ROOT / "blog"


class ArticleParser(HTMLParser):
    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.offsets = [0]
        for line in source.splitlines(keepends=True):
            self.offsets.append(self.offsets[-1] + len(line))
        self.tags = []
        self.head_end = None
        self.has_main = False
        self.has_heading = False
        self.feed(source)

    def source_offset(self):
        line, column = self.getpos()
        return self.offsets[line - 1] + column

    def handle_starttag(self, tag, attrs):
        self.has_main |= tag == "main"
        self.has_heading |= tag == "h1"
        self.tags.append((tag, dict(attrs), self.source_offset(), len(self.get_starttag_text())))

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)

    def handle_endtag(self, tag):
        if tag == "head":
            self.head_end = self.source_offset()


def wire_html(source, post, css_version, script_version):
    parser = ArticleParser(source)
    if parser.head_end is None:
        raise ValueError("Article must have a closing head tag")
    if post and not (parser.has_main and parser.has_heading):
        raise ValueError("Article must have a main element and an h1 heading")
    prefix = "../" if post else "blog/"
    required = {
        "style": f'<link rel="stylesheet" href="{prefix}style.css?v={css_version}">',
    }
    if post:
        required["script"] = f'<script defer src="{prefix}engagement.js?v={script_version}">'
        required["post"] = f'<meta name="blog-post" content="{escape(post, quote=True)}">'
    found = set()
    edits = []
    for tag, attrs, start, length in parser.tags:
        key = None
        if tag == "link" and (attrs.get("href") or "").split("?")[0] == f"{prefix}style.css":
            key = "style"
        elif post and tag == "script" and (attrs.get("src") or "").split("?")[0] == f"{prefix}engagement.js":
            key = "script"
        elif post and tag == "meta" and attrs.get("name") == "blog-post":
            key = "post"
        if key:
            edits.append((start, start + length, required[key]))
            found.add(key)
    additions = []
    for key, markup in required.items():
        if key not in found:
            additions.append(markup + ("</script>" if key == "script" else ""))
    if additions:
        edits.append((parser.head_end, parser.head_end, "\n".join(additions) + "\n"))
    for start, end, replacement in sorted(edits, reverse=True):
        source = source[:start] + replacement + source[end:]
    return source


def render_markdown(source):
    ast = json.loads(subprocess.check_output(["pandoc", str(source), "--to=json"]))
    heading = next((block for block in ast["blocks"] if block["t"] == "Header" and block["c"][0] == 1), None)
    if heading is None:
        raise ValueError(f"{source}: Markdown post needs a top-level heading")
    title_ast = {**ast, "meta": {}, "blocks": [heading]}
    title = subprocess.check_output(
        ["pandoc", "--from=json", "--to=plain"],
        input=json.dumps(title_ast).encode(),
    ).decode().strip()
    subprocess.run([
        "pandoc", str(source), "--from=markdown", "--to=html5", "--standalone",
        "--katex=https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/",
        "--template", str(BLOG / "article.html"),
        "--metadata", f"title={title}", "--metadata", f"post={source.parent.name}",
        "--output", str(source.with_suffix(".html")),
    ], check=True)


def main():
    for source in sorted(BLOG.glob("*/index.md")):
        render_markdown(source)
    subprocess.run([
        sys.executable, "-W", "ignore::SyntaxWarning", str(ROOT / "jemdoc"),
        "-c", "mysite.conf", "blog.jemdoc",
    ], cwd=ROOT, check=True)
    css_version = hashlib.sha256((BLOG / "style.css").read_bytes()).hexdigest()[:12]
    script_version = hashlib.sha256((BLOG / "engagement.js").read_bytes()).hexdigest()[:12]
    articles = sorted(BLOG.glob("*/index.html"))
    for article in [*articles, ROOT / "blog.html"]:
        post = article.parent.name if article.parent != ROOT else None
        if post and not re.fullmatch(r"[a-z0-9-]+", post):
            raise ValueError(f"Invalid post slug: {post}")
        source = article.read_text(encoding="utf-8")
        output = wire_html(source, post, css_version, script_version)
        if output != source:
            article.write_text(output, encoding="utf-8")
    print(f"Built blog index and enabled views/comments on {len(articles)} posts")


if __name__ == "__main__":
    main()