# LeiShi-rocks.github.io
A repository for my git pages

GitHub Pages publishes the generated HTML directly. Keep [.nojekyll](.nojekyll)
in the repository root: Markdown sources and LaTeX expressions must not be
processed by Jekyll's Liquid renderer.

## Blog

The blog index is authored in [blog.jemdoc](blog.jemdoc) and published as
[blog.html](blog.html). Articles live in `blog/<slug>/index.html`, with their
figures and data alongside them. The shared [blog/style.css](blog/style.css)
styles the index and article navigation; individual posts can retain their own
reading layout and interactive figures.

To add a post, create its folder, include `../style.css`, and reuse the navigation
from [blog/gauger/index.html](blog/gauger/index.html). Include `../engagement.js`
with `defer` and a `<meta name="blog-post" content="your-slug">` tag to enable
view counts and comments. Add an article entry to
[blog.jemdoc](blog.jemdoc), then rebuild from the repository root:

```sh
python3 jemdoc -c mysite.conf blog.jemdoc
```

When changing [MENU](MENU), regenerate the root jemdoc pages so the published
navigation stays in sync:

```sh
python3 jemdoc -c mysite.conf *.jemdoc
```

Commit both the jemdoc source and generated HTML. No server is needed to preview
the blog: open [blog.html](blog.html) in a browser.

### Markdown Posts

[blog/bacon/index.md](blog/bacon/index.md) is the source for BACON. Build it with
[Pandoc](https://pandoc.org/) and the shared [blog/article.html](blog/article.html)
template, which includes navigation, counts, comments, and math support:

```sh
pandoc blog/bacon/index.md --from markdown --to html5 --standalone \
	--katex=https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/ \
	--template blog/article.html \
	--metadata title="Don't Average Your AI Judges - Calibrate Them" \
	--metadata post=bacon --output blog/bacon/index.html
python3 jemdoc -c mysite.conf blog.jemdoc
```

For another Markdown post, replace the paths, title, and `post` slug. Keep the
post slug stable: it identifies the article's comment thread.

### Views and Comments

[blog/engagement.js](blog/engagement.js) enables both features on the published
`https://leishi-rocks.github.io` site only. Local previews and other hosts do not
increment counters or load comment widgets.

- Views use [Busuanzi](https://busuanzi.ibruce.info/)'s public per-page counter.
	These are approximate page loads, not unique readers: refreshes and bots can
	count, and blocked requests can undercount. There is no historical backfill.
	Directory URLs normalize to `index.html` before counting, so both forms share
	one counter. The service receives the article URL and ordinary request data
	such as IP address. No account, API secret, or local tracking cookie is added
	by this site's integration. Service failures display `Unavailable`.
- Comments use [Utterances](https://utteranc.es/), backed by public GitHub issues
	in `LeiShi-rocks/LeiShi-rocks.github.io`. Install the
	[Utterances GitHub app](https://github.com/apps/utterances/installations/new)
	on this repository and keep Issues enabled. Readers sign in with GitHub;
	you can reply in the embedded widget or the corresponding GitHub issue, using
	mentions to address a particular reader. Comments are public and support
	Markdown. GitHub issue subscriptions provide reply notifications.
- Each post uses a stable issue term, such as `/blog/bacon/`. The app creates
	its issue on the first comment. A GitHub discussion link remains available
	when the widget is blocked. Moderate comments through GitHub issues.

Do not put GitHub tokens or private counter keys into client-side scripts.
