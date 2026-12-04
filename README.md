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

To add a post, create `blog/<slug>/index.md` or `blog/<slug>/index.html` and add
an article entry to [blog.jemdoc](blog.jemdoc). HTML posts should have a `main`
element and an `h1` heading; reuse the navigation from
[blog/gauger/index.html](blog/gauger/index.html). Then run the shared build:

```sh
python3 blog/build.py
```

The build renders Markdown posts and automatically adds the shared stylesheet,
view counts, comment section, and post identifier to **every** article, including
new HTML posts. Asset URLs include content hashes so shared updates do not keep
using stale browser caches. If another tool generates an article, run this build
after that tool and before publishing. Regression tests are available with
`python3 -m unittest discover -s blog -p test_build.py`.

When changing [MENU](MENU), regenerate the root jemdoc pages so the published
navigation stays in sync:

```sh
python3 jemdoc -c mysite.conf *.jemdoc
python3 blog/build.py
```

Commit both the jemdoc source and generated HTML. No server is needed to preview
the blog: open [blog.html](blog.html) in a browser.

### Markdown Posts

[blog/bacon/index.md](blog/bacon/index.md) is the source for BACON. Build it with
[Pandoc](https://pandoc.org/) and the shared [blog/article.html](blog/article.html)
template, which includes navigation, counts, comments, and math support:

```sh
python3 blog/build.py
```

The build takes each Markdown post's title from its first top-level heading and
its identifier from the folder name. Keep the folder slug stable: it identifies
the article's comment thread. Python uses only standard-library dependencies;
Markdown rendering requires Pandoc.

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
