(() => {
  "use strict";

  const pathPost = location.pathname.match(/\/blog\/([a-z0-9-]+)\/(?:index\.html)?$/)?.[1];
  const post = document.querySelector('meta[name="blog-post"]')?.content || pathPost;
  const heading = document.querySelector("h1");
  const main = document.querySelector("main");
  if (!post || !/^[a-z0-9-]+$/.test(post) || !heading || !main || document.querySelector(".blog-views")) return;

  const repository = "LeiShi-rocks/LeiShi-rocks.github.io";
  const hostname = "leishi-rocks.github.io";
  const pathname = `/blog/${post}/index.html`;
  const published = location.protocol === "https:" && location.hostname === hostname;
  const articleURL = `https://${hostname}${pathname}`;
  const issueTerm = `/blog/${post}/`;

  const views = document.createElement("p");
  views.className = "blog-views";
  views.setAttribute("aria-live", "polite");
  views.append("Views: ");
  const count = document.createElement("span");
  count.id = "busuanzi_value_page_pv";
  count.textContent = published ? "Loading..." : "Unavailable in preview";
  views.append(count);
  heading.insertAdjacentElement("afterend", views);

  const comments = document.createElement("section");
  comments.className = "blog-comments";
  comments.id = "comments";
  comments.setAttribute("aria-labelledby", "comments-heading");
  const commentsHeading = document.createElement("h2");
  commentsHeading.id = "comments-heading";
  commentsHeading.textContent = "Comments";
  const status = document.createElement("p");
  status.className = "blog-comments-status";
  status.setAttribute("role", "status");
  status.textContent = published ? "Loading comments..." : "Comments are available on the published article.";
  const fallback = document.createElement("a");
  fallback.href = published
    ? `https://github.com/${repository}/issues?q=${encodeURIComponent(`is:issue "${issueTerm}"`)}`
    : `${articleURL}#comments`;
  fallback.textContent = published ? "Discussion on GitHub" : "View comments";
  const thread = document.createElement("div");
  thread.className = "blog-comment-thread";
  comments.append(commentsHeading, status, fallback, thread);
  main.insertAdjacentElement("afterend", comments);

  const navigation = document.querySelector(".blog-nav-links");
  if (navigation) {
    const commentsLink = document.createElement("a");
    commentsLink.href = "#comments";
    commentsLink.textContent = "Comments";
    navigation.append(commentsLink);
  }

  if (!published) return;
  if (location.pathname === `/blog/${post}/`) {
    history.replaceState(null, "", `${pathname}${location.search}${location.hash}`);
  }

  const counterObserver = new MutationObserver(() => {
    if (/^\d+$/.test(count.textContent.trim())) {
      clearTimeout(counterTimeout);
      counterObserver.disconnect();
    }
  });
  counterObserver.observe(count, { childList: true, characterData: true, subtree: true });
  const counterUnavailable = () => {
    counterObserver.disconnect();
    clearTimeout(counterTimeout);
    count.textContent = "Unavailable";
  };
  const counterTimeout = setTimeout(counterUnavailable, 12000);
  const counterScript = document.createElement("script");
  counterScript.src = "https://busuanzi.ibruce.info/busuanzi/2.3/busuanzi.pure.mini.js";
  counterScript.async = true;
  counterScript.onerror = counterUnavailable;
  document.head.append(counterScript);

  const commentObserver = new MutationObserver(() => {
    if (thread.querySelector("iframe")) {
      clearTimeout(commentTimeout);
      commentObserver.disconnect();
      status.remove();
    }
  });
  commentObserver.observe(thread, { childList: true, subtree: true });
  const commentsUnavailable = () => {
    commentObserver.disconnect();
    clearTimeout(commentTimeout);
    status.textContent = "Comments could not be loaded.";
  };
  const commentTimeout = setTimeout(commentsUnavailable, 12000);
  const commentScript = document.createElement("script");
  commentScript.src = "https://utteranc.es/client.js";
  commentScript.setAttribute("repo", repository);
  commentScript.setAttribute("issue-term", issueTerm);
  commentScript.setAttribute("theme", "github-light");
  commentScript.crossOrigin = "anonymous";
  commentScript.async = true;
  commentScript.onerror = commentsUnavailable;
  thread.append(commentScript);
})();