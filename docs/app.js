// Leaderboard page. All user-supplied text is inserted with textContent (never innerHTML).
(function () {
  "use strict";

  // owner/repo: derived from <owner>.github.io/<repo>/, with a fallback for local previews.
  const FALLBACK_REPO = "Magnus-Harder/test-task";
  const BRANCH = "main";
  const NOMINAL_COVERAGE = 0.9;

  function repoSlug() {
    const host = location.hostname;
    if (host.endsWith(".github.io")) {
      const owner = host.split(".")[0];
      const repo = location.pathname.split("/").filter(Boolean)[0];
      if (repo) return owner + "/" + repo;
    }
    return FALLBACK_REPO;
  }

  const REPO = repoSlug();
  const repoUrl = "https://github.com/" + REPO;
  const rawUrl = (path) => "https://raw.githubusercontent.com/" + REPO + "/" + BRANCH + "/" + path;
  const submitUrl =
    repoUrl + "/issues/new?template=submission.yml&title=" + encodeURIComponent("[Submission] ");

  document.getElementById("submit-link").href = submitUrl;
  document.getElementById("submit-link-2").href = submitUrl;
  document.getElementById("train-link").href = rawUrl("simulation/train.csv");
  document.getElementById("public-link").href = rawUrl("simulation/test_public.csv");
  document.getElementById("repo-link").href = repoUrl + "#readme";

  const FORMAT = {
    mis: (v) => v.toFixed(3),
    coverage: (v) => v.toFixed(3),
    width: (v) => v.toFixed(2),
    gmfe: (v) => v.toFixed(3),
    cross_entropy: (v) => v.toFixed(3),
  };
  const METRIC_KEYS = Object.keys(FORMAT);

  let entries = [];
  let sort = { key: "mis", asc: true };

  function el(tag, cls, text) {
    const node = document.createElement(tag);
    if (cls) node.className = cls;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function coverageClass(c) {
    const d = Math.abs(c - NOMINAL_COVERAGE);
    return d <= 0.02 ? "cov-good" : d <= 0.05 ? "cov-warn" : "cov-bad";
  }

  function sortValue(e, key) {
    if (key === "rank") return e.rank;
    if (key === "name") return e.name.toLowerCase();
    if (key === "submitted") return e.submitted;
    if (key === "coverage") return Math.abs(e.metrics.coverage - NOMINAL_COVERAGE);
    const v = e.metrics[key];
    return v === null || v === undefined ? Infinity : v;
  }

  function render() {
    const tbody = document.querySelector("#board tbody");
    tbody.replaceChildren();
    if (!entries.length) {
      const tr = el("tr");
      const td = el("td", "empty", "No submissions yet — be the first!");
      td.colSpan = 8;
      tr.appendChild(td);
      tbody.appendChild(tr);
      return;
    }
    const rows = entries.slice().sort((a, b) => {
      const x = sortValue(a, sort.key), y = sortValue(b, sort.key);
      return (x < y ? -1 : x > y ? 1 : a.rank - b.rank) * (sort.asc ? 1 : -1);
    });

    for (const e of rows) {
      const tr = el("tr", e.baseline ? "baseline" : e.rank === 1 ? "top" : "");
      tr.appendChild(el("td", "num rank", String(e.rank)));

      const name = el("td", "name");
      const title = e.url ? el("a", "title", e.name) : el("span", "title", e.name);
      if (e.url && /^https:\/\/github\.com\//.test(e.url)) title.href = e.url;
      name.appendChild(title);
      if (e.baseline) name.appendChild(el("span", "tag", e.tag || "baseline"));
      if (e.user) name.appendChild(el("span", "by", " · " + e.user));
      if (e.description) name.appendChild(el("span", "desc", e.description));
      tr.appendChild(name);

      for (const k of METRIC_KEYS) {
        const v = e.metrics[k];
        const td = el("td", "num " + k, v === null || v === undefined ? "–" : FORMAT[k](v));
        if (k === "coverage" && v !== null) td.classList.add(coverageClass(v));
        tr.appendChild(td);
      }
      tr.appendChild(el("td", "date", (e.submitted || "").slice(0, 10)));
      tbody.appendChild(tr);
    }

    document.querySelectorAll("#board th").forEach((th) => {
      const key = th.dataset.key;
      th.classList.toggle("sorted", key === sort.key);
      th.textContent = th.textContent.replace(/ [↑↓]$/, "") + (key === sort.key ? (sort.asc ? " ↑" : " ↓") : "");
    });
  }

  document.querySelectorAll("#board th").forEach((th) => {
    th.addEventListener("click", () => {
      const key = th.dataset.key;
      sort = { key, asc: sort.key === key ? !sort.asc : key !== "submitted" };
      render();
    });
  });

  fetch("leaderboard.json", { cache: "no-store" })
    .then((r) => {
      if (!r.ok) throw new Error(r.status + " " + r.statusText);
      return r.json();
    })
    .then((board) => {
      entries = (board.entries || [])
        .slice()
        .sort((a, b) => a.metrics.mis - b.metrics.mis || a.submitted.localeCompare(b.submitted))
        .map((e, i) => Object.assign({}, e, { rank: i + 1 }));
      if (board.updated) {
        document.getElementById("updated").textContent =
          entries.length + " entries · last updated " + board.updated.replace("T", " ").replace("+00:00", " UTC");
      }
      render();
    })
    .catch((err) => {
      const tbody = document.querySelector("#board tbody");
      const tr = el("tr");
      const td = el("td", "empty", "Could not load leaderboard.json (" + err.message + ")");
      td.colSpan = 8;
      tr.appendChild(td);
      tbody.replaceChildren(tr);
    });
})();
