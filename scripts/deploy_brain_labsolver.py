#!/usr/bin/env python3
"""
Deploy / Rebuild brain.labsolver.org FDH Repositories UX & shared ux_common static assets.

Exports canonical static bundles directly from `ux/kernel/ui/kit.py` (`assets/css/ux_common.css`,
`assets/js/ux_common.js`) and builds the static client-side Jekyll page `explorer.html`
(`layout: default`, `full_viewport: true`) from `fdh/explorer_template.html` and `fdh/snapshot.py` without duplicating tokens,
chrome CSS, SVG icons, or shared JS.

Usage:
  python -B scripts/deploy_brain_labsolver.py --repo-dir <path-to-Brain-Data-clone>
  python -B scripts/deploy_brain_labsolver.py --repo-dir <path> --refresh-json
  python -B scripts/deploy_brain_labsolver.py --repo-dir <path> --refresh-json --push
"""

import sys
sys.dont_write_bytecode = True

import argparse
import os
import re
import subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FDH_UI_HTML = os.path.join(SCRIPT_DIR, "explorer_template.html")
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

HOST_TWEAK_CSS = """  .sup-menu { z-index: 70 !important; }
  #fdhApp .topbar #statusBadge {
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 8.5px; font-weight: 800; color: var(--ink); margin-right: 4px;
  }"""

STATIC_BOOT_JS = r"""// Twin mirror of ux/apps/fdh/backend.py (_SPLIT_TAG_RE / _accumulate_assets / UniverseState.get_dataset_dict)
const _catalogCache = {};
const _catalogPending = {};
const _CATALOG_TTL_MS = 1800000;
const _CATALOG_MAX = 24;
const _SPLIT_TAG_RE = /_[1-9][0-9]?$/;

function _encodePath(p) {
  return String(p || "").replace(/^\/+/, "").split("/").map(encodeURIComponent).join("/");
}

function _fmtTs(raw) {
  const s = String(raw || "").trim();
  if (!s || s.endsWith(" UTC")) return s;
  const out = s.slice(0, 19).replace("T", " ");
  return s.endsWith("Z") ? out + " UTC" : out;
}

function _classifyAssets(ds, src, meta, items) {
  const mkBkt = (extra = {}) => ({ ...extra, count: 0, bytes: 0, downloads: 0, files: [] });
  const result = {
    ok: true,
    source_id: src ? src.id : "",
    source_name: src ? src.name : "",
    source_type: src ? src.type : "",
    account: ds.account, repo: ds.repo, tag: ds.tag,
    name: meta.name || "", body: meta.body || "", published_at: meta.published_at || "",
    html_url: meta.html_url || getSourceUrl(src, ds.account, ds.repo, ds.tag),
    truncated: Boolean(meta.truncated),
    total_files: 0, total_bytes: 0, total_downloads: 0,
    planets: {
      sz:  mkBkt({ label: ".sz", desc: "Source DWI" }),
      fz:  mkBkt({ label: ".fz", desc: "Fiber / GQI" }),
      nii: mkBkt({ label: ".nii.gz", desc: "NIfTI / Anat" }),
    },
    dz: mkBkt(), meta: mkBkt(), error: "",
  };
  for (const item of items) {
    const [nm, sz, dl, url, physTag] = item;
    const nl = nm.toLowerCase();
    result.total_files += 1; result.total_bytes += sz; result.total_downloads += dl;
    const b = (nl.endsWith(".sz") || nl.endsWith(".src.gz")) ? result.planets.sz
      : (nl.endsWith(".fz") || nl.endsWith(".fib.gz")) ? result.planets.fz
      : (nl.endsWith(".nii.gz") || nl.endsWith(".nii")) ? result.planets.nii
      : nl.endsWith(".dz") ? result.dz : result.meta;
    b.count += 1; b.bytes += sz; b.downloads += dl;
    if (b.files.length < 100) b.files.push({ name: nm, size: sz, downloads: dl, url: url || result.html_url, tag: physTag || ds.tag });
  }
  return result;
}

async function _fetchRepoCatalog(src, ds) {
  const rk = ds.repo_key || `${ds.account}/${ds.repo}`;
  const slug = `${ds.account}_${ds.repo}`;
  const ckey = `${STATE.sourcesSig}::${src.id}:${rk}`;
  const now = Date.now();
  const hit = _catalogCache[ckey];
  if (hit && (now - hit.ts < _CATALOG_TTL_MS)) return hit.data;
  if (_catalogPending[ckey]) return _catalogPending[ckey];
  const rawMirrors = ((STATE.sourcesConfig && STATE.sourcesConfig.catalog_mirrors) || [])
    .map(t => t.replace("{repo}", rk).replace("{repo_slug}", slug));
  if (src.type === "flat_http" && src.base) {
    const direct = `${src.base}/${rk}/index.json`;
    if (!rawMirrors.includes(direct)) rawMirrors.push(direct);
  }
  // Prefer same-origin catalog mirror first in browsers to avoid cross-origin CORS failures
  const sameOriginPrefix = location.origin + "/";
  const ordered = [
    ...rawMirrors.filter(u => u.startsWith(sameOriginPrefix)),
    ...rawMirrors.filter(u => !u.startsWith(sameOriginPrefix)),
  ];
  const p = (async () => {
    let lastErr = "catalog unavailable";
    for (const u of ordered) {
      try {
        const r = await fetch(u);
        if (!r.ok) { lastErr = `HTTP ${r.status}`; continue; }
        const cat = await r.json();
        if (cat && Array.isArray(cat.tags)) {
          const keys = Object.keys(_catalogCache);
          if (keys.length >= _CATALOG_MAX) {
            const oldest = keys.reduce((a, b) => _catalogCache[a].ts <= _catalogCache[b].ts ? a : b);
            delete _catalogCache[oldest];
          }
          _catalogCache[ckey] = { ts: Date.now(), data: cat };
          return cat;
        }
      } catch (e) {
        lastErr = (e && e.message) ? e.message : "network error";
      }
    }
    throw new Error(`${src.name} catalog not available for ${rk} (${lastErr})`);
  })().finally(() => { delete _catalogPending[ckey]; });
  _catalogPending[ckey] = p;
  return p;
}

function _extractCatalogDataset(cat, ds, src) {
  let name = "", body = "", matchedTag = false, omittedFz = 0;
  const items = [];
  for (const entry of (cat.tags || [])) {
    const rawTag = String(entry.tag_name || "");
    if (rawTag.replace(_SPLIT_TAG_RE, "") !== ds.tag) continue;
    matchedTag = true;
    if (!name && entry.name) name = String(entry.name).trim();
    if (!body && entry.body) body = String(entry.body).slice(0, 16000);
    for (const a of (entry.assets || [])) {
      const mirrors = Array.isArray(a.mirrors) ? a.mirrors : [];
      const urls = a.urls || {};
      const hasM = mirrors.includes(src.id);
      const url = (src.type === "flat_http")
        ? ((hasM && a.path) ? `${src.base}/${_encodePath(a.path)}` : (urls[src.id] ? String(urls[src.id]) : ""))
        : (src.type === "github_releases")
        ? (urls[src.id] ? String(urls[src.id]) : ((hasM && src.download_base && a.name) ? `${src.download_base}/${encodeURIComponent(ds.account)}/${encodeURIComponent(ds.repo)}/releases/download/${encodeURIComponent(rawTag)}/${encodeURIComponent(a.name)}` : ""))
        : "";
      if (!url) {
        const nl = String(a.name || "").toLowerCase();
        if (nl.endsWith(".fz") || nl.endsWith(".fib.gz")) omittedFz += 1;
        continue;
      }
      items.push([a.name || "", Number(a.size || 0), Number(a.download_count || 0), url, rawTag || ds.tag]);
    }
  }
  if (!matchedTag) return { matchedTag: false, omittedFz: 0, result: null };
  return {
    matchedTag: true,
    omittedFz,
    result: _classifyAssets(ds, src, {
      name, body,
      published_at: _fmtTs(cat.generated_at || cat.date),
      html_url: getSourceUrl(src, ds.account, ds.repo, ds.tag),
    }, items),
  };
}

async function fetchDatasetAssets(ds, srcArg) {
  const src = srcArg || getActiveSource();
  if (!src) return { ok: false, error: "No data source loaded from sources.json" };

  if (src.type === "flat_http") {
    try {
      const cat = await _fetchRepoCatalog(src, ds);
      const { matchedTag, result } = _extractCatalogDataset(cat, ds, src);
      if (!matchedTag) return { ok: false, source_id: src.id, source_name: src.name, error: `Tag '${ds.tag}' not found in ${src.name} catalog` };
      return result;
    } catch (e) {
      return { ok: false, source_id: src.id, source_name: src.name, error: (e && e.message) ? e.message : "catalog fetch failed" };
    }
  }

  if (src.type === "github_releases") {
    try {
      const cat = await _fetchRepoCatalog(src, ds);
      const { matchedTag, omittedFz, result } = _extractCatalogDataset(cat, ds, src);
      if (matchedTag && omittedFz === 0 && result.total_files > 0) return result;
    } catch (e) {}

    const hdrs = { Accept: "application/vnd.github+json" };
    const baseRepo = `${src.base}/repos/${encodeURIComponent(ds.account)}/${encodeURIComponent(ds.repo)}`;
    const r = await fetch(`${baseRepo}/releases/tags/${encodeURIComponent(ds.tag)}`, { headers: hdrs });
    if (r.status === 403) return { ok: false, source_id: src.id, source_name: src.name, error: `${src.name} API rate limit (60 req/hr) reached — click mirror link below.` };
    if (!r.ok) return { ok: false, source_id: src.id, source_name: src.name, error: `${src.name} API returned HTTP ${r.status}` };
    const primary = await r.json();
    const rels = [primary];
    let rem = parseInt(r.headers.get("X-RateLimit-Remaining") || "30", 10);
    let truncated = false;
    if (!_SPLIT_TAG_RE.test(ds.tag)) {
      for (let idx = 1; idx < 100; idx++) {
        if (rem <= 1) { truncated = true; break; }
        const rs = await fetch(`${baseRepo}/releases/tags/${encodeURIComponent(`${ds.tag}_${idx}`)}`, { headers: hdrs });
        rem = parseInt(rs.headers.get("X-RateLimit-Remaining") || String(rem - 1), 10);
        if (rs.status === 404) break;
        if (!rs.ok) { truncated = true; break; }
        rels.push(await rs.json());
      }
    }
    const htmlUrl = primary.html_url || getSourceUrl(src, ds.account, ds.repo, ds.tag);
    let name = (primary.name || "").trim(), body = (primary.body || "").slice(0, 16000);
    async function loadRelAssets(rel) {
      let rAssets = Array.isArray(rel.assets) ? [...rel.assets] : [];
      if (!rel.id || (rAssets.length !== 30 && rAssets.length !== 100)) return rAssets;
      if (rem <= 1) { truncated = true; return rAssets; }
      const r1 = await fetch(`${baseRepo}/releases/${rel.id}/assets?per_page=100&page=1`, { headers: hdrs });
      if (!r1.ok) { truncated = true; return rAssets; }
      const p1 = await r1.json();
      if (Array.isArray(p1)) rAssets = p1;
      const m = (r1.headers.get("Link") || "").match(/[?&]page=(\d+)>;\s*rel="last"/);
      const lastPage = m ? parseInt(m[1], 10) : 1;
      rem = parseInt(r1.headers.get("X-RateLimit-Remaining") || "10", 10);
      for (let pg = 2; pg <= lastPage; pg++) {
        if (rem <= 1) { truncated = true; break; }
        const rp = await fetch(`${baseRepo}/releases/${rel.id}/assets?per_page=100&page=${pg}`, { headers: hdrs });
        if (!rp.ok) { truncated = true; break; }
        rem = parseInt(rp.headers.get("X-RateLimit-Remaining") || String(rem - 1), 10);
        const arr = await rp.json();
        if (Array.isArray(arr)) rAssets.push(...arr);
      }
      return rAssets;
    }
    const items = [];
    for (const rel of rels) {
      if (!name && rel.name) name = String(rel.name).trim();
      if (!body && rel.body) body = String(rel.body).slice(0, 16000);
      const rTag = rel.tag_name || ds.tag;
      const rUrl = rel.html_url || htmlUrl;
      for (const a of await loadRelAssets(rel)) {
        items.push([a.name || "", Number(a.size || 0), Number(a.download_count || 0), a.browser_download_url || rUrl, rTag]);
      }
    }
    return _classifyAssets(ds, src, {
      name, body, published_at: _fmtTs(primary.published_at), html_url: htmlUrl, truncated,
    }, items);
  }

  return { ok: false, source_id: src.id, source_name: src.name, error: `Unsupported source type: ${src.type}` };
}

async function fetchGitHubPipeline() {
  if (!STATE.data) return;
  const ghSrc = getSourceByType("github_releases");
  const ghWeb = getSourceWebBase(ghSrc);
  const fallback = () => {
    const el = document.getElementById("pGh");
    const fdhRepo = getFdhRepo();
    if (el && !el.querySelector(".iss-row") && ghWeb) {
      el.innerHTML = `<div class="iss-row"><a href="${esc(ghWeb + "/" + fdhRepo + "/issues")}" target="_blank">Browse ${esc(fdhRepo)} Updates ↗</a><span class="iss-tag ip">issues</span></div>`;
    }
  };
  if (!ghSrc) { fallback(); return; }
  try {
    const hdrs = { Accept: "application/vnd.github+json" };
    const [rOpen, rClosed] = await Promise.all([
      fetch(`${ghSrc.base}/repos/${getFdhRepo()}/issues?state=open&per_page=100`, { headers: hdrs }),
      fetch(`${ghSrc.base}/repos/${getFdhRepo()}/issues?state=closed&per_page=8`, { headers: hdrs }),
    ]);
    if (!rOpen.ok) { fallback(); return; }
    const openRaw = (await rOpen.json()).filter(i => !i.pull_request);
    const closedRaw = rClosed.ok ? (await rClosed.json()).filter(i => !i.pull_request) : [];
    const need_review = [], in_progress = [];
    let waiting_count = 0;
    for (const i of openRaw) {
      const lbs = (i.labels || []).map(l => (l.name || "").toLowerCase());
      const item = { number: i.number, title: i.title, url: i.html_url };
      if (lbs.some(l => l.includes("review"))) need_review.push(item);
      else if (lbs.some(l => l.includes("progress") || l.includes("active"))) in_progress.push(item);
      else if (lbs.some(l => l.includes("wait"))) waiting_count++;
    }
    const ghObj = {
      open_total: openRaw.length, need_review, in_progress, waiting_count,
      closed_recent: closedRaw.slice(0, 8).map(i => ({ number: i.number, title: i.title, url: i.html_url })),
    };
    STATE.data.github = ghObj;
    if (STATE.rawData) STATE.rawData.github = ghObj;
    renderGitHubAndResources(STATE.data, true);
  } catch (e) {
    fallback();
  }
}

async function fetchUniverse() {
  try {
    const [rData, rSrc] = await Promise.all([
      fetch("/assets/fdh_universe.json?v=__FDH_JSON_REV__"),
      fetch(SOURCES_JSON_URL).catch(() => null),
    ]);
    let liveSrc = null;
    if (rSrc && rSrc.ok) {
      try {
        liveSrc = await rSrc.json();
        applySourcesConfig(liveSrc);
      } catch (e) {}
    }
    if (!rData.ok) return;
    const d = await rData.json();
    if (liveSrc && Array.isArray(liveSrc.sources) && liveSrc.sources.length) d.sources_config = liveSrc;
    else if (!STATE.sources.length && d.sources_config) applySourcesConfig(d.sources_config);
    if (!d.github) d.github = { open_total: 0, need_review: [], in_progress: [], waiting_count: 0, closed_recent: [] };
    renderData(d);
    fetchGitHubPipeline();
  } catch (e) { console.error("FDH Explorer load error:", e); }
}

const MOBILE_UX = initResponsiveUX({
  stageEl: "#fdhApp .graph-frame",
  hideSelector: "#fdhApp .pipeline-strip, #fdhApp .grid-3, #fdhApp .grid-4",
  panels: [
    { id: "datasets", label: "Datasets",  el: document.getElementById("pDatasets").closest(".panel") },
    { id: "explore",  label: "Cohorts",   el: document.getElementById("pExplore").closest(".panel") },
    { id: "proto",    label: "Protocols", el: document.getElementById("pProto").closest(".panel") },
    { id: "res",      label: "Resources", el: document.getElementById("pRes").closest(".panel") },
    { id: "updates",  label: "Updates",   el: document.getElementById("pGh").closest(".panel") },
  ],
  onLayoutChange: () => {
    const r = uniCanvas.getBoundingClientRect();
    if (r.width > 40 && r.height > 40) {
      const fv = computeFdhFitView(r.width, r.height, false);
      STATE.zoom = fv.zoom; STATE.el = fv.el;
    }
  },
});

fetchUniverse();
startVisibilityRaf(drawUniverse, () => { STATE.lastFrameTs = 0; });"""


from fdh_snapshot import write_static_json


def _replace_marker_block(text: str, start_marker: str, end_marker: str, replacement: str) -> str:
    pat = re.compile(re.escape(start_marker) + r".*?" + re.escape(end_marker), re.S)
    new_text, count = pat.subn(lambda _: replacement, text, count=1)
    assert count == 1, f"Marker block not found: {start_marker} .. {end_marker}"
    return new_text


def _remove_balanced_div(html_text: str, id_attr: str) -> str:
    m = re.search(rf'\s*<div\b[^>]*\bid="{re.escape(id_attr)}"[^>]*>', html_text)
    if not m:
        return html_text
    depth = 0
    pos = m.start()
    for tok in re.finditer(r"<div\b|</div>", html_text[m.start():], re.I):
        depth += 1 if tok.group(0).lower().startswith("<div") else -1
        if depth == 0:
            return html_text[:pos] + html_text[m.start() + tok.end():]
    raise RuntimeError(f"Unbalanced <div> for id={id_attr}")


def _adapt_static_topbar(body_html: str) -> str:
    """Reuse fdh_universe.py's ux_common topbar, removing only local-server controls."""
    m = re.search(r"<!--__FDH_TOPBAR_START__-->([\s\S]*?)<!--__FDH_TOPBAR_END__-->", body_html)
    assert m, "FDH topbar markers not found"
    tb = m.group(1)
    tb = re.sub(r'\s*<button[^>]*\bid="btnSync"[^>]*>[\s\S]*?</button>', "", tb, count=1)
    tb = re.sub(r'\s*<button[^>]*\bid="btnTopMore"[^>]*>[\s\S]*?</button>', "", tb, count=1)
    tb = _remove_balanced_div(tb, "topMoreMenu")
    tb, n_lay = re.subn(
        r'<button class="(tb-(?:ibtn|pill))" id="btnLayout"([^>]*)>([\s\S]*?)</button>',
        r'<span id="statusBadge"><span class="live-dot"></span>LIVE</span>\n      '
        r'<button class="\1 active" id="btnLayout"\2>\3</button>',
        tb,
        count=1,
    )
    assert n_lay == 1, "btnLayout not found in fdh_universe.py topbar"
    assert tb.count("<div") == tb.count("</div>"), "Unbalanced <div> tags in adapted topbar"
    assert 'id="tAll"' in tb and 'class="brand-ver"' in tb, "Topbar missing cat-bar or brand-ver"
    return body_html[:m.start()] + tb.strip() + body_html[m.end():]


def build_explorer_html(compose_html, scope_css, fdh_ui_path: str = FDH_UI_HTML, ux_rev: str = "") -> str:
    if not os.path.isfile(fdh_ui_path):
        raise RuntimeError(f"FDH UI HTML not found: {fdh_ui_path}")
    with open(fdh_ui_path, encoding="utf-8") as fh:
        tmpl = fh.read()

    m_style = re.search(r"<style>(.*?)</style>", tmpl, re.S)
    m_body = re.search(r"<body>\s*(.*?)<script>", tmpl, re.S)
    m_js = re.search(r"<script>(.*?)</script>", tmpl, re.S)
    if not (m_style and m_body and m_js):
        raise RuntimeError(f"Failed to parse <style>, <body>, or <script> from {fdh_ui_path}")

    # App-only CSS scoped via ux_common.scope_css (shared chrome/HUD/galaxy CSS lives in /assets/css/ux_common.css)
    app_css = m_style.group(1).replace("/*__UX_HUD_CSS__*/", "").replace("/*__UX_GALAXY_CSS__*/", "")
    scoped_css = scope_css(app_css, "#fdhApp", map_root=True)
    for src, dst in (
        ("max-width: 1380px;", "max-width: 1240px;"),
        ("grid-template-columns: 265px minmax(0, 1fr) 248px;", "grid-template-columns: 248px minmax(0, 1fr) 238px;"),
        ("#fdhApp.shell.layout-center .graph-meta-tl { max-width: 42%;", "#fdhApp.shell.layout-center .graph-meta-tl { max-width: 25%;"),
        ("#fdhApp .iss-row a { color: var(--ink);", "#fdhApp .iss-row a { color: var(--ink) !important;"),
        ("top: 22px; right: 10px; bottom: 10px;", "top: 26px; right: 10px; bottom: 8px;"),
    ):
        scoped_css = scoped_css.replace(src, dst)

    # Expand ux_common SVG icons + automatic ui/index.html mtime version badge directly into body
    body = compose_html(m_body.group(1).strip(), source_file=fdh_ui_path, show_version=True)
    body = re.sub(r'<div class="shell(?: layout-center)?">', '<div id="fdhApp" class="ux-app shell layout-center">', body, count=1)
    body = _adapt_static_topbar(body)

    # App-only JS (shared UX_CORE_JS + UX_GALAXY_JS lives in /assets/js/ux_common.js)
    app_js = m_js.group(1).replace("/*__UX_CORE_JS__*/", "").replace("/*__UX_GALAXY_JS__*/", "").strip()
    app_js = _replace_marker_block(app_js, "/*__FDH_BOOT_START__*/", "/*__FDH_BOOT_END__*/", STATIC_BOOT_JS.replace("__FDH_JSON_REV__", ux_rev))

    final_doc = f"""---
layout: default
title: Repositories
full_viewport: true
---
<style>
{HOST_TWEAK_CSS}
{scoped_css}
</style>
{body}
<script src="/assets/js/ux_common.js?v={ux_rev}"></script>
<script>
{app_js}
</script>
"""
    assert "{{" not in final_doc and "{%" not in final_doc, "Found Liquid tags in generated HTML!"
    assert "3D UNIVERSE" not in final_doc and "> UNIVERSE" not in final_doc
    assert "height: 100vh;" not in scoped_css
    return final_doc


def refresh_static_json(_unused_path: str, out_json_path: str) -> None:
    slim = write_static_json(out_json_path)
    print(f"[deploy] Wrote {out_json_path} ({os.path.getsize(out_json_path):,} bytes, {len(slim['datasets'])} datasets)")


def _load_ui_kit(kernel_dir: str):
    if not kernel_dir or not os.path.isfile(os.path.join(kernel_dir, "ui", "kit.py")):
        raise RuntimeError(f"ux/kernel/ui/kit.py not found under --kernel-dir={kernel_dir!r}")
    if kernel_dir not in sys.path:
        sys.path.insert(0, kernel_dir)
    from ui.kit import compose_html, export_static_bundle, scope_css
    return compose_html, export_static_bundle, scope_css


def main():
    ap = argparse.ArgumentParser(description="Build/deploy brain.labsolver.org ux_common assets, FDH Explorer & fdh_universe.json")
    ap.add_argument("--repo-dir", required=True, help="Local checkout of frankyeh/Brain-Data (gh-pages branch)")
    ap.add_argument("--kernel-dir", default="", help="Path to AI-Skill/ux/kernel containing ui/kit.py (required for --rebuild-ui)")
    ap.add_argument("--refresh-json", action="store_true", help="Refresh assets/fdh_universe.json from live sources.json + qc-data")
    ap.add_argument("--rebuild-ui", action="store_true", help="Rebuild ux_common.css, ux_common.js & explorer.html from ui/kit.py")
    ap.add_argument("--push", action="store_true", help="Commit and push changed files to origin gh-pages")
    args = ap.parse_args()

    if not args.refresh_json and not args.rebuild_ui:
        args.rebuild_ui = True

    out_html = os.path.join(args.repo_dir, "explorer.html")
    out_json = os.path.join(args.repo_dir, "assets", "fdh_universe.json")
    touched = []

    if args.refresh_json:
        refresh_static_json("", out_json)
        touched.append("assets/fdh_universe.json")

    if args.rebuild_ui:
        compose_html, export_static_bundle, scope_css = _load_ui_kit(args.kernel_dir)
        bundle = export_static_bundle(args.repo_dir)
        print(f"[deploy] Exported ux_common ({bundle['version']}): CSS {bundle['css_bytes']:,}B, JS {bundle['js_bytes']:,}B")
        doc = build_explorer_html(compose_html, scope_css, FDH_UI_HTML, bundle["rev"])
        with open(out_html, "w", encoding="utf-8", newline="\n") as f:
            f.write(doc)
        print(f"[deploy] Wrote {out_html} ({len(doc):,} bytes)")
        touched.extend(["assets/css/ux_common.css", "assets/js/ux_common.js", "explorer.html"])

    if args.push and touched:
        subprocess.run(["git", "-C", args.repo_dir, "add"] + touched, check=True)
        diff = subprocess.run(["git", "-C", args.repo_dir, "diff", "--cached", "--quiet"])
        if diff.returncode == 0:
            print("[deploy] No changes to commit.")
            return
        subprocess.run(["git", "-C", args.repo_dir, "commit", "-m", "Update brain.labsolver.org FDH Explorer & snapshot"], check=True)
        subprocess.run(["git", "-C", args.repo_dir, "push", "origin", "gh-pages"], check=True)


if __name__ == "__main__":
    main()
