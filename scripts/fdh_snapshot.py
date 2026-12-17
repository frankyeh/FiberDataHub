#!/usr/bin/env python3
"""
Fiber Data Hub — Static Universe Snapshot Builder.
Fetches sources.json, qc-data TSVs, repo index.json catalogs, and GitHub pipeline issues
to assemble assets/fdh_universe.json for brain.labsolver.org.
"""

import sys
sys.dont_write_bytecode = True

import argparse
import collections
import concurrent.futures
import datetime
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

def _http_text(url, timeout=15):
    req = urllib.request.Request(url, headers={"User-Agent": "FDH-Universe/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def _load_gh_pat():
    for k in ("PAT_TOKEN", "GITHUB_TOKEN", "GH_TOKEN"):
        v = os.environ.get(k, "").strip()
        if v:
            return v
    try:
        r = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True, timeout=4)
        if r.returncode == 0 and r.stdout.strip():
            return r.stdout.strip()
    except Exception:
        pass
    return ""


def _gh_headers(tok_val):
    hdrs = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "FDH-Universe/1.0",
        "Accept-Encoding": "gzip",
    }
    if tok_val:
        hdrs["Authorization"] = f"Bearer {tok_val}"
    return hdrs

SOURCES_JSON_URL = os.environ.get("FDH_SOURCES_URL", "https://brain.labsolver.org/sources.json").strip() or "https://brain.labsolver.org/sources.json"
FDH_REPO = os.environ.get("FDH_REPO", "frankyeh/FiberDataHub").strip() or "frankyeh/FiberDataHub"
QC_RELEASE_TAG = os.environ.get("FDH_QC_TAG", "qc-data").strip() or "qc-data"
_SPLIT_TAG_RE = re.compile(r"_[1-9][0-9]?$")
def _env_num(name, default=0, cast=float):
    try:
        return cast(os.environ.get(name, default))
    except (TypeError, ValueError):
        return cast(default)


_DEFAULT_STORAGE = {
    "osn_used_tb": 0.0, "osn_limit_tb": _env_num("FDH_MIRROR_LIMIT_TB", _env_num("FDH_OSN_LIMIT_TB", 0.0)), "osn_files": 0,
    "gh_accounts": 0, "gh_releases": 0, "gh_assets": 0,
    "archive_label": os.environ.get("FDH_ARCHIVE_LABEL", "").strip(),
    "archive_subtitle": os.environ.get("FDH_ARCHIVE_SUBTITLE", "").strip(),
    "archive_path": os.environ.get("FDH_ARCHIVE_PATH", "").strip(),
    "archive_used_tb": _env_num("FDH_ARCHIVE_USED_TB", 0.0),
    "archive_limit_tb": _env_num("FDH_ARCHIVE_LIMIT_TB", 0.0),
    "archive_files": _env_num("FDH_ARCHIVE_FILES", 0, int),
}
_TIB = 1024 ** 4
_DATA_EXTS = ("fz", "sz", "nii", "dz")
_EXCLUDED_TOTAL_ACCOUNTS = frozenset(("data-harmonized",))
_EXCLUDED_TOTAL_REPOS = frozenset(("data-others/atlas",))


def _counts_toward_totals(account, repo):
    """Exclude derived data-harmonized/* and atlas repos from aggregate sample/dataset totals."""
    a = (account or "").strip().lower()
    r = (repo or "").strip().lower()
    return a not in _EXCLUDED_TOTAL_ACCOUNTS and f"{a}/{r}" not in _EXCLUDED_TOTAL_REPOS
_ASSET_EXT_RULES = (
    ("fz",  (".fz", ".fib.gz")),
    ("sz",  (".sz", ".src.gz")),
    ("nii", (".nii.gz", ".nii")),
    ("dz",  (".dz",)),
)


def classify_domain(repo):
    r = (repo or "").lower()
    if any(k in r for k in ("animal", "mouse", "rat", "macaque", "marmoset", "phantom", "atlas", "others")):
        return "animal"
    if any(k in r for k in ("disease", "clinical", "patient", "oasis")):
        return "disease"
    return "human"


def classify_org(account):
    return (account or "others").strip().lower() or "others"


def parse_qc_filename(name):
    """Parse '<account>_<repo>_<tag>_qc.tsv' cleanly."""
    if not name.endswith("_qc.tsv"):
        return None
    parts = name[:-7].split("_", 2)
    return tuple(parts) if len(parts) == 3 else None


def parse_float(val):
    try:
        v = float(val)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def parse_qc_tsv(text):
    """Extract dataset-level summary stats from a DSI Studio qc.tsv."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) <= 1:
        return {"samples": 0}
    header = [h.strip().lower() for h in lines[0].split("\t")]

    def col_idx(*candidates):
        for c in candidates:
            for i, h in enumerate(header):
                if c in h:
                    return i
        return -1

    def cell(cols, idx):
        return cols[idx] if 0 <= idx < len(cols) else None

    i_res = col_idx("resolution")
    i_cnt = col_idx("dwi count")
    i_bmax = col_idx("max b-value", "b-value")
    i_con = col_idx("contrast")
    i_ndc = col_idx("neighboring dwi correlation")
    i_mndc = col_idx("correlation(masked)", "masked")
    i_out = col_idx("outlier")

    resos, dwis, bmaxs, cons, ndcs, mndcs = [], [], [], [], [], []
    outliers = samples = 0

    for ln in lines[1:]:
        cols = ln.split("\t")
        if not cols or not cols[0].strip():
            continue
        samples += 1

        raw_res = cell(cols, i_res)
        if raw_res:
            nums = [v for v in (parse_float(x) for x in raw_res.split()) if v is not None and v > 0]
            if nums:
                resos.append((nums[0] * nums[min(1, len(nums) - 1)] * nums[min(2, len(nums) - 1)]) ** (1.0 / 3.0))

        raw_cnt = cell(cols, i_cnt)
        m = re.match(r"(\d+)/(\d+)", raw_cnt.strip()) if raw_cnt else None
        if m:
            dwis.append(int(m.group(1)) + int(m.group(2)))

        for idx, dst, lo, hi in (
            (i_bmax, bmaxs, 0.0, None),
            (i_con, cons, None, None),
            (i_ndc, ndcs, 0.0, 1.01),
            (i_mndc, mndcs, 0.0, 1.01),
        ):
            raw = cell(cols, idx)
            v = parse_float(raw) if raw is not None else None
            if v is not None and (lo is None or v >= lo) and (hi is None or v <= hi):
                dst.append(v)

        raw_out = cell(cols, i_out)
        v_out = parse_float(raw_out) if raw_out is not None else None
        if v_out is not None and v_out > 0:
            outliers += int(v_out)

    med = lambda arr, nd=3: round(statistics.median(arr), nd) if arr else None
    return {
        "samples": samples,
        "res_mm": med(resos, 2),
        "dwi_vols": int(round(statistics.median(dwis))) if dwis else None,
        "max_b": int(round(statistics.median(bmaxs))) if bmaxs else None,
        "contrast": med(cons, 2),
        "ndc": med(ndcs, 3),
        "ndc_masked": med(mndcs, 3),
        "outliers": outliers,
    }


def fetch_url_text(url, timeout=15):
    return _http_text(url, timeout=timeout)


def _fmt_ts(raw):
    s = str(raw or "").strip()
    if not s or s.endswith(" UTC"):
        return s
    out = s[:19].replace("T", " ")
    return out + " UTC" if s.endswith("Z") else out


def _normalize_accounts_meta(raw_accounts):
    out = {}
    if isinstance(raw_accounts, dict):
        items = raw_accounts.items()
    elif isinstance(raw_accounts, list):
        items = ((a.get("id"), a) for a in raw_accounts if isinstance(a, dict))
    else:
        return out
    for k, v in items:
        aid = str(k or "").strip()
        if not aid:
            continue
        if isinstance(v, dict):
            out[aid] = {
                "label": str(v.get("label") or "").strip(),
                "note": str(v.get("note") or "").strip(),
            }
        elif isinstance(v, str):
            out[aid] = {"label": "", "note": v.strip()}
    return out


def _normalize_repos_meta(raw_repos):
    out = []
    for r in (raw_repos or []):
        if not isinstance(r, dict):
            continue
        rid = str(r.get("id") or "").strip()
        if rid:
            out.append({"id": rid, "label": str(r.get("label") or rid).strip()})
    return out


def normalize_sources_config(raw):
    """Normalize a sources.json payload into clean source, mirror, account, & repo descriptors + config signature."""
    if not isinstance(raw, dict):
        return {"sources": [], "catalog_mirrors": [], "sources_mirrors": [], "accounts": {}, "repos": [], "generated_at": "", "sig": ""}
    sources = []
    for s in raw.get("sources") or []:
        if not isinstance(s, dict):
            continue
        sid = str(s.get("id") or "").strip()
        base = str(s.get("base") or "").strip().rstrip("/")
        if not (sid and base):
            continue
        dl_base = str(s.get("download_base") or "").strip().rstrip("/")
        entry = {
            "id": sid,
            "name": str(s.get("name") or sid).strip(),
            "type": str(s.get("type") or "").strip(),
            "base": base,
            "download_base": dl_base,
            "auth": str(s.get("auth") or "").strip(),
        }
        lim = parse_float(s.get("limit_tb"))
        if lim and lim > 0:
            entry["limit_tb"] = lim
        sources.append(entry)
    cat_mirrors = [str(u).strip() for u in (raw.get("catalog_mirrors") or []) if str(u).strip()]
    src_mirrors = [str(u).strip() for u in (raw.get("sources_mirrors") or []) if str(u).strip()]
    accounts = _normalize_accounts_meta(raw.get("accounts"))
    repos = _normalize_repos_meta(raw.get("repos"))
    gen_at = str(raw.get("generated_at") or "").strip()
    opt_repo = str(raw.get("repo") or "").strip()
    opt_qc_tag = str(raw.get("qc_tag") or "").strip()
    sig_src = json.dumps({
        "s": [(s["id"], s["type"], s["base"], s["download_base"], s.get("limit_tb", 0)) for s in sources],
        "m": cat_mirrors, "a": accounts, "r": repos, "g": gen_at,
        "rp": opt_repo, "qt": opt_qc_tag,
    }, separators=(",", ":")).encode("utf-8")
    out_cfg = {
        "sources": sources,
        "catalog_mirrors": cat_mirrors,
        "sources_mirrors": src_mirrors,
        "accounts": accounts,
        "repos": repos,
        "generated_at": gen_at,
        "sig": hashlib.sha1(sig_src).hexdigest()[:12],
    }
    if opt_repo:
        out_cfg["repo"] = opt_repo
    if opt_qc_tag:
        out_cfg["qc_tag"] = opt_qc_tag
    return out_cfg


def fetch_sources_config(timeout=15, extra_mirrors=()):
    """Load sources.json from the single canonical bootstrap URL (with optional mirror fallback)."""
    urls = list(dict.fromkeys([SOURCES_JSON_URL] + [u for u in extra_mirrors if u]))
    last_err = None
    for url in urls:
        try:
            cfg = normalize_sources_config(json.loads(fetch_url_text(url, timeout=timeout)))
            if cfg["sources"]:
                return cfg
            last_err = ValueError(f"empty sources list from {url}")
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"Unable to load sources.json from {SOURCES_JSON_URL}: {last_err}")


def find_source(sources_cfg, *, source_id="", source_type=""):
    """Single-pass source lookup; returns None if an explicit selector fails to match, else sources[0]."""
    sources = (sources_cfg or {}).get("sources") or []
    if not (source_id or source_type):
        return sources[0] if sources else None
    type_hit = None
    for s in sources:
        if source_id and s.get("id") == source_id:
            return s
        if source_type and type_hit is None and s.get("type") == source_type:
            type_hit = s
    return None if source_id else type_hit


def source_browse_url(src, acct, repo, tag=""):
    if not src:
        return ""
    stype = src.get("type")
    q_acct = urllib.parse.quote(str(acct), safe="")
    q_repo = urllib.parse.quote(str(repo), safe="")
    q_tag = urllib.parse.quote(str(tag), safe="") if tag else ""
    if stype == "github_releases":
        web = src.get("download_base") or src.get("base") or ""
        return f"{web}/{q_acct}/{q_repo}/releases/tag/{q_tag}" if q_tag else f"{web}/{q_acct}/{q_repo}/releases"
    if stype == "flat_http":
        base = src.get("base") or ""
        return f"{base}/{q_acct}/{q_repo}/{q_tag}/README.md" if q_tag else f"{base}/{q_acct}/{q_repo}/index.json"
    return ""


def catalog_mirror_urls(sources_cfg, src, acct, repo):
    rk, slug = f"{acct}/{repo}", f"{acct}_{repo}"
    cands = [tmpl.replace("{repo}", rk).replace("{repo_slug}", slug) for tmpl in (sources_cfg or {}).get("catalog_mirrors") or []]
    if src and src.get("type") == "flat_http" and src.get("base"):
        cands.append(f"{src['base']}/{rk}/index.json")
    return list(dict.fromkeys(u for u in cands if u))


def _gh_api_get(src, endpoint, *, timeout=15, token="", retry_on=(401, 403, 404)):
    """Fetch JSON + Link header from a github_releases source's API base (gzip-encoded, unauthenticated retry on retry_on)."""
    if not src or not src.get("base"):
        raise RuntimeError("No github_releases source configured in sources.json")
    url = f"{src['base']}/{str(endpoint or '').lstrip('/')}"
    tokens = (token, "") if token else ("",)
    last_exc = None
    for idx, tok_val in enumerate(tokens):
        hdrs = _gh_headers(tok_val)
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read()
                if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                    raw = gzip.decompress(raw)
                return json.loads(raw.decode("utf-8", errors="replace")), resp.headers.get("Link", "")
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if idx == 0 and len(tokens) > 1 and exc.code in retry_on:
                continue
            break
        except Exception as exc:
            last_exc = exc
            break
    raise last_exc


def fetch_gh_issues(repo=FDH_REPO, gh_src=None, token=""):
    out = {
        "online": False, "open_total": 0, "need_review": [],
        "in_progress": [], "waiting_count": 0, "closed_recent": [], "error": "",
    }
    try:
        raw_open, _ = _gh_api_get(gh_src, f"repos/{repo}/issues?state=open&per_page=100", token=token)
        open_iss = [i for i in raw_open if "pull_request" not in i]
        out["open_total"] = len(open_iss)
        for i in open_iss:
            lbls = {l["name"] for l in i.get("labels", [])}
            rec = {"number": i["number"], "title": i["title"], "url": i["html_url"], "updated": i["updated_at"][:16].replace("T", " ")}
            if "need review" in lbls:
                out["need_review"].append(rec)
            elif "in progress" in lbls:
                out["in_progress"].append(rec)
            elif "waiting for data" in lbls:
                out["waiting_count"] += 1
        out["online"] = True

        raw_closed, _ = _gh_api_get(gh_src, f"repos/{repo}/issues?state=closed&sort=updated&direction=desc&per_page=15", token=token)
        closed_iss = [i for i in raw_closed if "pull_request" not in i]
        out["closed_recent"] = [
            {
                "number": i["number"], "title": i["title"], "url": i["html_url"],
                "closed_at": (i.get("closed_at") or i.get("updated_at") or "")[:16].replace("T", " "),
            }
            for i in closed_iss[:12]
        ]
    except Exception as exc:
        out["error"] = str(exc)[:140]
    return out


def _classify_asset_ext(name):
    nl = (name or "").lower()
    for ext, exts in _ASSET_EXT_RULES:
        if nl.endswith(exts):
            return ext
    return "meta"


def _extract_subject_prefix(name):
    nm = name or ""
    nl = nm.lower()
    if not nl.endswith("z") or nl.endswith((".db.fz", ".dz")):
        return ""
    seps = [i for i in (nm.find("_"), nm.find(".")) if i > 0]
    return nm[:min(seps)] if seps else nm


def _norm_ds_id(acct, repo, tag):
    return f"{acct}/{repo}/{_SPLIT_TAG_RE.sub('', str(tag or '').strip())}"


def _data_file_count(sm):
    return sum(sm[k] for k in _DATA_EXTS) if sm else 0


def _fetch_repo_catalog_raw(sources_cfg, acct, repo, src=None, *, timeout=18):
    last_err = None
    for url in catalog_mirror_urls(sources_cfg, src, acct, repo):
        try:
            data = json.loads(fetch_url_text(url, timeout=timeout))
            if isinstance(data, dict) and isinstance(data.get("tags"), list):
                return data, None
        except Exception as exc:
            last_err = exc
    return None, last_err


def _fetch_gh_release_assets(gh_src, acct, repo, rel, *, token="", timeout=15, max_pages=100, workers=12):
    """Return full asset list for a GitHub release, paginating per_page=100 only on legacy 30/100 inline caps."""
    assets = list(rel.get("assets") or [])
    rel_id = rel.get("id")
    if not (rel_id and len(assets) in (30, 100)):
        return assets
    base_ep = f"repos/{acct}/{repo}/releases/{rel_id}/assets?per_page=100&page="
    p1, link = _gh_api_get(gh_src, f"{base_ep}1", timeout=timeout, token=token)
    if isinstance(p1, list):
        assets = list(p1)
    m = re.search(r'[?&]page=(\d+)>;\s*rel="last"', link or "")
    last_pg = min(max_pages, int(m.group(1))) if m else 1
    if last_pg <= 1:
        return assets
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(workers, last_pg - 1)) as ex:
        for pg_data, _ in ex.map(lambda pg: _gh_api_get(gh_src, f"{base_ep}{pg}", timeout=timeout, token=token), range(2, last_pg + 1)):
            if isinstance(pg_data, list):
                assets.extend(pg_data)
    return assets


def _summarize_catalog_assets(sources_cfg, gh_src, tok, qc_datasets):
    """Fetch repo index.json catalogs in parallel to compute exact per-dataset, per-source storage stats."""
    valid_set = {s["id"] for s in (sources_cfg.get("sources") or []) if s.get("id")}
    flat_src = find_source(sources_cfg, source_type="flat_http")
    repo_ids = list(dict.fromkeys(
        [r["id"] for r in (sources_cfg.get("repos") or []) if "/" in str(r.get("id") or "")]
        + [d["repo_key"] for d in qc_datasets if "/" in str(d.get("repo_key") or "")]
    ))

    def _new_stat():
        return {"f": 0, "b": 0, "fz": 0, "sz": 0, "nii": 0, "dz": 0, "subjs": set()}

    def _add_stat(rec, nm, sz, ext=None, subj=None):
        rec["f"] += 1
        rec["b"] += sz
        k = _classify_asset_ext(nm) if ext is None else ext
        if k in rec:
            rec[k] += 1
        s = _extract_subject_prefix(nm) if subj is None else subj
        if s:
            rec["subjs"].add(s)

    def _fetch_repo_gh(rk):
        acct, repo = rk.split("/", 1)
        rels, seen_tags, pg, incomplete = [], set(), 1, False
        while pg <= 30:
            try:
                data, link = _gh_api_get(gh_src, f"repos/{acct}/{repo}/releases?per_page=15&page={pg}", timeout=22, token=tok, retry_on=(401, 403))
            except Exception:
                incomplete = True
                break
            if not isinstance(data, list) or not data:
                break
            for r in data:
                tn = str(r.get("tag_name") or "").strip()
                if tn and tn not in seen_tags:
                    seen_tags.add(tn)
                    rels.append(r)
            if 'rel="next"' not in (link or ""):
                break
            pg += 1
        return rels, seen_tags, incomplete

    # Stream/summarize each repo's index.json immediately as it completes to avoid holding all raw catalogs in RAM
    raw_stats = collections.defaultdict(lambda: collections.defaultdict(_new_stat))
    repo_tags = {}
    omitted_gh_fz = set()
    gh_sid = gh_src["id"] if gh_src else ""
    cat_gh_rels = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as ex:
        cat_futs = {ex.submit(_fetch_repo_catalog_raw, sources_cfg, *rk.split("/", 1), flat_src): rk for rk in repo_ids}
        gh_futs = {rk: ex.submit(_fetch_repo_gh, rk) for rk in repo_ids} if (gh_src and tok) else {}
        for fut in concurrent.futures.as_completed(list(cat_futs)):
            rk = cat_futs.pop(fut)
            cat = fut.result()[0]
            if not cat:
                continue
            r_tags = repo_tags.setdefault(rk, {})
            for entry in cat.get("tags") or []:
                raw_tag = str(entry.get("tag_name") or "").strip()
                btag = _SPLIT_TAG_RE.sub("", raw_tag)
                if not btag:
                    continue
                r_tags[raw_tag] = None
                nid = f"{rk}/{btag}"
                ds_smap = raw_stats[nid]
                tag_has_gh = False
                for a in entry.get("assets") or []:
                    present = {m for m in (a.get("mirrors") or []) if m in valid_set}
                    present.update(k for k, v in (a.get("urls") or {}).items() if v and k in valid_set)
                    if not present:
                        continue
                    if gh_sid and gh_sid in present:
                        tag_has_gh = True
                    nm = a.get("name") or ""
                    sz = int(a.get("size") or 0)
                    ext = _classify_asset_ext(nm)
                    subj = _extract_subject_prefix(nm)
                    if gh_sid and ext == "fz" and gh_sid not in present:
                        omitted_gh_fz.add(nid)
                    for sid in present:
                        _add_stat(ds_smap[sid], nm, sz, ext, subj)
                if tag_has_gh:
                    cat_gh_rels[rk] = cat_gh_rels.get(rk, 0) + 1
        gh_repos = {rk: fut.result() for rk, fut in gh_futs.items()}

    # Merge live GitHub Releases stats (index.json omits "github" mirrors whenever OSN has a newer .fz size)
    gh_releases_cnt = 0
    def _merge_gh_stat(nid, rec, allow_equal):
        if not (rec and rec["f"] > 0):
            return
        prev = raw_stats.setdefault(nid, {}).get(gh_sid)
        if not prev or (rec["f"] >= prev["f"] if allow_equal else rec["f"] > prev["f"]) or rec["fz"] > prev["fz"]:
            raw_stats[nid][gh_sid] = rec

    if gh_src and tok:
        # For any repo whose paginated releases list hit a GitHub stream cut, fetch only its remaining tags directly
        missing_tags = []
        for rk, (rels, seen_tags, incomplete) in gh_repos.items():
            if not incomplete:
                continue
            acct, repo = rk.split("/", 1)
            for pt in repo_tags.get(rk) or []:
                if pt not in seen_tags:
                    missing_tags.append((rk, acct, repo, pt))

        if 0 < len(missing_tags) <= 60:
            def _fetch_one_tag(item):
                rk, acct, repo, pt = item
                try:
                    rel, _ = _gh_api_get(gh_src, f"repos/{acct}/{repo}/releases/tags/{urllib.parse.quote(pt, safe='')}", timeout=15, token=tok, retry_on=(401, 403))
                    return rk, rel
                except Exception:
                    return rk, None

            with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
                for rk, rel in ex.map(_fetch_one_tag, missing_tags):
                    if rel and rel.get("tag_name"):
                        rels, seen_tags, _inc = gh_repos[rk]
                        tn = str(rel["tag_name"]).strip()
                        if tn not in seen_tags:
                            seen_tags.add(tn)
                            rels.append(rel)

        for rk, (rels, _seen, incomplete) in gh_repos.items():
            acct, repo = rk.split("/", 1)
            repo_ds = collections.defaultdict(_new_stat)
            for rel in rels:
                btag = _SPLIT_TAG_RE.sub("", str(rel.get("tag_name") or "").strip())
                if not btag:
                    continue
                rec = repo_ds[f"{rk}/{btag}"]
                for a in _fetch_gh_release_assets(gh_src, acct, repo, rel, token=tok, timeout=12, workers=6):
                    _add_stat(rec, a.get("name") or "", int(a.get("size") or 0))
            gh_releases_cnt += len(rels) if rels else cat_gh_rels.get(rk, 0)
            for nid, rec in repo_ds.items():
                _merge_gh_stat(nid, rec, allow_equal=not incomplete)
    else:
        gh_releases_cnt = sum(cat_gh_rels.values())
        if gh_src:
            # Unauthenticated fallback: backfill at most 24 datasets to stay within 60 req/hr
            backfill = [
                (nid, *nid.split("/", 2))
                for nid in list(dict.fromkeys([_norm_ds_id(d["account"], d["repo"], d["tag"]) for d in qc_datasets] + list(raw_stats.keys())))
                if nid.count("/") == 2 and (nid in omitted_gh_fz or _data_file_count(raw_stats.get(nid, {}).get(gh_sid)) == 0)
            ][:24]

            def _check_gh_tag(item):
                nid, acct, repo, tag = item
                try:
                    rel, _ = _gh_api_get(gh_src, f"repos/{acct}/{repo}/releases/tags/{urllib.parse.quote(tag, safe='')}", timeout=12, retry_on=())
                    rec = _new_stat()
                    for a in _fetch_gh_release_assets(gh_src, acct, repo, rel, timeout=12, workers=6):
                        _add_stat(rec, a.get("name") or "", int(a.get("size") or 0))
                    return nid, rec
                except Exception:
                    return nid, None

            if backfill:
                with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
                    for nid, rec in ex.map(_check_gh_tag, backfill):
                        _merge_gh_stat(nid, rec, allow_equal=False)

    compact = {}
    for ds_id, smap in raw_stats.items():
        out = {
            sid: {"n": len(rec["subjs"]), "f": rec["f"], "b": rec["b"], **{k: rec[k] for k in _DATA_EXTS}}
            for sid, rec in smap.items() if rec["f"] > 0
        }
        if out:
            compact[ds_id] = out
    return compact, gh_releases_cnt


_QC_TSV_CACHE = {}
_QC_TSV_LOCK = threading.Lock()


def fetch_fdh_universe(extra_mirrors=()):
    """Fetch sources.json + qc-data TSV assets + repo catalogs + FDH issues in parallel and assemble the FDH Universe model."""
    t0 = time.time()
    sources_cfg = fetch_sources_config(timeout=15, extra_mirrors=extra_mirrors)
    fdh_repo = str(sources_cfg.get("repo") or FDH_REPO).strip() or FDH_REPO
    qc_tag = str(sources_cfg.get("qc_tag") or QC_RELEASE_TAG).strip() or QC_RELEASE_TAG
    gh_src = find_source(sources_cfg, source_type="github_releases")
    tok = _load_gh_pat()
    rel, _ = _gh_api_get(gh_src, f"repos/{fdh_repo}/releases/tags/{qc_tag}", timeout=20, token=tok)
    assets = rel.get("assets", [])
    qc_updated = _fmt_ts(rel.get("published_at"))

    def _download_one(item):
        asset, parsed = item
        acct, repo, tag = parsed
        try:
            stats = parse_qc_tsv(fetch_url_text(asset.get("browser_download_url", ""), timeout=18))
        except Exception:
            return None
        if stats.get("samples", 0) <= 0:
            return None
        return {
            "id": f"{acct}/{repo}/{tag}",
            "account": acct, "repo": repo, "repo_key": f"{acct}/{repo}", "tag": tag,
            "domain": classify_domain(repo),
            "samples": stats["samples"], "res_mm": stats.get("res_mm"),
            "dwi_vols": stats.get("dwi_vols"), "max_b": stats.get("max_b"),
            "contrast": stats.get("contrast"), "ndc": stats.get("ndc"),
            "ndc_masked": stats.get("ndc_masked"), "outliers": stats.get("outliers", 0),
        }

    parsed_assets = [(a, p) for a in assets if (p := parse_qc_filename(a.get("name", "")))]
    qc_stubs = [
        {"account": p[0], "repo": p[1], "repo_key": f"{p[0]}/{p[1]}", "tag": p[2]}
        for _, p in parsed_assets
    ]
    def _asset_key(asset):
        return (
            fdh_repo,
            qc_tag,
            str(asset.get("browser_download_url") or asset.get("name") or ""),
            asset.get("id") or "",
            str(asset.get("updated_at") or rel.get("published_at") or ""),
            int(asset.get("size") or 0),
        )

    keyed_assets = [(_asset_key(a), (a, p)) for a, p in parsed_assets]
    live_keys = {k for k, _ in keyed_assets}
    with _QC_TSV_LOCK:
        for k in list(_QC_TSV_CACHE):
            if k not in live_keys:
                _QC_TSV_CACHE.pop(k, None)
        hits = {k: _QC_TSV_CACHE[k] for k, _ in keyed_assets if k in _QC_TSV_CACHE}
    to_fetch = [(k, item) for k, item in keyed_assets if k not in hits]

    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        gh_fut = ex.submit(fetch_gh_issues, fdh_repo, gh_src, tok)
        cat_fut = ex.submit(_summarize_catalog_assets, sources_cfg, gh_src, tok, qc_stubs)
        if to_fetch:
            fetched = {}
            for (k, _item), res in zip(to_fetch, ex.map(_download_one, [it for _, it in to_fetch])):
                if res:
                    fetched[k] = res
            if fetched:
                with _QC_TSV_LOCK:
                    for k, rec in fetched.items():
                        _QC_TSV_CACHE[k] = {**rec}
                hits.update(fetched)
        datasets = [{**hits[k]} for k, _ in keyed_assets if k in hits]
        gh_issues = gh_fut.result()
        cat_stats, gh_rel_cnt = cat_fut.result()
    seen_norm = set()
    for d in datasets:
        norm_id = _norm_ds_id(d["account"], d["repo"], d["tag"])
        seen_norm.add(norm_id)
        smap = cat_stats.get(norm_id) or cat_stats.get(d["id"])
        if smap:
            d["src"] = smap
    for ds_id, smap in cat_stats.items():
        if ds_id in seen_norm or not any(_data_file_count(v) > 0 for v in smap.values()):
            continue
        parts = ds_id.split("/", 2)
        if len(parts) != 3:
            continue
        acct, repo, tag = parts
        best_n = max((v["n"] for v in smap.values()), default=0)
        best_f = max((_data_file_count(v) for v in smap.values()), default=1)
        datasets.append({
            "id": ds_id, "account": acct, "repo": repo, "repo_key": f"{acct}/{repo}", "tag": tag,
            "domain": classify_domain(repo), "samples": best_n or best_f,
            "res_mm": None, "dwi_vols": None, "max_b": None,
            "contrast": None, "ndc": None, "ndc_masked": None, "outliers": 0, "src": smap,
        })
    datasets.sort(key=lambda d: (-d["samples"], d["id"]))

    # Single-pass aggregation across all configured sources, domains, physics & repos
    sids = [s["id"] for s in (sources_cfg.get("sources") or []) if s.get("id")]
    source_totals = {
        sid: {
            "repos": 0, "datasets": 0, "samples": 0, "files": 0, "bytes": 0,
            **{k: 0 for k in _DATA_EXTS}, "fz_datasets": 0, "sz_datasets": 0, "nii_datasets": 0,
        }
        for sid in sids
    }
    src_repos = {sid: set() for sid in sids}
    src_accts = {sid: set() for sid in sids}
    repo_map = {}
    org_totals = {str(k).strip().lower(): 0 for k in (sources_cfg.get("accounts") or {}) if k}
    dom_samples = {"human": 0, "disease": 0, "animal": 0}
    dom_datasets = {"human": 0, "disease": 0, "animal": 0}
    phys = {k: 0 for k in ("res_hi", "res_mid", "res_lo", "b_ultra", "b_multi", "b_std", "ndc_hi", "ndc_mid", "ndc_lo")}

    for d in datasets:
        dsrc = d.get("src") or {}
        in_tot = _counts_toward_totals(d["account"], d["repo"])
        for sid, sm in dsrc.items():
            st_acc = source_totals.get(sid)
            if not (st_acc and _data_file_count(sm) > 0):
                continue
            src_accts[sid].add(d["account"])
            st_acc["files"] += sm["f"]
            st_acc["bytes"] += sm["b"]
            for k in _DATA_EXTS:
                st_acc[k] += sm[k]
            if in_tot:
                src_repos[sid].add(d["repo_key"])
                st_acc["datasets"] += 1
                st_acc["samples"] += d["samples"]
                for k in ("fz", "sz", "nii"):
                    if sm[k] > 0:
                        st_acc[f"{k}_datasets"] += 1

        dom = d["domain"]
        if in_tot:
            dom_samples[dom] += d["samples"]
            dom_datasets[dom] += 1
            if d["res_mm"] is not None:
                phys["res_hi" if d["res_mm"] <= 1.55 else ("res_mid" if d["res_mm"] <= 2.25 else "res_lo")] += 1
            if d["max_b"] is not None:
                phys["b_ultra" if d["max_b"] >= 3000 else ("b_multi" if d["max_b"] >= 1500 else "b_std")] += 1
            if d["ndc"] is not None:
                phys["ndc_hi" if d["ndc"] >= 0.90 else ("ndc_mid" if d["ndc"] >= 0.80 else "ndc_lo")] += 1
        ok = classify_org(d["account"])
        org_totals[ok] = org_totals.get(ok, 0) + d["samples"]

        rk = d["repo_key"]
        rm = repo_map.get(rk)
        if rm is None:
            rm = {
                "key": rk, "account": d["account"], "repo": d["repo"], "domain": dom,
                "samples": 0, "ndc_vals": [], "res_vals": [], "b_vals": [],
                "datasets": [],
            }
            repo_map[rk] = rm
        rm["samples"] += d["samples"]
        for src_k, dst in (("ndc", "ndc_vals"), ("res_mm", "res_vals"), ("max_b", "b_vals")):
            if d[src_k] is not None:
                rm[dst].append(d[src_k])
        rm["datasets"].append(d)

    for sid, st_acc in source_totals.items():
        st_acc["repos"] = len(src_repos[sid])

    storage_info = dict(_DEFAULT_STORAGE)
    flat_src = find_source(sources_cfg, source_type="flat_http")
    lim = parse_float(flat_src.get("limit_tb")) if flat_src else None
    if lim and lim > 0:
        storage_info["osn_limit_tb"] = lim
    flat_st = source_totals.get(flat_src["id"]) if flat_src else None
    if flat_st and flat_st["files"] > 0:
        storage_info["osn_used_tb"] = round(flat_st["bytes"] / _TIB, 2)
        storage_info["osn_files"] = flat_st["files"]
    gh_sid = gh_src["id"] if gh_src else ""
    gh_st = source_totals.get(gh_sid)
    if gh_st and gh_st["files"] > 0:
        storage_info["gh_assets"] = gh_st["files"]
        storage_info["gh_used_tb"] = round(gh_st["bytes"] / _TIB, 2)
        if gh_rel_cnt > 0:
            storage_info["gh_releases"] = gh_rel_cnt
        storage_info["gh_accounts"] = len(src_accts[gh_sid])

    repos = []
    for rm in repo_map.values():
        repos.append({
            "key": rm["key"], "account": rm["account"], "repo": rm["repo"], "domain": rm["domain"],
            "samples": rm["samples"], "dataset_count": len(rm["datasets"]),
            "med_ndc": round(statistics.median(rm["ndc_vals"]), 3) if rm["ndc_vals"] else None,
            "med_res": round(statistics.median(rm["res_vals"]), 2) if rm["res_vals"] else None,
            "med_b": int(round(statistics.median(rm["b_vals"]))) if rm["b_vals"] else None,
            "top_tags": [x["tag"] for x in rm["datasets"][:6]],
            "datasets": [
                {k: x[k] for k in ("id", "tag", "samples", "res_mm", "max_b", "ndc", "dwi_vols")}
                for x in rm["datasets"]
            ],
        })
    repos.sort(key=lambda r: (-r["samples"], r["key"]))

    return {
        "updated_at": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "qc_release_updated": qc_updated,
        "fetch_seconds": round(time.time() - t0, 1),
        "syncing": False,
        "sources_url": SOURCES_JSON_URL,
        "fdh_repo": fdh_repo,
        "qc_tag": qc_tag,
        "sources_config": sources_cfg,
        "source_totals": source_totals,
        "totals": {
            "samples": sum(dom_samples.values()),
            "datasets": sum(dom_datasets.values()),
            "repos": sum(1 for r in repos if _counts_toward_totals(r["account"], r["repo"])),
            "human_samples": dom_samples["human"], "disease_samples": dom_samples["disease"], "animal_samples": dom_samples["animal"],
            "human_datasets": dom_datasets["human"], "disease_datasets": dom_datasets["disease"], "animal_datasets": dom_datasets["animal"],
            "excluded_from_totals": ["data-harmonized/*", "data-others/atlas"],
        },
        "orgs": org_totals,
        "physics": phys,
        "repos": repos,
        "datasets": datasets,
        "github": gh_issues,
        "storage": storage_info,
        "error": "",
    }


def write_static_json(out_json_path: str) -> dict:
    data = fetch_fdh_universe()
    compact_repos = [
        {**r, "datasets": [d["id"] if isinstance(d, dict) else d for d in r.get("datasets", [])]}
        for r in data.get("repos", [])
    ]
    slim = {
        **{
            k: data.get(k, "" if k in ("updated_at", "qc_release_updated", "sources_url", "fdh_repo", "qc_tag") else {})
            for k in ("updated_at", "qc_release_updated", "sources_url", "fdh_repo", "qc_tag", "sources_config", "source_totals", "totals", "orgs", "physics", "storage", "github")
        },
        "repos": compact_repos,
        "datasets": data.get("datasets", []),
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_json_path)), exist_ok=True)
    with open(out_json_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump(slim, f, separators=(",", ":"))
    return slim


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Build static assets/fdh_universe.json snapshot")
    ap.add_argument("--out", required=True, help="Output JSON path (e.g. <Brain-Data>/assets/fdh_universe.json)")
    args = ap.parse_args()
    slim = write_static_json(args.out)
    print(f"[fdh] Wrote {args.out} ({os.path.getsize(args.out):,} bytes, {len(slim['datasets'])} datasets, {len(slim['repos'])} repos)")
