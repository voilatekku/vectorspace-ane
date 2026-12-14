#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Verify a scrubbed history against its original.  Prints counts only, never values.

Usage:
    verify_history.py <original-repo-path> <scrubbed-bare-repo-path> [--gitleaks-config FILE]
                      [--commit-map FILE]

--commit-map defaults to <scrubbed>/filter-repo/commit-map (written by git-filter-repo). For a scrubbed
repository cloned from a bundle, pass ../commit-maps/<repo>.commit-map.txt instead.

Checks
  - same number of commits (total and per branch), identical multiset of
    (author date, committer date) pairs, identical first/last dates;
  - the commit map written by git-filter-repo is a bijection that preserves the
    parent relation and both dates of every commit;
  - exactly one author/committer identity remains;
  - `git fsck --full --strict` is clean;
  - `git log -p --all` contains no credential pattern, personal path, e-mail
    address, device identifier or personal name (the sensitive literals are derived
    from the ORIGINAL repository at run time and are never printed);
  - no path of a deleted category exists in any commit;
  - gitleaks over the whole history (default rules, and with the documented
    allow-list of examined false positives if a config is given).
"""
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scrub_history import Secrets, DELETE_SUFFIXES, DELETE_DIR_PARTS, DELETE_PREFIXES, NEUTRAL_EMAIL  # noqa: E402


def git(repo, *args):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True).stdout


def refs_as_branches(repo):
    """branch name -> sha, treating refs/remotes/origin/X as branch X."""
    out = {}
    for line in git(repo, "for-each-ref", "--format=%(refname) %(objectname)").decode().splitlines():
        ref, sha = line.split()
        if ref.startswith("refs/heads/"):
            out[ref[len("refs/heads/"):]] = sha
        elif ref.startswith("refs/remotes/") and not ref.endswith("/HEAD"):
            out.setdefault(ref.split("/", 3)[3], sha)
    return out


def main():
    orig, scrub = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    cfg = sys.argv[sys.argv.index("--gitleaks-config") + 1] if "--gitleaks-config" in sys.argv else None
    cmap_file = (sys.argv[sys.argv.index("--commit-map") + 1] if "--commit-map" in sys.argv
                 else os.path.join(scrub, "filter-repo", "commit-map"))
    res = {"repo": os.path.basename(scrub)}
    ok = True

    # ---- commits and dates -------------------------------------------------
    def dates(repo, rev="--all"):
        return sorted(git(repo, "log", rev, "--format=%aI %cI").decode().split("\n")[:-1])
    do, ds = dates(orig), dates(scrub)
    res["commits_original"], res["commits_scrubbed"] = len(do), len(ds)
    res["date_pairs_identical"] = do == ds
    adates = sorted(x.split()[0] for x in ds)
    res["first_author_date"], res["last_author_date"] = adates[0], adates[-1]
    bo, bs = refs_as_branches(orig), refs_as_branches(scrub)
    res["branches"] = {}
    for b in sorted(set(bo) | set(bs)):
        no = int(git(orig, "rev-list", "--count", bo[b])) if b in bo else None
        ns = int(git(scrub, "rev-list", "--count", bs[b])) if b in bs else None
        d = sorted(git(scrub, "log", bs[b], "--format=%aI").decode().split()) if b in bs else [None]
        res["branches"][b] = {"commits_original": no, "commits_scrubbed": ns, "first": d[0], "last": d[-1],
                              "head_original": bo.get(b, "")[:7], "head_scrubbed": bs.get(b, "")[:7]}
        ok &= no == ns
    ok &= do == ds

    # ---- commit map --------------------------------------------------------
    cmap = {}
    with open(cmap_file) as f:
        next(f)
        for line in f:
            o, n = line.split()
            cmap[o] = n
    def meta(repo):
        out = {}
        for line in git(repo, "log", "--all", "--format=%H|%P|%aI|%cI|%T").decode().splitlines():
            h, p, a, c, t = line.split("|")
            out[h] = (p.split(), a, c, t)
        return out
    mo, ms = meta(orig), meta(scrub)
    bij = set(cmap) == set(mo) and set(cmap.values()) == set(ms) and len(set(cmap.values())) == len(cmap)
    struct = bij and all([cmap[p] for p in mo[h][0]] == ms[cmap[h]][0] and mo[h][1:3] == ms[cmap[h]][1:3] for h in mo)
    res["commit_map_bijective"] = bij
    res["parents_and_dates_preserved_per_commit"] = struct
    res["commits_with_unchanged_tree"] = sum(mo[h][3] == ms[cmap[h]][3] for h in mo) if bij else None
    ok &= bij and struct

    # ---- identities --------------------------------------------------------
    ids_o = set(git(orig, "log", "--all", "--format=%an <%ae>%n%cn <%ce>").split(b"\n")) - {b""}
    ids_s = set(git(scrub, "log", "--all", "--format=%an <%ae>%n%cn <%ce>").split(b"\n")) - {b""}
    res["distinct_identities_original"] = len(ids_o)
    res["distinct_identities_scrubbed"] = len(ids_s)
    res["only_neutral_identity"] = ids_s == {b"voilatekku <" + NEUTRAL_EMAIL + b">"}
    ok &= res["only_neutral_identity"]

    # ---- fsck --------------------------------------------------------------
    p = subprocess.run(["git", "-C", scrub, "fsck", "--full", "--strict", "--no-dangling"], capture_output=True)
    res["fsck_exit"], res["fsck_output_lines"] = p.returncode, len((p.stdout + p.stderr).strip().splitlines())
    p2 = subprocess.run(["git", "-C", scrub, "fsck", "--full", "--unreachable"], capture_output=True)
    res["unreachable_objects"] = len([l for l in p2.stdout.splitlines() if l.startswith(b"unreachable")])
    ok &= p.returncode == 0 and res["fsck_output_lines"] == 0 and res["unreachable_objects"] == 0

    # ---- full-history grep (counts only) -----------------------------------
    sec = Secrets(orig)
    patch = git(scrub, "log", "-p", "--all", "--format=commit %H%n%an <%ae>%n%cn <%ce>%n%B")
    res["log_p_bytes"] = len(patch)
    pats = {
        "hf_[A-Za-z0-9]{20,}": rb"hf_[A-Za-z0-9]{20,}",
        "ghp_": rb"ghp_[A-Za-z0-9]{10,}",
        "github_pat_": rb"github_pat_[A-Za-z0-9_]{10,}",
        "gho_/ghs_/ghu_/ghr_": rb"gh[osur]_[A-Za-z0-9]{10,}",
        "private key block": rb"-----BEGIN [A-Z ]*PRIVATE KEY-----",
        "/Users/<x> other than /Users/USER/": rb"/Users/(?!USER/)",
        "escaped \\/Users\\/<x> other than USER": rb"\\/Users\\/(?!USER\\/)",
        "/Volumes/<x> other than /Volumes/VOLUME/": rb"/Volumes/(?!VOLUME/)",
        "/var/folders/<x> other than placeholder": rb"/var/folders/(?!XX/XXXXXXXX)",
        "@gmail": rb"(?i)@gmail",
        "e-mail address other than the neutral one": rb"[A-Za-z0-9._%+\-]+@(?!users\.noreply\.github\.com)[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.(?:com|net|org|jp|io|me|edu|dev|ai|co)\b",
        "xcuserdata as a tracked path": rb"(?m)^diff --git a/.*xcuserdata",
        "xcuserdata mentioned in file content, e.g. a .gitignore rule (informational)": rb"(?m)^[+-](?![+-]).*xcuserdata",
        "mobileconfig": rb"mobileconfig",
        ".DS_Store as a tracked path": rb"(?m)^diff --git a/.*\.DS_Store",
        "DEVELOPMENT_TEAM with a value": rb"DEVELOPMENT_TEAM = [A-Z0-9]{4,}",
        "serialNumber/deviceID/displayName with a value": rb'"(?:serialNumber|deviceID|displayName)"\s*:\s*"(?!\*\*\*REMOVED\*\*\*")',
        "Created by <someone else>": rb"Created by (?!voilatekku on )[^\n]{1,60}? on \d",
        "***REMOVED*** markers (informational)": rb"\*\*\*REMOVED\*\*\*",
    }
    res["grep_counts"] = {k: len(re.findall(v, patch)) for k, v in pats.items()}
    res["grep_counts"]["device literals from original (serials, device IDs, device names)"] = (
        len(sec.literal_rx.findall(patch)) if sec.literal_rx else 0)
    res["grep_counts"]["personal-name tokens from original identities/paths (case-insensitive)"] = (
        len(sec.name_rx.findall(patch)) if sec.name_rx else 0)
    res["grep_counts"]["original e-mail addresses"] = sum(patch.count(e) for e in sec.emails if e != NEUTRAL_EMAIL)
    res["grep_counts"]["personal voice transcript"] = sum(patch.count(t) for t in sec.voice_transcripts)
    must_be_zero = [k for k in res["grep_counts"] if "informational" not in k]
    res["grep_all_zero"] = all(res["grep_counts"][k] == 0 for k in must_be_zero)
    ok &= res["grep_all_zero"]

    # ---- deleted path categories -------------------------------------------
    bad = 0
    names = set()
    for c in git(scrub, "rev-list", "--all").split():
        names.update(git(scrub, "ls-tree", "-r", "--name-only", c.decode()).split(b"\n"))
    for n in names:
        base = n.rsplit(b"/", 1)[-1]
        if (base == b".DS_Store" or n.lower().endswith(DELETE_SUFFIXES) or any(p in n for p in DELETE_DIR_PARTS)
                or n.startswith(DELETE_PREFIXES) or base in sec.voice_json_names
                or (sec.name_rx is not None and sec.name_rx.search(n))):
            bad += 1
    res["distinct_paths_in_history"] = len(names - {b""})
    res["paths_in_deleted_categories"] = bad
    objs = b"\n".join(l.split(b" ", 1)[0] for l in git(scrub, "rev-list", "--all", "--objects").splitlines()) + b"\n"
    chk = subprocess.run(["git", "-C", scrub, "cat-file", "--batch-check=%(objecttype) %(objectsize)"],
                         input=objs, capture_output=True, check=True).stdout.decode().splitlines()
    sizes = [int(l.split()[1]) for l in chk if l.startswith("blob")]
    res["blobs"], res["largest_blob_bytes"] = len(sizes), max(sizes)
    ok &= bad == 0

    # ---- gitleaks ----------------------------------------------------------
    def leaks(extra):
        rp = os.path.join(os.environ.get("TMPDIR", "/tmp"), "gitleaks-%d.json" % os.getpid())
        p = subprocess.run(["gitleaks", "git", scrub, "--no-banner", "--redact=100", "--log-opts=--all",
                            "--report-format", "json", "--report-path", rp] + extra, capture_output=True)
        found = json.load(open(rp))
        os.remove(rp)
        by = {}
        for x in found:
            k = "%s in %s" % (x["RuleID"], x["File"])
            by[k] = by.get(k, 0) + 1
        return {"exit": p.returncode, "findings": len(found), "by_rule_and_file": by}
    res["gitleaks_default_rules"] = leaks([])
    if cfg:
        res["gitleaks_with_documented_allowlist"] = leaks(["--config", cfg])
        ok &= res["gitleaks_with_documented_allowlist"]["findings"] == 0
    res["ALL_CHECKS_PASSED"] = bool(ok)
    print(json.dumps(res, indent=1))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
