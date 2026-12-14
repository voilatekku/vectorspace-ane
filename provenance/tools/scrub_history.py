#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Scrub one private development repository into a publishable history.

Usage:
    scrub_history.py <original-repo-path> <output-bare-repo-path>

What it does (see ../README.md and ../../PROVENANCE.md for the rationale):

  1. `git clone --mirror --no-local` of the original (the original is never modified);
     remote-tracking refs are turned into local branches (e.g. origin/old-main ->
     old-main) and the remote is removed.
  2. Runs git-filter-repo (used as a library) with
       - a filename filter that deletes configuration profiles, the personal
         voice-profile JSON, xcuserdata/, .DS_Store, audio files, model-weight
         formats and a vendored third-party tokenizer directory from all history;
       - a blob filter that replaces credentials, device identifiers, personal
         paths, personal names and one personal voice profile embedded in notebook
         output;
       - a commit filter that rewrites every author/committer identity to one
         neutral identity and removes personal names from commit messages.
     Commit and author dates, commit messages (apart from name removal), parents
     and the number of commits are preserved (`--prune-empty never`).

Every sensitive literal (names, e-mail addresses, serial numbers, device IDs, the
voice-profile signature) is DERIVED AT RUN TIME from the original repository and is
never written to disk or printed.  This file therefore contains no personal data.
"""
import contextlib
import importlib.machinery
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys

NEUTRAL_NAME = b"voilatekku"
NEUTRAL_EMAIL = b"voilatekku@users.noreply.github.com"
REMOVED = b"***REMOVED***"

# --------------------------------------------------------------------------- #
# generic rules (no personal data in them)
# --------------------------------------------------------------------------- #
TOKEN_RULES = [
    re.compile(rb"ghp_[A-Za-z0-9]{20,}"),
    re.compile(rb"github_pat_[A-Za-z0-9_]{20,}"),
    re.compile(rb"gh[osur]_[A-Za-z0-9]{20,}"),
    re.compile(rb"hf_[A-Za-z0-9]{20,}"),
]
PATH_RULES = [
    (re.compile(rb"/Users/[^/\"'\n\\]+(?=/)"), b"/Users/USER"),
    (re.compile(rb"\\/Users\\/[^\\/\"\n]+(?=\\/)"), rb"\/Users\/USER"),
    (re.compile(rb"/Volumes/[^/\"'\n\\]+(?=/)"), b"/Volumes/VOLUME"),
    (re.compile(rb"\\/Volumes\\/[^\\/\"\n]+(?=\\/)"), rb"\/Volumes\/VOLUME"),
    (re.compile(rb"/var/folders/[A-Za-z0-9_]{2}/[A-Za-z0-9_]+"), b"/var/folders/XX/XXXXXXXX"),
]
CREATED_BY = (re.compile(rb"Created by [^\n]{1,60}? on (?=\d)"), b"Created by " + NEUTRAL_NAME + b" on ")
DEV_TEAM = (re.compile(rb"(DEVELOPMENT_TEAM = )[A-Z0-9]{6,};"), rb'\1"";')
# Core ML performance reports written by Xcode: identifying fields of "deviceInfo"
REPORT_FIELDS = re.compile(rb'("(?:serialNumber|deviceID|displayName)"\s*:\s*")[^"]*(")')
# hosted-asset identifiers jotted down in a scratch note ("asset\n<uuid>\nmeta\n<uuid>")
ASSET_UUID = (re.compile(rb"(?m)^([A-Za-z][A-Za-z0-9]*\r?\n)[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}$"),
              rb"\g<1>00000000-0000-0000-0000-000000000000")
VOICE_REDACTION = b"[REDACTED: personal voice profile]\\n"

DELETE_SUFFIXES = (
    b".mobileconfig",
    b".wav", b".mp3", b".m4a", b".aiff", b".flac", b".ogg",
    b".safetensors", b".gguf", b".bin", b".pt", b".pth", b".ckpt", b".onnx",
    b".npy", b".npz", b".mlmodel", b".zip", b".tar", b".gz", b".xcuserstate",
)
DELETE_DIR_PARTS = (b"xcuserdata/", b".mlpackage/", b".mlmodelc/")
# third-party (gated) tokenizer/config files and Hugging Face cache metadata that
# were vendored for a while inside the Swift package
DELETE_PREFIXES = (b"Sources/VectorSpace/Models/meta-llama/",)


def load_filter_repo():
    exe = shutil.which("git-filter-repo")
    if exe is None:
        sys.exit("git-filter-repo not found on PATH")
    loader = importlib.machinery.SourceFileLoader("git_filter_repo", exe)
    spec = importlib.util.spec_from_loader("git_filter_repo", loader)
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    return mod


def git(repo, *args, text=False):
    return subprocess.run(["git", "-C", repo, *args], check=True, capture_output=True, text=text).stdout


def all_blobs(repo):
    """Yield (paths, data) for every blob reachable from any ref."""
    paths = {}
    for line in git(repo, "rev-list", "--all", "--objects").splitlines():
        parts = line.split(b" ", 1)
        if len(parts) == 2:
            paths.setdefault(parts[0], set()).add(parts[1])
    proc = subprocess.Popen(["git", "-C", repo, "cat-file", "--batch"], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    for sha, ps in paths.items():
        proc.stdin.write(sha + b"\n")
        proc.stdin.flush()
        header = proc.stdout.readline().split()
        data = proc.stdout.read(int(header[2]))
        proc.stdout.read(1)
        if header[1] == b"blob":
            yield ps, data
    proc.stdin.close()
    proc.wait()


class Secrets:
    """Sensitive literals derived from the original repository (kept in memory only)."""

    def __init__(self, repo):
        self.identities = set()          # (name, email) pairs of authors and committers
        self.name_tokens = set()         # personal-name tokens (>= 4 characters), lower-case bytes
        self.full_names = set()
        self.emails = set()
        self.device_literals = set()     # serial numbers, device IDs, device display names
        self.voice_transcripts = []      # transcripts of personal voice profiles
        self.voice_grams = set()         # 5-grams of the audio codes of personal voice profiles
        self.voice_json_names = set()    # basenames of personal voice-profile JSON files

        out = git(repo, "log", "--all", "--format=%an%x00%ae%x00%cn%x00%ce")
        for line in set(out.splitlines()):
            an, ae, cn, ce = line.split(b"\0")
            self.identities.update({(an, ae), (cn, ce)})
        for name, email in self.identities:
            self.emails.add(email)
            local = email.split(b"@")[0].split(b"+")[-1]
            if len(local) >= 4:
                self.name_tokens.add(local.lower())
            if b" " in name:
                self.full_names.add(name)
            for part in re.split(rb"[\s._\-]+", name):
                if len(part) >= 4:
                    self.name_tokens.add(part.lower())
        self.name_tokens.discard(NEUTRAL_NAME)

        created = re.compile(rb"Created by ([^\n]{1,60}?) on \d")
        home = re.compile(rb"/Users/([^/\"'\n\\\s]+)/")
        for paths, data in all_blobs(repo):
            for m in created.findall(data):
                if b" " in m:
                    self.full_names.add(m)
                for part in m.split():
                    if len(part) >= 4 and part.lower() not in (b"claude", NEUTRAL_NAME):
                        self.name_tokens.add(part.lower())
            for m in home.findall(data):
                if len(m) >= 4 and m.lower() not in (b"shared", b"user"):
                    self.name_tokens.add(m.lower())
            if b'"deviceInfo"' in data and b'"serialNumber"' in data:
                for m in re.finditer(rb'"(serialNumber|deviceID|displayName)"\s*:\s*"([^"]*)"', data):
                    if len(m.group(2)) >= 5:
                        self.device_literals.add(m.group(2))
        # a personal voice profile = speaker-profile JSON whose file name carries a personal name
        for paths, data in all_blobs(repo):
            for p in paths:
                base = p.rsplit(b"/", 1)[-1].lower()
                if base.endswith(b".json") and any(t in base for t in self.name_tokens):
                    self.voice_json_names.add(p.rsplit(b"/", 1)[-1])
                    try:
                        prof = json.loads(data)
                    except ValueError:
                        continue
                    if isinstance(prof, dict) and "words" in prof and "text" in prof:
                        self.voice_transcripts.append(prof["text"][:30].encode())
                        for w in prof["words"]:
                            c1 = w.get("c1", [])
                            for i in range(len(c1) - 4):
                                self.voice_grams.add(tuple(c1[i:i + 5]))
        self.name_rx = None
        toks = sorted(self.name_tokens | {n.lower() for n in self.full_names}, key=len, reverse=True)
        if toks:
            self.name_rx = re.compile(b"(?i)(" + b"|".join(re.escape(t) for t in toks) + b")")
        self.literal_rx = None
        lits = sorted(self.device_literals | self.emails - {NEUTRAL_EMAIL}, key=len, reverse=True)
        if lits:
            self.literal_rx = re.compile(b"(" + b"|".join(re.escape(t) for t in lits) + b")")


def make_callbacks(sec, stats):
    int_run = re.compile(r"(?<![\d.])(\d{1,4})(?![\d.])")
    json_string_line = re.compile(rb'^(\s*")(.*)("\s*,?\s*)$')

    def voice_hits(line):
        text = line.decode("utf-8", "replace")
        nums = [int(x) for x in re.findall(r"c1_(\d+)", text)] or [int(x) for x in int_run.findall(text)]
        grams = {tuple(nums[i:i + 5]) for i in range(len(nums) - 4)}
        return len(grams & sec.voice_grams)

    def scrub_voice(data):
        if not sec.voice_grams and not sec.voice_transcripts:
            return data
        if not any(t in data for t in sec.voice_transcripts) and b"create_speaker" not in data:
            return data
        out = []
        for line in data.split(b"\n"):
            hit = any(t in line for t in sec.voice_transcripts)
            if not hit and len(line) > 200 and (b"c1" in line) and voice_hits(line) >= 3:
                hit = True
            if hit:
                m = json_string_line.match(line)
                if m is None:
                    raise RuntimeError("personal voice-profile data found outside a JSON string line")
                line = m.group(1) + VOICE_REDACTION + m.group(3)
                stats["voice_lines"] += 1
            out.append(line)
        return b"\n".join(out)

    def scrub_bytes(data, is_message=False):
        for rx in TOKEN_RULES:
            data, n = rx.subn(REMOVED, data)
            stats["tokens"] += n
        if not is_message and b'"deviceInfo"' in data and b'"serialNumber"' in data:
            data, n = REPORT_FIELDS.subn(rb"\1" + REMOVED + rb"\2", data)
            stats["report_fields"] += n
        if sec.literal_rx is not None:
            data, n = sec.literal_rx.subn(REMOVED, data)
            stats["literals"] += n
        for rx, rep in PATH_RULES:
            data, n = rx.subn(rep, data)
            stats["paths"] += n
        data, n = CREATED_BY[0].subn(CREATED_BY[1], data)
        stats["created_by"] += n
        if not is_message:
            data, n = DEV_TEAM[0].subn(DEV_TEAM[1], data)
            stats["dev_team"] += n
            data, n = ASSET_UUID[0].subn(ASSET_UUID[1], data)
            stats["asset_uuids"] += n
            data = scrub_voice(data)
        if sec.name_rx is not None:
            # "<name>Speaker" style identifiers first, then every other occurrence
            for tok in sec.name_tokens:
                data, n = re.subn(b"(?i)" + re.escape(tok) + b"(?=Speaker)", b"personal", data)
                stats["names"] += n
            data, n = sec.name_rx.subn(NEUTRAL_NAME if is_message else b"<name>", data)
            stats["names"] += n
        return data

    def blob_callback(blob, _metadata):
        if b"\0" in blob.data[:8000]:          # binary: all binary paths are deleted anyway
            return
        new = scrub_bytes(blob.data)
        if new != blob.data:
            blob.data = new
            stats["blobs_changed"] += 1

    def filename_callback(filename):
        base = filename.rsplit(b"/", 1)[-1]
        low = filename.lower()
        if (base == b".DS_Store" or low.endswith(DELETE_SUFFIXES)
                or any(part in filename for part in DELETE_DIR_PARTS)
                or filename.startswith(DELETE_PREFIXES)
                or base in sec.voice_json_names):
            stats["deleted_paths"].add(filename)
            return None
        return filename

    def commit_callback(commit, _metadata):
        commit.author_name = NEUTRAL_NAME
        commit.author_email = NEUTRAL_EMAIL
        commit.committer_name = NEUTRAL_NAME
        commit.committer_email = NEUTRAL_EMAIL
        new = scrub_bytes(commit.message, is_message=True)
        if new != commit.message:
            commit.message = new
            stats["messages_changed"] += 1

    return blob_callback, filename_callback, commit_callback


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
    if os.path.exists(dst):
        sys.exit(f"refusing to overwrite {dst}")
    subprocess.run(["git", "clone", "-q", "--mirror", "--no-local", src, dst], check=True)

    # remote-tracking refs -> local branches; drop the remote
    for line in git(dst, "for-each-ref", "--format=%(refname) %(objectname)", text=True).splitlines():
        ref, sha = line.split()
        if ref.startswith("refs/remotes/"):
            name = ref.split("/", 3)[3]
            if name != "HEAD" and not subprocess.run(["git", "-C", dst, "show-ref", "-q", "--verify", f"refs/heads/{name}"]).returncode == 0:
                git(dst, "update-ref", f"refs/heads/{name}", sha)
            git(dst, "update-ref", "-d", ref)
    subprocess.run(["git", "-C", dst, "remote", "remove", "origin"], check=False, capture_output=True)

    sec = Secrets(dst)
    stats = {k: 0 for k in ("tokens", "report_fields", "literals", "paths", "created_by", "dev_team",
                            "asset_uuids", "voice_lines", "names", "blobs_changed", "messages_changed")}
    stats["deleted_paths"] = set()
    blob_cb, name_cb, commit_cb = make_callbacks(sec, stats)

    fr = load_filter_repo()
    os.chdir(dst)
    args = fr.FilteringOptions.parse_args(
        ["--force", "--prune-empty", "never", "--prune-degenerate", "never", "--quiet"])
    with contextlib.redirect_stdout(sys.stderr):      # keep stdout for the JSON summary only
        fr.RepoFilter(args, filename_callback=name_cb, blob_callback=blob_cb, commit_callback=commit_cb).run()

    deleted = sorted(re.sub(rb"xcuserdata/[^/]+", b"xcuserdata/<user>", p).decode("utf-8", "replace")
                     for p in stats.pop("deleted_paths"))
    deleted = [("<personal voice profile>.json" if p.rsplit("/", 1)[-1].encode() in sec.voice_json_names else p) for p in deleted]
    summary = {
        "distinct_identities_found": len(sec.identities),
        "replacements": stats,
        "deleted_paths": sorted(set(deleted)),
    }
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
