#!/usr/bin/env python3
# Copyright 2025-2026 VoilaTech K.K.
# SPDX-License-Identifier: Apache-2.0
"""Scan every unique blob reachable from any ref of a (bare) repo for sensitive patterns.
Prints ONLY pattern class, path, count and a masked shape of the match (never the value)."""
import subprocess, sys, re, collections, hashlib

repo = sys.argv[1]
show_paths = '--paths' in sys.argv

def mask(s):
    s = s if isinstance(s, str) else s.decode('utf-8', 'replace')
    return f"<len={len(s)} sha8={hashlib.sha256(s.encode()).hexdigest()[:8]}>"

PATS = {
 'ghp':        rb'ghp_[A-Za-z0-9]{20,}',
 'github_pat': rb'github_pat_[A-Za-z0-9_]{20,}',
 'gho/ghs/ghu/ghr': rb'gh[osur]_[A-Za-z0-9]{20,}',
 'hf_token':   rb'hf_[A-Za-z0-9]{20,}',
 'sk-key':     rb'\bsk-[A-Za-z0-9_\-]{20,}',
 'aws':        rb'\bAKIA[0-9A-Z]{16}\b',
 'private_key':rb'-----BEGIN [A-Z ]*PRIVATE KEY-----',
 'url_creds':  rb'[a-z]+://[^/\s:@"\']+:[^/\s:@"\']+@',
 'bearer':     rb'[Bb]earer\s+[A-Za-z0-9_\-\.]{16,}',
 'kv_secret':  rb'(?i)(api[_-]?key|secret|passwd|password|token)\s*[=:]\s*["\'][^"\'\s]{8,}["\']',
 'wandb/slack/google': rb'(xox[baprs]-[A-Za-z0-9\-]{10,}|AIza[0-9A-Za-z_\-]{35}|\b[0-9a-f]{40}\b(?=.*wandb))',
 'email':      rb'[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}',
 '/Users/':    rb'/Users/[^/\s"\'\\<>:,)\]]+',
 '/Volumes/':  rb'/Volumes/[^/\s"\'\\<>:,)\]]+',
 '/home/':     rb'/home/[^/\s"\'\\<>:,)\]]+',
 '/var/folders': rb'/var/folders/[A-Za-z0-9_]{2}/[A-Za-z0-9_]+',
 'mobile_container': rb'/var/mobile/Containers/[A-Za-z/]+/[0-9A-F\-]{36}',
 'hostname.local': rb'[A-Za-z0-9\-]+\.local\b',
 'serial_kw':  rb'(?i)serial[A-Za-z_ ]*"?\s*[:=]\s*"?[A-Za-z0-9\-]{6,}',
 'udid_kw':    rb'(?i)(udid|identifier|deviceIdentifier|device_id|ecid)"?\s*[:=]\s*"?[A-Za-z0-9\-]{8,}',
 'udid_shape': rb'\b[0-9A-F]{8}-[0-9A-F]{16}\b|\b[0-9a-f]{40}\b',
 'uuid':       rb'\b[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\b',
 'dev_team':   rb'(DEVELOPMENT_TEAM|DevelopmentTeam)\s*=\s*"?[A-Z0-9]{6,}',
 'created_by': rb'Created by [^\n]{1,60}',
 'copyright':  rb'Copyright[^\n]{1,80}',
 'ipv4':       rb'\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b',
 'mac_addr':   rb'\b(?:[0-9A-Fa-f]{2}:){5}[0-9A-Fa-f]{2}\b',
}
PATS = {k: re.compile(v) for k, v in PATS.items()}

objs = subprocess.run(['git','-C',repo,'rev-list','--all','--objects'],capture_output=True,check=True).stdout.splitlines()
paths = collections.defaultdict(set)
for l in objs:
    parts = l.split(b' ',1)
    if len(parts)==2: paths[parts[0].decode()].add(parts[1].decode('utf-8','replace'))
p = subprocess.Popen(['git','-C',repo,'cat-file','--batch'],stdin=subprocess.PIPE,stdout=subprocess.PIPE)
res = collections.defaultdict(lambda: collections.defaultdict(int))   # class -> path -> count
shapes = collections.defaultdict(set)
for sha, ps in paths.items():
    p.stdin.write((sha+'\n').encode()); p.stdin.flush()
    hdr = p.stdout.readline().split()
    size = int(hdr[2]); data = p.stdout.read(size); p.stdout.read(1)
    if hdr[1] != b'blob': continue
    for k, rx in PATS.items():
        ms = rx.findall(data)
        if ms:
            for path in ps: res[k][path] += len(ms)
            for m in ms:
                if isinstance(m, tuple): m = m[0]
                shapes[k].add(m)
p.stdin.close()
# commit messages too
log = subprocess.run(['git','-C',repo,'log','--all','--format=%B'],capture_output=True,check=True).stdout
for k, rx in PATS.items():
    ms = rx.findall(log)
    if ms:
        res[k]['<commit messages>'] += len(ms)
        for m in ms: shapes[k].add(m if not isinstance(m, tuple) else m[0])
for k in PATS:
    if k not in res: continue
    tot = sum(res[k].values())
    print(f"[{k}] total_matches={tot} distinct_values={len(shapes[k])} files={len(res[k])}")
    if show_paths:
        for path, c in sorted(res[k].items()):
            print(f"      {c:6d}  {path}")
