#!/usr/bin/env python3
"""Runs on the Colab VM. Locates and edits a PolyStrata run config, and resolves
Hugging Face shards. Everything it writes is verified before it reports success.

    patch   --proj P --family F --model M --port N --context C --kv K [--extra "..."]
    resolve --repo R [--variant V]
    sha     --repo R --path P
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ALLOWED_KV = {"int8", "q4_0", "k8v4", "fp16", "q8_0", "int8k", "fp8", "nvfp4", "fp4"}
FORBIDDEN_PORT = 8080
EXTRAS_KEY = "_colabctl_extras"


def fail(msg: str) -> "None":
    print(f"patch_config: {msg}", file=sys.stderr)
    raise SystemExit(1)


def request(url: str) -> bytes:
    headers = {"User-Agent": "colabctl"}
    token = os.environ.get("HF_TOKEN") or ""
    if token and "huggingface.co" in url:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120) as resp:
        return resp.read()


def validate_port(raw: str) -> int:
    try:
        port = int(raw)
    except (TypeError, ValueError):
        fail(f"--port {raw!r} is not an integer")
    if not 1 <= port <= 65535:
        fail(f"--port {port} is outside 1-65535")
    if port == FORBIDDEN_PORT:
        fail("--port 8080 is taken by Colab's own node process; use 8081 or 'auto'")
    return port


def validate_context(raw: str) -> int:
    try:
        context = int(raw)
    except (TypeError, ValueError):
        fail(f"--context {raw!r} is not an integer")
    if context < 256:
        fail(f"--context {context} is implausibly small")
    return context


def tier_slug(family: str, model: str) -> str:
    return f"{family}-{model}".lower()


def remove_block(args: list, block: list) -> list:
    """Remove the extras block that a previous run appended.

    The block is normally contiguous, because extras are appended in one go.
    A `set_flag` call can land between them, so fall back to removing whole
    flag/value pairs. Never remove a bare value: clearing
    ["--stage-ring", "1"] used to strip every "1" in the argument list.
    """
    if not block:
        return args
    n = len(block)
    for i in range(len(args) - n + 1):
        if args[i:i + n] == block:
            del args[i:i + n]
            return args

    i = 0
    while i < len(block):
        flag = block[i]
        value = None
        if i + 1 < len(block) and not block[i + 1].startswith("-"):
            value = block[i + 1]
            i += 2
        else:
            i += 1
        for j in range(len(args)):
            if args[j] != flag:
                continue
            if value is not None and j + 1 < len(args) and args[j + 1] == value:
                del args[j:j + 2]
            elif value is None:
                del args[j]
            break
    return args


def locate(proj: Path, family: str, model: str) -> tuple:
    terminal = proj / "terminal"
    if not terminal.is_dir():
        fail(f"{terminal} does not exist; did setup.sh run?")

    slug = tier_slug(family, model)
    configs = [p for p in sorted(terminal.glob("strata-*.json"),
                                 key=lambda p: p.stat().st_mtime, reverse=True)
               if ".shared-settings" not in p.name]
    if not configs:
        fail(f"no strata-*.json in {terminal}")

    exact = [p for p in configs if p.stem[len("strata-"):] == slug]
    if exact:
        config = exact[0]
    else:
        near = [p for p in configs if slug in p.stem.lower()]
        if len(near) == 1:
            config = near[0]
            print(f"patch_config: WARNING no exact config for {slug!r}; using {config.name}",
                  file=sys.stderr)
        elif near:
            fail(f"ambiguous config for {slug!r}: {[p.name for p in near]}\n"
                 f"  refusing to guess: a wrong pick benchmarks a different model")
        else:
            # Never fall back to configs[0]: that silently benchmarks whichever
            # model ran last under the new model's name.
            fail(f"no config matches {slug!r}; present: {[p.name for p in configs]}\n"
                 f"  refusing to benchmark a different model")

    stem = config.stem[len("strata-"):]
    run = terminal / f"run-{stem}.sh"
    if not run.exists():
        available = sorted(p.name for p in terminal.glob("run-*.sh"))
        fail(f"no run-{stem}.sh beside {config.name}; found {available}")
    return config, run


def set_flag(args: list, flag: str, value: str) -> list:
    if flag in args:
        idx = args.index(flag)
        if idx + 1 < len(args):
            args[idx + 1] = value
            return args
    args.extend([flag, value])
    return args


# Matches every form PolyStrata has been seen to emit:
#   "--port" "8080"   --port 8080   --port=8080
PORT_RE = re.compile(r'(--port\b["\']?\s*=?\s*["\']?\s*)(\d+)')


def patch_run_script(path: Path, port: int) -> None:
    text = path.read_text(encoding="utf-8")
    new_text, count = PORT_RE.subn(lambda m: f"{m.group(1)}{port}", text)
    if count == 0:
        fail(f"could not find --port in {path.name}; refusing to start on an unknown port\n"
             f"  offending line(s): {[l for l in text.splitlines() if 'port' in l][:3]}")
    path.write_text(new_text, encoding="utf-8")
    os.chmod(path, 0o755)

    applied = PORT_RE.search(new_text)
    if not applied or int(applied.group(2)) != port:
        fail(f"{path.name} still does not pass --port {port} after patching")


def cmd_patch(ns) -> int:
    proj = Path(ns.proj)
    port = validate_port(ns.port) if ns.port else None
    context = validate_context(ns.context)
    if ns.kv not in ALLOWED_KV:
        fail(f"--kv {ns.kv!r} is not one of {sorted(ALLOWED_KV)}")

    config, run = locate(proj, ns.family, ns.model)
    data = json.loads(config.read_text(encoding="utf-8"))
    args = list(data.get("args") or [])

    # Drop extras from a previous run so re-running `up` cannot accumulate them.
    # Remove the exact block/pairs, not every matching token.
    args = remove_block(args, list(data.get(EXTRAS_KEY) or []))
    extras = shlex.split(ns.extra or "")
    args.extend(extras)
    data[EXTRAS_KEY] = extras

    args = set_flag(args, "--max-context", str(context))
    args = set_flag(args, "--kv", ns.kv)

    data["args"] = args
    data["args_written"] = list(args)
    if port:
        data["port"] = port
    config.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")

    # Verify the JSON round-trips to what we asked for.
    check = json.loads(config.read_text(encoding="utf-8"))
    if str(context) not in check["args"]:
        fail("max-context did not survive the JSON rewrite")
    if ns.kv not in check["args"]:
        fail("kv did not survive the JSON rewrite")

    if port:
        patch_run_script(run, port)

    print(f"patched {config.name}: context={context} kv={ns.kv} "
          f"port={check.get('port')} extras={extras}", file=sys.stderr)
    print(str(run))
    return 0


def _scope_variant(paths: list, variant: str) -> list:
    selector = (variant or "").strip().strip("/")
    if not selector:
        return paths
    # A path/directory prefix behaves as before (e.g. `unsloth/UD-Q2_K_XL`).
    prefix = selector
    scoped = [p for p in paths
              if p == prefix or p.startswith(prefix + "/")]
    if scoped:
        return scoped
    # Otherwise treat the variant as a filename/quant selector, e.g. `Q4_K_M`,
    # `UD-Q2_K_XL` or `APEX-I-Mini-v2D-lite`, for repos with several single-file
    # quants at the root or in one directory.
    token = selector[:-6] if selector.lower().endswith(".gguf") else selector
    token = token.lower()
    return [p for p in paths if token in Path(p).name.lower()]


def cmd_resolve(ns) -> int:
    url = f"https://huggingface.co/api/models/{ns.repo}/tree/main?recursive=true"
    entries = json.loads(request(url).decode("utf-8"))
    variant = (ns.variant or "").strip().strip("/")
    all_gguf = [e["path"] for e in entries
                if e.get("path", "").endswith(".gguf")
                and "mmproj" not in e["path"].lower()]
    scoped = _scope_variant(all_gguf, variant)
    multi = [p for p in scoped if re.search(r"-\d{5}-of-\d{5}\.gguf$", p)]
    first = [p for p in multi
             if re.search(r"-00001-of-\d{5}\.gguf$", p)]
    singles = [p for p in scoped if p not in multi]

    if first:
        chosen = sorted(first)[0]
    elif len(singles) == 1:
        chosen = singles[0]
    elif len(scoped) == 1:
        chosen = scoped[0]
    elif scoped:
        fail(f"{len(scoped)} candidate .gguf files in {ns.repo}"
             f"{' matching ' + variant if variant else ''}; pass a narrower --variant")
    else:
        fail(f"no .gguf found in {ns.repo}"
             f"{' matching ' + variant if variant else ''}")

    encoded = urllib.parse.quote(chosen)
    print(f"https://huggingface.co/{ns.repo}/resolve/main/{encoded}")
    print(chosen, file=sys.stderr)
    return 0


def _sha256_from_sums(repo: str, wanted: str) -> "str | None":
    for sums_name in ("SHA256SUMS.txt", "SHA256SUMS"):
        try:
            text = request(
                f"https://huggingface.co/{repo}/resolve/main/{sums_name}"
            ).decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                continue
            fail(f"could not fetch {sums_name} from {repo}: HTTP {exc.code}")
        except Exception:
            continue
        for line in text.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            name = Path(parts[-1].lstrip("*")).name
            if name == wanted:
                return parts[0].strip().lower()
        return None
    return None


def _sha256_from_tree(repo: str, wanted: str) -> "str | None":
    url = f"https://huggingface.co/api/models/{repo}/tree/main?recursive=true"
    entries = json.loads(request(url).decode("utf-8"))
    for entry in entries:
        if Path(entry.get("path", "")).name != wanted:
            continue
        lfs = entry.get("lfs") or {}
        if lfs.get("oid") and len(str(lfs["oid"])) == 64:
            return str(lfs["oid"]).lower()
        if entry.get("sha256"):
            return str(entry["sha256"]).lower()
    return None


def cmd_sha(ns) -> int:
    if ns.url:
        marker = "/resolve/main/"
        if marker not in ns.url:
            fail(f"--url does not look like a HF resolve URL: {ns.url}")
        wanted = Path(urllib.parse.unquote(ns.url.split(marker, 1)[1])).name
    elif ns.path:
        wanted = Path(ns.path).name
    else:
        fail("pass --url or --path")

    checksum = _sha256_from_sums(ns.repo, wanted)
    if checksum:
        print(checksum)
        return 0
    checksum = _sha256_from_tree(ns.repo, wanted)
    if checksum:
        print(checksum)
        return 0
    fail(f"no SHA-256 for {wanted} in {ns.repo}/SHA256SUMS(.txt) or HF LFS metadata; set OVERRIDE_SHA256")
    return 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="patch_config")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("patch")
    p.add_argument("--proj", required=True)
    p.add_argument("--family", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--port")
    p.add_argument("--context", required=True)
    p.add_argument("--kv", required=True)
    p.add_argument("--extra", default="")
    p.set_defaults(func=cmd_patch)

    r = sub.add_parser("resolve")
    r.add_argument("--repo", required=True)
    r.add_argument("--variant", default="")
    r.set_defaults(func=cmd_resolve)

    s = sub.add_parser("sha")
    s.add_argument("--repo", required=True)
    s.add_argument("--url", default="")
    s.add_argument("--path", default="")
    s.set_defaults(func=cmd_sha)

    ns = parser.parse_args(argv)
    return ns.func(ns)


if __name__ == "__main__":
    sys.exit(main())
