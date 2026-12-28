#!/usr/bin/env python3
"""Stdlib-only truth/hygiene/code-health scanner.
Usage: python3 bullshit_scan.py REPO [--all] [--check] [--json OUT] [--md OUT] [--allowlist FILE] | --self-test
Evidence corpus: bench/results/**, docs/stats/**, docs/benchmarks.json, docs/verification.md (case-insensitive).
Allowlist: docs/BULLSHIT_ALLOW.md -> "## <path glob>" + "- reason:/- owner:/- expiry: YYYY-MM-DD"
(optional - path:, - rule:, - category: fields)."""
import argparse, ast, copy, datetime, fnmatch, json, os, re, subprocess, sys, tempfile; from collections import defaultdict, Counter
TMP_OC = "/tmp/" + "opencode"
VENDOR_PREFIXES = ("docs/blood-ref/", "docs/upstream/", "baseline/", ".toolchain/", "third_party/",
    "vendor/", ".venv/", "models/", "tests/expected/", "gate0/data/", "gate0/out/", "verify-output/")
VENDOR_FILES = re.compile(r"^(LICENSE.*|LFM_OPEN_LICENSE\.txt|NOTICE|THIRD_PARTY\.md|MODEL_LICENSE\.md|"
    r"CITATION\.cff|CODE_OF_CONDUCT\.md|SECURITY\.md)$")
BINARY_EXTS = {".png",".jpg",".jpeg",".gif",".webp",".ico",".pdf",".svgz",".zip",".gz",".xz",".o",".a",".so",
    ".dylib",".dll",".exe",".class",".jar",".pyc",".pyo",".gguf",".bin",".spv",".fatbin",".metallib",
    ".ttf",".woff",".woff2",".mp4",".webm",".mp3",".wav"}
SOURCE_EXTS = {".py",".blood",".c",".h",".cpp",".hpp",".m",".mm",".metal",".cu",".cuh",".comp",".sh"}
ARTIFACT_RE = re.compile(r"(\.spv$|vulkan_spirv\.h$|kernels_fatbin\.h$|kernels\.fatbin$|"
    r"\.(o|a|so|dylib|dll|exe|pyc|pyo|gguf|fatbin|metallib|class|jar)$)")
CLAIM_DOC_SKIP = re.compile(r"^(docs/(PLAN|GATE0)\.md$|docs/verification\.md$|docs/VERIFICATION\.md$|docs/FROZEN\.sha256$)")
MAX_SCAN_BYTES = 2_000_000
EVIDENCE_PREFIXES = ("bench/results/", "docs/stats/")
EVIDENCE_FILES = {"docs/verification.md", "docs/benchmarks.json"}  # matched case-insensitively (docs/VERIFICATION.md)
def is_vendor(p): return p.startswith(VENDOR_PREFIXES) or bool(VENDOR_FILES.match(os.path.basename(p)))
def git_or_walk(repo, all_files):
    if not all_files:
        try:
            r = subprocess.run(["git", "-C", repo, "ls-files", "-z"], capture_output=True)
            if r.returncode == 0:
                return sorted(x for x in r.stdout.decode("utf-8", "replace").split("\0") if x)
        except OSError: pass
    skip = {".git",".venv","build","node_modules","__pycache__",".blood",".toolchain",".tmp","models","verify-output"}
    out = []
    for root, dirs, names in os.walk(repo):
        rel = os.path.relpath(root, repo).replace(os.sep, "/")
        dirs[:] = [d for d in dirs if d not in skip and not (rel == "gate0" and d in ("data", "out"))]
        for n in names: out.append(n if rel == "." else rel + "/" + n)
    return sorted(out)
class Repo:
    def __init__(self, path, all_files=False, loc_budget=1500):
        self.root = os.path.abspath(path); self.files = [f for f in git_or_walk(self.root, all_files) if f != "tools/bullshit_scan.py"]
        self.fileset = set(self.files); self.loc_budget = loc_budget; self.cache = {}
        self.findings = []; self.suppressed = []
    def text(self, p, force=False):
        if p in self.cache: return self.cache[p]
        full = os.path.join(self.root, p); val = None
        try:
            if not force and (os.path.splitext(p)[1].lower() in BINARY_EXTS or os.path.getsize(full) > MAX_SCAN_BYTES):
                self.cache[p] = None; return None
            b = open(full, "rb").read()
            if b"\0" in b[:4096] and not force: self.cache[p] = None; return None
            val = b.decode("utf-8", "replace")
        except OSError: val = None
        self.cache[p] = val; return val
    def lines(self, p):
        t = self.text(p); return t.splitlines() if t is not None else []
    def add(self, cat, rule, path, line, message, snippet="", severity="med"):
        self.findings.append({"category": cat, "rule": rule, "path": path, "line": line,
            "severity": severity, "message": message, "snippet": (snippet or "").strip()[:180]})
# ---------------- allowlist ----------------
def parse_allowlist(repo, allow_path=None):
    entries, problems = [], []
    ap = allow_path or "docs/BULLSHIT_ALLOW.md"
    if allow_path:
        try: alines = open(ap).read().splitlines()
        except OSError: return entries, [("missing_file", ap, 1, "allowlist file not found")]
    else:
        if ap not in repo.files: return entries, problems
        alines = repo.lines(ap)
    cur = None
    for i, ln in enumerate(alines, 1):
        m = re.match(r"^##\s+(.+?)\s*$", ln)
        if m:
            if cur: entries.append(cur)
            cur = {"heading": m.group(1).strip(), "line": i, "path": None, "reason": None,
                   "owner": None, "expiry": None, "rule": None, "category": None}
            continue
        if cur is None: continue
        m = re.match(r"^\s*[-*]\s*(reason|owner|expiry|path|rule|category)\s*:\s*(.*?)\s*$", ln, re.I)
        if m: cur[m.group(1).lower()] = m.group(2)
    if cur: entries.append(cur)
    valid = []
    for e in entries:
        if not e["path"]: e["path"] = e["heading"]
        miss = [k for k in ("reason", "owner", "expiry") if not e.get(k)]
        if miss:
            problems.append(("missing_field", ap, e["line"], "allowlist section %r missing: %s" % (e["heading"], ", ".join(miss))))
            continue
        try: exp = datetime.date.fromisoformat(e["expiry"])
        except ValueError:
            problems.append(("invalid_expiry", ap, e["line"], "bad expiry date %r" % e["expiry"])); continue
        if exp < datetime.date.today():
            problems.append(("expired", ap, e["line"], "allowlist entry %r expired %s" % (e["heading"], e["expiry"]))); continue
        valid.append(e)
    return valid, problems
def allow_matches(e, f):
    if not (fnmatch.fnmatch(f["path"], e["path"]) or fnmatch.fnmatch(os.path.basename(f["path"]), e["path"])): return False
    if e.get("rule") and e["rule"] != f["rule"]: return False
    if e.get("category") and e["category"] != f["category"]: return False
    return True
# ---------------- CLAIMS ----------------
def collect_evidence(repo):
    raw, art = [], []
    def walk(o, key=""):
        if isinstance(o, dict):
            for k, v in o.items():
                kl = k.lower()
                if isinstance(v, list) and any(w in kl for w in ("token", "ids", "expected", "prompts")): continue
                walk(v, kl)
        elif isinstance(o, list):
            for x in o:
                if isinstance(x, (dict, list)): walk(x, key)
        elif isinstance(o, (int, float)) and not isinstance(o, bool):
            if not any(w in key for w in ("token", "id", "seed", "port")): art.append(float(o))
        elif isinstance(o, str):
            for m in re.findall(r"\d[\d,]*(?:\.\d+)?", o):
                try: art.append(float(m.replace(",", "")))
                except ValueError: pass
    for p in repo.files:
        low = p.lower()
        if p.startswith(EVIDENCE_PREFIXES) or low in EVIDENCE_FILES:
            t = repo.text(p, force=True)
            if not t: continue
            raw.append(t)
            if p.endswith(".json"):
                try: walk(json.loads(t))
                except Exception: pass
    ev = "\n".join(raw); nums = []
    for m in re.findall(r"\d[\d,]*(?:\.\d+)?", ev):
        try: nums.append(float(m.replace(",", "")))
        except ValueError: pass
    nums.extend(art); extras = []
    for v in nums:
        if v >= 1000:
            extras.extend((v/1000.0, v/1e6, v/1e9, v/1024.0, v/1048576.0, v/1073741824.0))
    nums.extend(extras)
    nsets = {d: {round(v, d) for v in nums} for d in range(5)}
    metric = sorted({round(v, 4) for v in art if 0.5 <= v <= 1e7})
    if len(metric) > 300:
        step = len(metric) / 300.0; metric = [metric[int(i * step)] for i in range(300)]
    ratios, diffs = set(), set()
    for i, a in enumerate(metric):
        for b in metric[:i]:
            if b > 0:
                r = a / b
                if 0.1 <= r <= 1000: ratios.update((round(r, 2), round(r, 1), round(r * 100)))
            if a > 0:
                df = abs(a - b) / a
                if 0.01 <= df <= 1: diffs.update((round(df * 100), round(df * 100, 1)))
    return ev, nsets, ratios, diffs
CLAIM_RE = re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d+)?)(?:\s*[–\-—]\s*(\d[\d,]*(?:\.\d+)?))?\s+"
    r"(tok/s|ms\b|MiB\b|GiB\b|GB\b|KB\b|LOC\b|lines\b|checks?\b|tests?\b|s\b)|(?<![\w.])(\d[\d,]*(?:\.\d+)?)\s*(×|x\b|%)")
PARITY_RE = re.compile(r"(?<![\d/])(\d{1,5})/(\d{1,5})(?![\d/])")
def num_in_evidence(raw, nsets, ratios, diffs, unit):
    try: v = float(raw.replace(",", ""))
    except ValueError: return True
    dec = len(raw.split(".")[1]) if "." in raw else 0
    if any(round(v, d) in nsets.get(d, set()) for d in {dec, min(4, dec + 1), 0, 1}): return True
    if unit == "ms" and any(round(v / 1000.0, min(4, dec + 3)) in nsets.get(min(4, dec + 3), set()) for _ in [0]): return True
    if unit == "s" and any(round(v * 1000.0, max(0, dec - 3)) in nsets.get(max(0, dec - 3), set()) for _ in [0]): return True
    if unit in ("×", "x"): return round(v, 2) in ratios or round(v, 1) in ratios
    if unit == "%": return any(round(v, k) in s for k in (0, 1) for s in (ratios, diffs))
    return False
def check_claims(repo):
    ev_text, nsets, ratios, diffs = collect_evidence(repo)
    ev_flat = re.sub(r"\s+", " ", ev_text)
    for p in repo.files:
        if not p.lower().endswith(".md") or is_vendor(p) or CLAIM_DOC_SKIP.match(p) or VENDOR_FILES.match(os.path.basename(p)): continue
        lines = repo.lines(p); fence = False
        for i, ln in enumerate(lines, 1):
            s = ln.strip()
            if s.startswith("```"): fence = not fence; continue
            if not fence:
                for m in re.finditer(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)", ln):
                    tgt = m.group(1).split("#")[0]
                    if not tgt or re.match(r"^(https?:|mailto:|#)", tgt) or any(c in tgt for c in "{<>*"): continue
                    dest = os.path.normpath(os.path.join(os.path.dirname(p), tgt)).replace(os.sep, "/")
                    if not os.path.exists(os.path.join(repo.root, dest)):
                        repo.add("CLAIMS", "broken_link", p, i, "broken relative link: %s" % tgt, ln)
                for m in re.finditer(r"(?:href|src)=\"([^\"]+)\"", ln):
                    tgt = m.group(1).split("#")[0]
                    if not tgt or re.match(r"^(https?:|mailto:|#|data:)", tgt): continue
                    dest = os.path.normpath(os.path.join(os.path.dirname(p), tgt)).replace(os.sep, "/")
                    if not os.path.exists(os.path.join(repo.root, dest)):
                        repo.add("CLAIMS", "broken_link", p, i, "broken relative link: %s" % tgt, ln)
                if not p.endswith("PLAN.md") and p != "docs/DORY2_SPEC.md" and not p.startswith("docs/blood-ref/"):
                    for m in re.finditer(r"`([A-Za-z0-9_][A-Za-z0-9_./-]*/[A-Za-z0-9_./-]*\.[A-Za-z0-9]+)`", ln):
                        tgt = m.group(1).rstrip(".,;:)")
                        if any(c in tgt for c in "*{}$") or tgt.startswith(("http", "~", "/")) or "XXXX" in tgt: continue
                        if not re.match(r"^(bench|docs|src|tests|scripts|tools|server|gate0|gate1|assets|\.github)/", tgt): continue
                        if re.search(r"(vulkan_spirv\.h|kernels\.fatbin|kernels_fatbin\.h)$", tgt): continue
                        if tgt.startswith(("bench/baseline/", "bench/probes/", "models/")): continue
                        if not os.path.exists(os.path.join(repo.root, tgt)):
                            repo.add("CLAIMS", "broken_path", p, i, "referenced path missing: %s" % tgt, ln)
                if re.search(r"\b(supported|tested)\b", ln, re.I) and p not in ("docs/api.md", "docs/troubleshooting.md") \
                   and not re.match(r"^\s*[-*]?\s*Supported\b", ln):
                    ctx = " ".join(lines[max(0, i - 3):min(len(lines), i + 2)])
                    if not re.search(r"(test|oracle|verif|bench|evidence|check|parity|gate0|suite|\.py\b|\.json\b|\.md\b)", ctx, re.I):
                        repo.add("CLAIMS", "untested_claim", p, i, "'supported/tested' statement without test or oracle reference", ln, "low")
            if fence: continue
            if re.match(r"^\s*(?:[-*]|\d+\.)?\s*$", ln): continue
            cands = []
            for m in CLAIM_RE.finditer(ln):
                unit = m.group(3) or m.group(5)
                for raw in (m.group(1), m.group(2), m.group(4)):
                    if raw: cands.append((raw, unit))
            for raw, unit in cands:
                try: val = float(raw.replace(",", ""))
                except ValueError: continue
                if val == 0 or (unit == "s" and "." not in raw): continue
                if unit == "GB" and re.search(r"(Mac|memory|RAM|hardware|recommend|32 GB)", ln, re.I): continue
                if not num_in_evidence(raw, nsets, ratios, diffs, unit):
                    repo.add("CLAIMS", "unmatched_number", p, i,
                        "numeric claim %s %s not found in bench/results, docs/stats or verification evidence" % (raw, unit), ln)
            if re.search(r"(parity|exact|checks?|tests?|passed|pass|agents?|prompts?|oracle)", ln, re.I):
                for m in PARITY_RE.finditer(ln):
                    if ln[:m.start()].count("`") % 2: continue
                    a, b = int(m.group(1)), int(m.group(2))
                    if a > 1000 or b > 1000 or a == 0: continue
                    tokraw = "%d/%d" % (a, b)
                    if not re.search(r"(?<![\d/])" + re.escape(tokraw) + r"(?![\d/])", ev_flat):
                        repo.add("CLAIMS", "unmatched_parity", p, i, "parity/test count %s not found in evidence artifacts" % tokraw, ln)
# ---------------- HYGIENE ----------------
SECRET_PATS = [
    ("private_key", re.compile(r"-----BEGIN (?:[A-Z ]+ )?PRIVATE KEY-----")),
    ("openai_key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}\b")),
    ("github_token", re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}\b")),
    ("aws_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("bearer_token", re.compile(r"\bBearer\s+[A-Za-z0-9._-]{24,}\b")),
    ("generic_secret", re.compile(r"(?i)\b(?:api[_-]?key|secret|password|passwd|access[_-]?token|auth[_-]?token)\b\s*[:=]\s*[\"']([^\"'\s]{16,})[\"']"))]
PLACEHOLDER_SECRET = re.compile(r"(?i)^(none|test|dummy|example|placeholder|changeme|your[_-]|xxx|redacted|\$\{|\$[A-Z_]+|<)")
def check_hygiene(repo):
    for p in repo.files:
        if is_vendor(p): continue
        base = os.path.basename(p); ext = os.path.splitext(p)[1].lower(); t = repo.text(p)
        if t is None: continue
        lines = t.splitlines()
        if ext in SOURCE_EXTS and ext != ".sh":
            cpat = r"^(#|//)" if ext in (".py", ".blood") else r"^//"
            def looks_code(s):
                b = re.sub(r"^(#|//)\s*", "", s)
                if re.search(r"(;|\{\s*$|\}\s*$)", b): return True
                if re.match(r"^(if|else if|for|while|return|def|fn|let|const|var|int|float|void|import|from|class|pub|priv|struct|print|printf|assert|await|switch|case)\b", b): return True
                return bool(re.match(r"^[A-Za-z_][\w.\[\]]*\s*(?:=|\+=|-=|\*=|:=)[^=]", b) and re.search(r"[;()\[\]{}]", b))
            run = []
            for idx, ln in enumerate(lines + ["__END__"], 1):
                s = ln.strip()
                is_c = bool(re.match(cpat, s)) and not re.match(r"^(#!|///|#include|#define|#pragma)", s)
                if is_c: run.append((idx, s))
                else:
                    if len(run) >= 3 and sum(1 for x in run if looks_code(x[1])) >= 2 \
                       and not re.search(r"(?i)(copyright|license|http://|https://|permission is hereby)", " ".join(x[1] for x in run)):
                        repo.add("HYGIENE", "commented_code", p, run[0][0], "%d consecutive commented-out code lines" % len(run), run[0][1], "low")
                    run = []
        for i, ln in enumerate(lines, 1):
            for rule, pat in SECRET_PATS:
                m = pat.search(ln)
                if m:
                    val = m.group(1) if m.lastindex else m.group(0)
                    if not PLACEHOLDER_SECRET.search(val): repo.add("HYGIENE", "secret_" + rule, p, i, "possible credential/secret", ln, "high")
            if re.search(r"/(?:home|Users)/[A-Za-z0-9_.-]+", ln): repo.add("HYGIENE", "personal_path", p, i, "personal absolute path", ln)
            if TMP_OC in ln: repo.add("HYGIENE", "tmp_opencode", p, i, "reference to local tmp workdir", ln)
            seen_ap = set()
            for m in re.finditer(r"(?<![\w/])/(?:tmp|opt|mnt|srv|data)/[A-Za-z0-9_./-]+", ln):
                v = m.group(0)
                if v in seen_ap or v.startswith(TMP_OC) or re.search(r"XXX|mktemp|tmp[A-Za-z0-9]*\b", v): continue
                if v.startswith("/tmp/") and ("XXXX" in ln or "mktemp" in ln): continue
                seen_ap.add(v); repo.add("HYGIENE", "absolute_path", p, i, "hard-coded absolute path: %s" % v, ln, "low")
            if not p.startswith(".github/ISSUE_TEMPLATE/") and not VENDOR_FILES.match(base):
                for m in re.finditer(r"\b(TODO|FIXME|XXX|HACK)\b", ln):
                    repo.add("HYGIENE", "todo_marker", p, i, "unresolved %s marker" % m.group(1), ln, "low")
                if re.search(r"(?i)\bplaceholder\b", ln) and ext in SOURCE_EXTS:
                    repo.add("HYGIENE", "placeholder", p, i, "placeholder marker in source", ln, "low")
                if re.search(r"(?i)\bnot implemented\b", ln):
                    repo.add("HYGIENE", "not_implemented", p, i, "'not implemented' statement", ln, "info")
                if re.search(r"(raise\s+NotImplementedError|unimplemented!\(|todo!\()", ln):
                    repo.add("HYGIENE", "stub_body", p, i, "stub body / unimplemented macro", ln)
            if ext in SOURCE_EXTS and re.search(r"\b(?:print|printf|fprintf|NSLog|console\.log|System\.out\.println|eprintln!|dbg!)\s*\(.*\b(?:DEBUG|DBG|debug:|XXX)\b", ln):
                repo.add("HYGIENE", "debug_print", p, i, "debug print", ln, "low")
            if re.search(r"\b(pdb\.set_trace\s*\(|breakpoint\s*\(\s*\))", ln):
                repo.add("HYGIENE", "debug_print", p, i, "debugger breakpoint", ln, "low")
            if re.search(r"(@unittest\.skip(?!If|Unless)\b|@pytest\.mark\.skip(?:if)?\s*\(\s*(?:True\b)?\s*\)|pytest\.skip\s*\(|skipTest\s*\(|@unittest\.skipIf\s*\(\s*True\b)", ln):
                repo.add("HYGIENE", "test_skip", p, i, "unconditional test skip", ln)
            if re.search(r"\bassert\s*\(\s*(?:True|true|1|1\s*==\s*1|0\s*==\s*0|true\s*==\s*true)\s*\)|\bassert\s+(?:True|true|1\s*==\s*1|0\s*==\s*0)\b|assert_eq!\s*\(\s*(?:true|1)\s*,\s*(?:true|1)\s*\)", ln):
                repo.add("HYGIENE", "trivial_assert", p, i, "trivial assertion", ln)
        if not VENDOR_FILES.match(base) and p not in ("CODE_OF_CONDUCT.md", "SECURITY.md", "CITATION.cff") \
           and not p.startswith(("docs/blood-ref/", "docs/upstream/")):
            for i, ln in enumerate(lines, 1):
                for m in re.finditer(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", ln):
                    if re.search(r"(noreply|example\.|users\.noreply\.github\.com|@users\.github\.com)$", m.group(0)): continue
                    repo.add("HYGIENE", "email", p, i, "email address: %s" % m.group(0), ln, "low")
        if ext == ".py":
            try: tree = ast.parse(t)
            except SyntaxError: tree = None
            if tree:
                for n in ast.walk(tree):
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        body = [x for x in n.body if not (isinstance(x, ast.Expr) and isinstance(x.value, ast.Constant) and isinstance(x.value.value, str))]
                        if len(body) == 1:
                            b = body[0]
                            if isinstance(b, ast.Pass) or (isinstance(b, ast.Expr) and isinstance(b.value, ast.Constant) and b.value.value is Ellipsis) \
                               or (isinstance(b, ast.Raise) and isinstance(b.exc, ast.Name) and b.exc.id == "NotImplementedError"):
                                repo.add("HYGIENE", "stub_body", p, n.lineno, "stub function body: %s" % n.name, lines[n.lineno - 1] if n.lineno <= len(lines) else "")
# ---------------- CODE HEALTH ----------------
def check_loc(repo):
    for p in repo.files:
        if is_vendor(p): continue
        if os.path.splitext(p)[1].lower() not in SOURCE_EXTS and not p.lower().endswith(".md"): continue
        n = len(repo.lines(p))
        if n > repo.loc_budget: repo.add("CODE", "over_loc_budget", p, 1, "%d lines exceeds LOC budget %d" % (n, repo.loc_budget), "", "low")
def check_artifacts(repo):
    for p in repo.files:
        if is_vendor(p): continue
        if ARTIFACT_RE.search(p):
            repo.add("CODE", "committed_artifact", p, 1, "committed build/generated artifact", "", "high"); continue
        try:
            magic = open(os.path.join(repo.root, p), "rb").read(4)
            if magic in (b"\x7fELF", b"\xfe\xed\xfa\xce", b"\xce\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"MZ\x90\x00"):
                repo.add("CODE", "committed_artifact", p, 1, "committed compiled binary", "", "high")
        except OSError: pass
def norm_ast_fn(node):
    node = copy.deepcopy(node)
    class N(ast.NodeTransformer):
        def visit_FunctionDef(self, n):
            n.name = "F"; n.decorator_list = []; n.returns = None
            for a in list(n.args.args) + list(n.args.posonlyargs) + list(n.args.kwonlyargs): a.arg = "A"
            if n.args.vararg: n.args.vararg.arg = "A"
            if n.args.kwarg: n.args.kwarg.arg = "A"
            if n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant) and isinstance(n.body[0].value.value, str):
                n.body = n.body[1:]
            return self.generic_visit(n)
        visit_AsyncFunctionDef = visit_FunctionDef
        def visit_Name(self, n): n.id = "V"; return n
        def visit_arg(self, n): n.arg = "A"; return n
    return ast.dump(N().visit(node))
def extract_brace_funcs(text, ext):
    if ext == ".py": return []
    lines = text.splitlines(); funcs = []
    pat = re.compile(r"^\s*(?:(?:pub|priv|static|inline|extern|export|async)\s+)*(?:fn\s+|func\s+)?[\w:<>~*&\[\]]+\s+([A-Za-z_]\w*)\s*(?:\.[A-Za-z_]\w*)?\s*\([^;{}]*\)\s*(?:->[^{;]+|fails[^{;]+)?\s*\{")
    i = 0
    while i < len(lines):
        m = pat.match(lines[i])
        if m and "=" not in lines[i].split("{")[0] and not lines[i].strip().startswith(("if ", "for ", "while ", "switch ", "else ")):
            name = m.group(1); depth = 0; j = i; started = False
            while j < len(lines):
                for ch in lines[j]:
                    if ch == "{": depth += 1; started = True
                    elif ch == "}": depth -= 1
                if started and depth <= 0: break
                j += 1
            if started and j < len(lines) and j - i + 1 <= 400:
                funcs.append((name, i + 1, j - i + 1, "\n".join(lines[i:j + 1])))
            i = j + 1
        else: i += 1
    return funcs
def norm_body(s):
    out = []
    for ln in s.splitlines():
        ln = re.sub(r"//.*$", "", ln)
        if not ln.lstrip().startswith("#include"): ln = re.sub(r"#.*$", "", ln)
        ln = re.sub(r"\s+", " ", ln).strip()
        if ln: out.append(ln)
    return "\n".join(out)
def check_duplicates_and_blocks(repo):
    def emit_groups(groups, kind):
        ordered = sorted(groups.values(), key=lambda it: (-len(it), -len({p for _, p, _, _, _ in it})))
        for items in ordered[:5]:
            first = items[0]; paths = sorted({p for _, p, _, _, _ in items})
            names = ", ".join("%s@%s:%d" % (n, p, l) for n, p, l, _, _ in items[:4])
            more = " (+%d more)" % (len(items) - 4) if len(items) > 4 else ""
            repo.add("CODE", "duplicate_function", first[3], first[4],
                "%d distinct duplicate normalized %s bodies across %d files (%s%s)" % (len(items), kind, len(paths), names, more), "", "low")
        if len(ordered) > 5:
            n = sum(len(x) for x in ordered[5:]); first = ordered[5][0]
            repo.add("CODE", "duplicate_function", first[3], first[4],
                "%d further duplicate-function groups (%d bodies) omitted from this summary" % (len(ordered) - 5, n), "", "low")
    py_keys = defaultdict(list)
    for p in repo.files:
        if not p.endswith(".py") or is_vendor(p): continue
        t = repo.text(p)
        if not t: continue
        try: tree = ast.parse(t)
        except SyntaxError: continue
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                span = getattr(n, "end_lineno", n.lineno) - n.lineno + 1
                bodysrc = ast.dump(ast.Module(body=n.body, type_ignores=[]))
                if span < 5 or len(bodysrc) < 120: continue
                try: key = norm_ast_fn(n)
                except Exception: key = norm_body("\n".join(repo.lines(p)[n.lineno - 1:n.lineno - 1 + span]))
                py_keys[key].append((n.name, p, n.lineno, span))
    py_groups = {}
    for locs in py_keys.values():
        uniq = sorted({(p, l) for _, p, l, _ in locs})
        if len(uniq) > 1:
            sig = tuple(sorted({p for _, p, _, _ in locs}))
            py_groups.setdefault(sig, []).append((locs[0][0], locs[0][1], locs[0][2], uniq[1][0], uniq[1][1]))
    emit_groups(py_groups, "Python function")
    br_keys = defaultdict(list)
    for p in repo.files:
        ext = os.path.splitext(p)[1].lower()
        if ext not in SOURCE_EXTS or ext == ".py" or is_vendor(p): continue
        t = repo.text(p)
        if not t: continue
        for name, line, span, body in extract_brace_funcs(t, ext):
            nb = norm_body(body)
            if span >= 6 and len(nb) >= 120: br_keys[nb].append((name, p, line, span))
    br_groups = {}
    for locs in br_keys.values():
        uniq = sorted({(p, l) for _, p, l, _ in locs})
        if len(uniq) > 1:
            sig = tuple(sorted({p for _, p, _, _ in locs}))
            br_groups.setdefault(sig, []).append((locs[0][0], locs[0][1], locs[0][2], uniq[1][0], uniq[1][1]))
    emit_groups(br_groups, "brace-language function")
    windows = defaultdict(list)
    for p in repo.files:
        if os.path.splitext(p)[1].lower() not in SOURCE_EXTS or is_vendor(p): continue
        t = repo.text(p)
        if not t: continue
        norm = []
        for i, ln in enumerate(t.splitlines(), 1):
            s = re.sub(r"\s+", " ", re.sub(r"//.*$", "", ln)).strip()
            if not s or s.startswith(("#!", "#include", "import ", "from ", "///")): s = ""
            norm.append((i, s))
        for i in range(len(norm) - 4):
            chunk = [norm[i + k][1] for k in range(5)]
            if any(not c for c in chunk) or not any(re.search(r"[;={}()]", c) for c in chunk) or len(set(chunk)) <= 1: continue
            windows[tuple(chunk)].append((p, norm[i][0]))
    used = set(); groups = {}
    for chunk, occ in sorted(windows.items(), key=lambda kv: -len(kv[1])):
        uniq_occ = list(dict.fromkeys(occ))
        if len(uniq_occ) < 3 or any((p, l) in used for p, l in uniq_occ): continue
        for p, l in uniq_occ:
            for k in range(5): used.add((p, l + k))
        sig = tuple(sorted({p for p, _ in uniq_occ}))
        g = groups.setdefault(sig, {"n": 0, "rep": uniq_occ[0], "first": uniq_occ[:4], "max": len(uniq_occ), "count": len(uniq_occ)})
        g["n"] += 1; g["max"] = max(g["max"], len(uniq_occ))
    ordered = sorted(groups.values(), key=lambda g: (-g["max"], -g["n"]))
    for g in ordered[:5]:
        locs = ", ".join("%s:%d" % x for x in g["first"])
        repo.add("CODE", "repeated_block", g["rep"][0], g["rep"][1],
            "%d distinct 5-line normalized blocks repeated %dx (e.g. %s%s)" % (g["n"], g["max"], locs,
            " ..." if g["count"] > 4 else ""), g["rep"][0], "low")
    if len(ordered) > 5:
        rest = ordered[5:]
        repo.add("CODE", "repeated_block", rest[0]["rep"][0], rest[0]["rep"][1],
            "%d further repeated-block groups (%d distinct blocks) omitted from this summary" % (len(rest), sum(g["n"] for g in rest)), "", "low")
def check_unused(repo):
    corpus = {}
    for p in repo.files:
        if is_vendor(p): continue
        t = repo.text(p)
        if t is not None: corpus[p] = t
    alltext = "\n".join(corpus.values())
    counts = Counter(re.findall(r"\b[A-Za-z_]\w*\b", alltext))
    for p, t in corpus.items():
        if p.endswith(".py"):
            try: tree = ast.parse(t)
            except SyntaxError: continue
            for n in tree.body:
                names = []
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("_") and not n.name.startswith("__"):
                    names.append((n.name, n.lineno, "function"))
                elif isinstance(n, ast.Assign):
                    for tg in n.targets:
                        if isinstance(tg, ast.Name) and tg.id.startswith("_") and not tg.id.startswith("__"):
                            names.append((tg.id, n.lineno, "const"))
                for name, line, kind in names:
                    if counts[name] <= 1:
                        repo.add("CODE", "unused_private", p, line, "unused private %s: %s" % (kind, name), "", "low")
        if p.endswith(".blood"):
            for i, ln in enumerate(t.splitlines(), 1):
                m = re.match(r"^\s*priv\s+(?:fn|const)\s+([A-Za-z_]\w*)", ln)
                if m and counts[m.group(1)] <= 1:
                    repo.add("CODE", "unused_private", p, i, "unused private symbol: %s" % m.group(1), ln, "low")
        if p.endswith((".c", ".h", ".cpp", ".hpp")):
            for i, ln in enumerate(t.splitlines(), 1):
                m = re.match(r"^(?:static\s+)(?:inline\s+)?(?:const\s+)?[\w:<>*]+\s+([A-Za-z_]\w*)\s*\([^;]*\)\s*\{?", ln)
                if m and not re.search(r"\bmain\s*\(", ln) and counts[m.group(1)] <= 1:
                    repo.add("CODE", "unused_private", p, i, "unused static symbol: %s" % m.group(1), ln, "medium")
def check_orphans(repo):
    allowed = {"__init__.py", "package.blood", "workspace.blood", "main.blood", "demo.blood"}
    globs = set()
    for p in repo.files:
        if is_vendor(p): continue
        t = repo.text(p)
        if t is None: continue
        for g in re.findall(r"[A-Za-z0-9_./*-]*\*[A-Za-z0-9_./*-]*\.[A-Za-z0-9]+", t):
            if len(g) <= 80 and not g.startswith("**"): globs.add(g)
    for p in repo.files:
        if is_vendor(p) or os.path.splitext(p)[1].lower() not in SOURCE_EXTS: continue
        base = os.path.basename(p)
        if base in allowed or p.startswith(("tools/build_", "tools/install_")): continue
        stem = os.path.splitext(base)[0]; found = False
        for q in repo.files:
            if q == p or is_vendor(q): continue
            t = repo.text(q)
            if t is None: continue
            if base in t or (len(stem) >= 3 and re.search(r"(?<![A-Za-z0-9_])" + re.escape(stem) + r"(?![A-Za-z0-9_])", t)):
                found = True; break
        if not found:
            found = any(fnmatch.fnmatch(p, g) or fnmatch.fnmatch(base, g) or fnmatch.fnmatch(p, g.lstrip("./")) for g in globs)
        if not found: repo.add("CODE", "orphan_source", p, 1, "source file not referenced by build/tests/docs", "", "low")
def run_scan(repo_path, all_files=False, loc_budget=1500, allow_path=None):
    repo = Repo(repo_path, all_files, loc_budget)
    check_claims(repo); check_hygiene(repo); check_loc(repo); check_artifacts(repo)
    check_duplicates_and_blocks(repo); check_unused(repo); check_orphans(repo)
    entries, problems = parse_allowlist(repo, allow_path)
    for rule, path, line, msg in problems: repo.add("ALLOWLIST", rule, path, line, msg, "", "high")
    kept = []
    for f in repo.findings:
        sup = next((e for e in entries if allow_matches(e, f)), None)
        if sup:
            f2 = dict(f); f2["suppressed_by"] = sup["heading"]; f2["reason"] = sup["reason"]; repo.suppressed.append(f2)
        else: kept.append(f)
    repo.findings = kept; counts = defaultdict(lambda: defaultdict(int))
    for f in repo.findings: counts[f["category"]][f["rule"]] += 1
    return repo, counts
def render_md(repo_path, counts, findings, suppressed):
    out = ["# Bullshit scan — %s" % repo_path, "",
           "**Findings:** %d non-allowlisted, %d allowlisted/suppressed" % (len(findings), len(suppressed)), "",
           "| Category | Rule | Count |", "|---|---|---:|"]
    for cat in sorted(counts):
        for rule in sorted(counts[cat]): out.append("| %s | %s | %d |" % (cat, rule, counts[cat][rule]))
    if not counts: out.append("| — | — | 0 |")
    out.append("")
    order = {"high": 0, "med": 1, "low": 2, "info": 3}
    for cat in sorted({f["category"] for f in findings}):
        out += ["## %s" % cat, ""]
        for f in sorted([f for f in findings if f["category"] == cat], key=lambda f: (order.get(f["severity"], 9), f["rule"], f["path"], f["line"])):
            out.append("- `%s:%s` **[%s/%s]** `%s` — %s%s" % (f["path"], f["line"], f["category"], f["rule"], f["severity"], f["message"],
                (" — `%s`" % f["snippet"].replace("`", "'")) if f["snippet"] else ""))
        out.append("")
    if suppressed:
        out += ["## Suppressed by allowlist", ""]
        for f in suppressed:
            out.append("- `%s:%s` [%s/%s] — %s (reason: %s)" % (f["path"], f["line"], f["category"], f["rule"], f["suppressed_by"], f.get("reason", "")))
        out.append("")
    return "\n".join(out) + "\n"
def self_test():
    with tempfile.TemporaryDirectory() as d:
        files = {
            "README.md": "# Demo\n\nRuns at **987.6 tok/s** and 4321 MiB.\nA [missing link](docs/nope.md) and `src/not_there.py`.\nEvidence: 555.5 tok/s and 321.2 tok/s.\n\n\n\nFeature X is supported.\n",
            "bench/results/r.json": json.dumps({"prefill_tok_s": 123.4, "parity": "12/12"}),
            "docs/VERIFICATION.md": "Evidence log: 555.5 tok/s, 12/12 parity\n",
            "docs/stats/w3.json": json.dumps({"prefill_tok_s": 321.2}),
            "allow/src.py": ("import os\ndef _unused_helper(x):\n    return x + 1\n"
                "def dup_a(x):\n    y = x + 2\n    if y > 3:\n        y = y * 5\n    return y + 7\n"
                "def dup_b(x):\n    y = x + 2\n    if y > 3:\n        y = y * 5\n    return y + 7\n"
                "key = 'sk-" + "a" * 24 + "'\np = '/" + "home/alice/project'\nq = '" + TMP_OC + "/x'\n"
                "# old code block\n# value = compute(1, 2)\n# return value\n"
                "def show():\n    print('DEBUG value', 1)\ndef t():\n    assert True\n# TODO fix this\n"),
            "skip/skipped.py": "import unittest\n@unittest.skip('later')\ndef test_x():\n    pass\n",
            "orphan/never_used.py": "def orphan():\n    return 3\n",
            "gen/fake.spv": "fake",
            "rep/a.py": "def a(x):\n    a1 = x + 10\n    a2 = a1 * 2\n    a3 = a2 - 5\n    a4 = a3 / 3\n    return a4\n",
            "rep/b.py": "def b(x):\n    a1 = x + 10\n    a2 = a1 * 2\n    a3 = a2 - 5\n    a4 = a3 / 3\n    return a4\n",
            "rep/c.py": "def c(x):\n    a1 = x + 10\n    a2 = a1 * 2\n    a3 = a2 - 5\n    a4 = a3 / 3\n    return a4\n",
            "docs/BULLSHIT_ALLOW.md": "# Allow\n\n## allow/src.py\n- reason: fixture\n- owner: tester\n- expiry: 2099-01-01\n- rule: personal_path\n"}
        for p, c in files.items():
            fp = os.path.join(d, p); os.makedirs(os.path.dirname(fp), exist_ok=True); open(fp, "w").write(c)
        repo, counts = run_scan(d, all_files=True, loc_budget=50)
        rules = {f["rule"] for f in repo.findings}
        need = {"unmatched_number","broken_link","untested_claim","secret_openai_key","tmp_opencode","todo_marker",
                "commented_code","debug_print","trivial_assert","test_skip","duplicate_function","unused_private",
                "orphan_source","committed_artifact","repeated_block"}
        miss = need - rules
        assert not miss, "self-test missing rules: %s" % sorted(miss)
        assert not any(f["rule"] == "personal_path" for f in repo.findings), "allowlist failed to suppress"
        assert any(f.get("rule") == "personal_path" for f in repo.suppressed), "suppressed not recorded"
        assert not any(f["rule"] == "unmatched_number" and "123.4" in f["message"] for f in repo.findings), "evidence match failed"
        assert any(f["rule"] == "unmatched_number" and "987.6" in f["message"] for f in repo.findings), "claim miss"
        assert not any(f["rule"] == "unmatched_number" and ("555.5" in f["message"] or "321.2" in f["message"]) for f in repo.findings), "docs/VERIFICATION or docs/stats evidence mapping failed"
        bad = os.path.join(d, "docs/BULLSHIT_ALLOW.md")
        open(bad, "a").write("\n## orphan/never_used.py\n- reason: x\n- owner: y\n- expiry: 2000-01-01\n\n## skip/skipped.py\n- reason: missing owner\n- expiry: 2099-01-01\n")
        repo2, _ = run_scan(d, all_files=True, loc_budget=50)
        r2 = {f["rule"] for f in repo2.findings}
        assert "expired" in r2 and "missing_field" in r2, "allowlist validation failed: %s" % r2
        print("self-test OK (%d fixture findings)" % len(repo.findings))
        return 0
def main(argv=None):
    ap = argparse.ArgumentParser(description="truth/hygiene/code-health scanner")
    ap.add_argument("repo", nargs="?"); ap.add_argument("--all", action="store_true")
    ap.add_argument("--check", action="store_true"); ap.add_argument("--json", metavar="OUT"); ap.add_argument("--md", metavar="OUT")
    ap.add_argument("--loc-budget", type=int, default=1500); ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--allowlist", metavar="FILE", help="override allowlist path (default docs/BULLSHIT_ALLOW.md)")
    a = ap.parse_args(argv)
    if a.self_test: return self_test()
    if not a.repo: ap.error("REPO required (or --self-test)")
    repo, counts = run_scan(a.repo, a.all, a.loc_budget, a.allowlist); md = render_md(a.repo, counts, repo.findings, repo.suppressed)
    if a.md:
        os.makedirs(os.path.dirname(os.path.abspath(a.md)), exist_ok=True); open(a.md, "w").write(md)
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump({"repo": os.path.abspath(a.repo), "counts": {c: dict(counts[c]) for c in counts},
            "total": len(repo.findings), "suppressed": len(repo.suppressed), "findings": repo.findings,
            "allowlisted": repo.suppressed}, open(a.json, "w"), indent=1)
    if not a.md and not a.json:
        a.md = "bullshit-report.md"; open(a.md, "w").write(md)
    sys.stdout.write("findings=%d suppressed=%d\n" % (len(repo.findings), len(repo.suppressed)))
    return 1 if a.check and repo.findings else 0
if __name__ == "__main__": sys.exit(main())
