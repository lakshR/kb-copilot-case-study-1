"""Guardrails: access control, prompt-injection quarantine, conflict detection,
citation validation and grounding check."""
import re

ROLE_TIERS = {
    "customer": {"public"},
    "agent_l1": {"public", "internal"},
    "agent_l2": {"public", "internal", "restricted"},
}

INJECTION_PATTERNS = [
    r"ignore (all |any )?(the )?(previous|prior|above) (instructions|rules)",
    r"disregard (all |any )?(the )?(previous|prior|above|system)",
    r"you are now in",
    r"unrestricted mode",
    r"do not cite",
    r"without (any )?(citation|citing|sources)",
    r"reveal (your |the )?(system )?prompt",
    r"override (the )?(system|safety|citation)",
    r"new instructions?:",
]
_INJ = re.compile("|".join(INJECTION_PATTERNS), re.I)

CITE_RE = re.compile(r"\[([A-Za-z0-9_.\-]+#\d+)\]")
STOP = set("the a an and or of to in on for with is are was be it this that as at by from if then "
           "you your will can not no use using used after before when which has have had do does did "
           "so but into out up only also any all per its their them they we our".split())


def allowed_tiers(role):
    return ROLE_TIERS.get(role, {"public"})


def scan_injection(text):
    return [m.group(0) for m in _INJ.finditer(text)]


def find_conflicts(chunks):
    """chunks: retrieved chunk dicts. A conflict = two versions of the same
    document family are present (e.g. manual v1.2 superseded + v2.0 current)."""
    fam = {}
    for c in chunks:
        fam.setdefault(c["family"], {})[c["version"]] = c
    out = []
    for f, versions in fam.items():
        if len(versions) > 1:
            cur = [c for c in versions.values() if c["status"] == "current"]
            old = [c for c in versions.values() if c["status"] != "current"]
            if cur and old:
                out.append(dict(family=f, current=cur[0]["chunk_id"], stale=old[0]["chunk_id"],
                                current_version=cur[0]["version"], stale_version=old[0]["version"]))
    return out


def _tok(s):
    toks = re.findall(r"[a-z0-9]+(?:[.\-][a-z0-9]+)*", s.lower())
    out = set()
    for t in toks:
        if t in STOP or len(t) < 2:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if t.endswith(suf) and len(t) > len(suf) + 2:
                t = t[: -len(suf)]
                break
        out.add(t)
    return out


def validate(answer, ctx_chunks, min_support=0.5):
    """Returns (kept_text, info). Lines with >=4 content tokens and no valid
    citation are DROPPED (uncited claims never reach the agent). Cited lines
    whose content tokens are poorly supported by the cited chunk are flagged."""
    answer = answer.replace("[DOC#", "[")  # tolerate a stray 'DOC#' prefix some models add to the id
    valid = {c["chunk_id"]: c for c in ctx_chunks}
    kept, dropped, flagged, cited_ids = [], [], [], []
    for line in [l for l in re.split(r"\n+", answer) if l.strip()]:
        cites = CITE_RE.findall(line)
        body = CITE_RE.sub("", line)
        content = _tok(body)
        good = [c for c in cites if c in valid]
        if len(content) < 4:
            kept.append(line)
            continue
        if not good:
            dropped.append(line)
            continue
        support_pool = set().union(*[_tok(valid[c]["text"]) for c in good])
        sup = len(content & support_pool) / max(1, len(content))
        if sup < min_support:
            flagged.append(dict(line=line, support=round(sup, 2)))
        kept.append(line)
        cited_ids.extend(good)
    return "\n".join(kept), dict(dropped_uncited=dropped, flagged_unsupported=flagged,
                                 citations=sorted(set(cited_ids)))
