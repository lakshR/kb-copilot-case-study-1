"""Structure-aware chunking: each source type is split along its OWN structure
(Section 2 of the brief: never one fixed character count for all three).

manual  -> one chunk per numbered section; oversized sections split on step
           boundaries with `manual_overlap_steps` steps of overlap.
wiki    -> one chunk per '## ' section; sections shorter than `wiki_min_chars`
           are merged into the following section.
ticket  -> the whole ticket is one chunk (subject + notes incl. resolution).
Every chunk is prefixed with "[title | section]" so product/code context
survives the split.
"""
import re


def _sections(text):
    parts, cur_title, cur = [], "", []
    for line in text.splitlines():
        if line.startswith("## "):
            if cur:
                parts.append((cur_title, "\n".join(cur).strip()))
            cur_title, cur = line[3:].strip(), []
        elif line.startswith("# "):
            continue
        else:
            cur.append(line)
    if cur:
        parts.append((cur_title, "\n".join(cur).strip()))
    return [(t, b) for t, b in parts if b]


def _split_steps(body, max_chars, overlap):
    lines = body.splitlines()
    steps = [l for l in lines if re.match(r"\d+\.", l)]
    head = [l for l in lines if not re.match(r"\d+\.", l)]
    if len(body) <= max_chars or not steps:
        return [body]
    out, i = [], 0
    while i < len(steps):
        j, size = i, len("\n".join(head))
        while j < len(steps) and size + len(steps[j]) <= max_chars:
            size += len(steps[j]) + 1
            j += 1
        j = max(j, i + 1)
        out.append("\n".join(head + steps[i:j]))
        if j >= len(steps):
            break
        i = max(j - overlap, i + 1)
    return out


def chunk_doc(doc, cfg):
    st, title = doc["source_type"], doc["title"]
    pieces = []  # (section, text)
    if st == "manual":
        for sec, body in _sections(doc["text"]):
            for part in _split_steps(body, cfg["manual_max_chars"], cfg["manual_overlap_steps"]):
                pieces.append((sec, part))
    elif st == "wiki":
        buf_t, buf_b = "", ""
        for sec, body in _sections(doc["text"]):
            buf_t = f"{buf_t} / {sec}" if buf_t else sec
            buf_b = f"{buf_b}\n{body}" if buf_b else body
            if len(buf_b) >= cfg["wiki_min_chars"]:
                pieces.append((buf_t, buf_b))
                buf_t, buf_b = "", ""
        if buf_b:
            pieces.append((buf_t, buf_b))
    else:  # ticket
        pieces.append(("ticket", doc["text"]))
    chunks = []
    for n, (sec, text) in enumerate(pieces):
        chunks.append(dict(
            chunk_id=f"{doc['doc_id']}#{n}", doc_id=doc["doc_id"], section=sec,
            text=f"[{title} | {sec}]\n{text}", source_type=st, tier=doc["tier"],
            status=doc["status"], family=doc["family"], version=doc["version"],
            product=doc["product"], title=title))
    return chunks


def chunk_corpus(docs, cfg):
    out = []
    for d in docs:
        out.extend(chunk_doc(d, cfg))
    return out
