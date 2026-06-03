from __future__ import annotations


def optimize_context(chunks: list[dict], max_chunks: int | None = None) -> list[dict]:
    seen = set()
    unique = []
    for chunk in chunks:
        text = chunk.get("text", "")
        if text in seen:
            continue
        seen.add(text)
        unique.append(chunk)
    relevant = [c for c in unique if c.get("relevant", False)]
    irrelevant = [c for c in unique if not c.get("relevant", False)]
    keep = relevant + irrelevant[: max(0, (max_chunks or len(unique)) - len(relevant))]
    return keep[: max_chunks or len(keep)]


def context_token_counts(chunks: list[dict]) -> tuple[int, int, int]:
    total = int(sum(c.get("tokens", 0) for c in chunks))
    relevant = int(sum(c.get("tokens", 0) for c in chunks if c.get("relevant", False)))
    return total, relevant, max(total - relevant, 0)
