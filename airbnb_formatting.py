def format_docs(docs) -> str:
    entries = []
    for i, d in enumerate(docs, start=1):
        name = d.metadata.get("name", "Unknown listing")
        neighbourhood = d.metadata.get("neighbourhood", "Unknown neighbourhood")
        price = d.metadata.get("price")
        price_text = f"${price:.0f}" if price is not None else "price not listed"
        entries.append(f"[{i}] {name} — {neighbourhood} — {price_text}\n{d.page_content}")
    return "\n\n---\n\n".join(entries)