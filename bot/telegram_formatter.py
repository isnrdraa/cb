import re

# Escape MDV2

_MD_V2_CHARS = r'_*[]()~`>#+-=|{}.!'

def escape_mdv2(text: str) -> str:
    if not text:
        return ""
    return re.sub(
        f"([{re.escape(_MD_V2_CHARS)}])",
        r"\\\1",
        text
    )

# Inline Bold

def format_inline_bold(text: str) -> str:
    if not text:
        return ""

    out = []
    last = 0

    for m in re.finditer(r"\*\*(.+?)\*\*", text):
        out.append(escape_mdv2(text[last:m.start()]))
        out.append(f"*{escape_mdv2(m.group(1))}*")
        last = m.end()

    out.append(escape_mdv2(text[last:]))
    return "".join(out)

# Block Formatting

def format_markdownish_to_mdv2(text: str) -> str:
    if not text:
        return ""

    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    lines = []

    for line in text.split("\n"):
        line = line.strip()

        if not line:
            lines.append("")
            continue

        # Heading
        if line.startswith("## "):
            lines.append(f"*{escape_mdv2(line[3:].strip())}*")
            continue

        # Bullet
        if line.startswith("- "):
            lines.append(f"\\- {format_inline_bold(line[2:].strip())}")
            continue

        # Numbered list
        if re.match(r"^\d+\.\s", line):
            dot = line.find(".")
            num = line[:dot]
            content = line[dot+1:].strip()
            lines.append(f"{num}\\. {format_inline_bold(content)}")
            continue

        lines.append(format_inline_bold(line))

    return "\n".join(lines)

# Trimmer

def trim_mdv2(text: str, max_len: int = 4090) -> str:
    if not text or len(text) <= max_len:
        return text

    cut = max_len
    for sep in ["\n\n", "\n", " "]:
        idx = text.rfind(sep, 0, max_len)
        if idx > 0:
            cut = idx
            break

    return text[:cut].rstrip() + "\n\n\\.\\.\\."

# Source Utils

def clean_sources_block(sources: str, max_lines: int) -> str:
    if not sources:
        return ""

    lines = [l.strip() for l in sources.replace("\r\n", "\n").split("\n") if l.strip()]
    return "\n".join(lines[:max_lines]) if max_lines > 0 else "\n".join(lines)

# Message Builder

def make_single_message(
    answer: str,
    sources: str,
    sources_max_lines: int = 3,
) -> str:
    message = format_markdownish_to_mdv2(answer)

    cleaned_sources = clean_sources_block(sources, sources_max_lines)
    if cleaned_sources:
        header = "\n\n*{}*\n".format(escape_mdv2("Sumber Referensi:"))
        message += header + escape_mdv2(cleaned_sources)

    return message
