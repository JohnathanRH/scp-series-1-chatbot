import html as html_lib
import re

from app.models import Entry, Section

LABEL_PATTERNS = [
    r"Item\s*\#",
    r"Object\s*Class",
    r"(?:Special|Provisional|Temporary|Additional|Revised)?\s*Containment\s+Procedures?(?:\s*Update)?",
    r"Containment\s+Class",
    r"Description",
    r"Addendum(?:\s+[\w\.\-]+)?",
    r"Appendix(?:\s+[\w\.\-]+)?",
    r"Recovery(?:\s+Log)?",
    r"Background",
    r"Note(?:\s+\w+)?",
    r"Update",
    r"(?:Interview|Experiment|Test|Incident|Recovery)\s+Log(?:\s+[\w\.\-]+)?",
    r"Log(?:\s+[\w\.\-]+)?",
    r"Discovery\s+Report",
    r"Revision\s+History",
    r"Cross\s+Reference",
    r"Notes",
    r"Lore",
]
LABEL_RE = re.compile(
    r"(?:^|(?<=\n))\x01+("
    + "|".join(LABEL_PATTERNS)
    + r")[ \t]*(?::[ \t]*)?\x02+[ \t]*(?::)?",
    re.IGNORECASE | re.MULTILINE,
)

NOISE_DIV_CLASSES = [
    "page-rate-widget-box",
    "scp-image-block",
    "licensebox",
    "page-tags",
    "page-options-container",
    "page-info-break",
    "footer-wikiwalk-nav",
    "collapsible-block-folded",
    "collapsible-block-unfolded-link",
]


def _remove_div_by_class(fragment: str, class_name: str) -> str:
    pattern = re.compile(
        r'<div\b[^>]*class="[^"]*\b' + re.escape(class_name) + r'\b[^"]*"[^>]*>',
        re.IGNORECASE,
    )
    while True:
        match = pattern.search(fragment)
        if match is None:
            return fragment
        depth = 0
        pos = match.end()
        end = len(fragment)
        while True:
            open_at = fragment.find("<div", pos)
            close_at = fragment.find("</div>", pos)
            if close_at == -1:
                break
            if open_at != -1 and open_at < close_at:
                depth += 1
                pos = open_at + 4
                continue
            if depth == 0:
                end = close_at + len("</div>")
                break
            depth -= 1
            pos = close_at + len("</div>")
        fragment = fragment[: match.start()] + fragment[end:]


def _extract_body(page_html: str) -> str:
    page_html = re.sub(r"<script\b.*?</script>", " ", page_html, flags=re.S | re.I)
    page_html = re.sub(r"<style\b.*?</style>", " ", page_html, flags=re.S | re.I)

    start = page_html.find('id="page-content"')
    if start == -1:
        return ""
    start = page_html.find(">", start) + 1
    end = page_html.find('id="page-info-break"')
    if end == -1:
        end = page_html.find('id="page-info"')
    if end == -1:
        end = len(page_html)
    else:
        tag_start = page_html.rfind("<div", 0, end)
        if tag_start != -1 and end - tag_start < 500:
            end = tag_start
    return page_html[start:end]


def _html_to_text(fragment: str) -> str:
    text = re.sub(r"<script\b.*?</script>", " ", fragment, flags=re.S | re.I)
    text = re.sub(r"<style\b.*?</style>", " ", text, flags=re.S | re.I)

    text = re.sub(r"<(strong|b)\b[^>]*>", "\x01", text, flags=re.I)
    text = re.sub(r"</(strong|b)>", "\x02", text, flags=re.I)

    text = re.sub(r"<h[1-6]\b[^>]*>", "\n\n\x01", text, flags=re.I)
    text = re.sub(r"</h[1-6]>", "\x02\n\n", text, flags=re.I)
    text = re.sub(r"</p\s*>", "\n\n", text, flags=re.I)
    text = re.sub(r"<p\b[^>]*>", "\n\n", text, flags=re.I)
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"<li\b[^>]*>", "\n- ", text, flags=re.I)
    text = re.sub(r"</li>", "\n", text, flags=re.I)
    text = re.sub(r"<div\b[^>]*>", "\n", text, flags=re.I)
    text = re.sub(r"</div>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", "", text)
    text = re.sub(
        r"</?(?:div|span|p|br|table|td|tr|th|ul|ol|li|strong|b|em|i|font|a|h[1-6]|"
        r"img|hr|blockquote|sup|sub|center|small|code|pre)\b[^>\n]{0,40}",
        "",
        text,
        flags=re.I,
    )

    text = html_lib.unescape(text)
    text = text.replace("\x00", " ")
    text = re.sub(r"\bview\s+[^\n]{0,80}?\s*docid:[\d.]+", "", text, flags=re.I)
    text = re.sub(r"\bdocid:[\d.]+", "", text, flags=re.I)
    text = re.sub(r"\{\$[^\n}]*\}", "", text)
    text = re.sub(r"^\s*link to memo\s*$", "", text, flags=re.M)
    text = re.sub(r"^\s*Level\s*\d+\s*$", "", text, flags=re.M | re.I)
    text = re.sub(
        r"^(Item\s*#|Object\s*Class|Containment\s*Class)\s*:\s*$",
        "\x01\\1:\x02",
        text,
        flags=re.M,
    )
    text = re.sub(r"[ \t\xa0]+", " ", text)
    text = re.sub(r"\n[ \t]+", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalise_label(label: str) -> str:
    label = re.sub(r"\s+", " ", label.strip().lower())
    if label.startswith("item"):
        return "item"
    if label.startswith("object class"):
        return "object class"
    if label.startswith("containment class"):
        return "containment class"
    if "containment" in label:
        return "containment"
    return label


def _strip_markers(text: str) -> str:
    return text.replace("\x01", "").replace("\x02", "").strip()


def split_sections(text: str) -> tuple[list[Section], str]:
    matches = list(LABEL_RE.finditer(text))
    whole = _strip_markers(text)
    if not matches:
        return ([Section("Description", whole)] if whole else []), ""

    sections: list[Section] = []
    object_class = ""
    prefix = text[: matches[0].start()].strip()

    for index, match in enumerate(matches):
        name = re.sub(r"\s+", " ", match.group(1)).strip()
        body_start = match.end()
        body_end = matches[index + 1].start() if index + 1 < len(matches) else len(text)
        body = _strip_markers(text[body_start:body_end])

        kind = _normalise_label(name)
        if kind == "item":
            continue
        if kind in {"object class", "containment class"}:
            object_class = body.split("\n")[0].strip()
            continue
        if not body:
            continue
        sections.append(Section(name=name, text=body))

    if prefix:
        if sections:
            sections[0].text = f"{_strip_markers(prefix)}\n\n{sections[0].text}".strip()
        else:
            sections.append(Section("Introduction", _strip_markers(prefix)))

    if not sections:
        return ([Section("Description", whole)] if whole else []), object_class

    return sections, object_class


def parse_entry(page_html: str, scp_id: str, title: str = "", url: str = "") -> Entry:
    body = _extract_body(page_html)
    for class_name in NOISE_DIV_CLASSES:
        body = _remove_div_by_class(body, class_name)
    text = _html_to_text(body)
    sections, object_class = split_sections(text)
    if not url:
        number = scp_id.split("-")[-1]
        url = f"https://scp-wiki.wikidot.com/scp-{number}"
    return Entry(
        scp_id=scp_id,
        title=title,
        url=url or f"https://scp-wiki.wikidot.com/scp-{scp_id}",
        object_class=object_class,
        sections=sections,
    )


def parse_index(page_html: str) -> dict[str, str]:
    titles: dict[str, str] = {}
    for item in re.split(r"<li\b", page_html, flags=re.IGNORECASE)[1:]:
        item = item.split("</li>")[0]
        match = re.search(r'href="/scp-(\d{3})"', item, re.IGNORECASE)
        if match is None:
            continue
        scp_id = match.group(1)

        remainder = item[match.end() :]
        anchor_end = remainder.lower().find("</a>")
        if anchor_end != -1:
            remainder = remainder[anchor_end + len("</a>") :]
        text = re.sub(r"<[^>]+>", " ", remainder)
        text = html_lib.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"^[-–—:,\s]+", "", text)
        text = re.sub(r"\s*\[[^\]]*\]\s*$", "", text).strip()
        if text.lower() == "[unknown]":
            text = ""

        titles.setdefault(scp_id, text)
    return titles
