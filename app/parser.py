"""Turn raw wikidot HTML into structured SCP entries.

The SCP wiki renders an entry as a series of paragraphs that open with a bold
lead-in label:

    <p><strong>Special Containment Procedures:</strong> SCP-002 is to remain ...

so the section structure is recoverable from the bold markers. Everything that is
not entry content (rating widget, image blocks, licence box, tag list, option
menus) is stripped first.
"""

import html as html_lib
import re

from app.models import Entry, Section

# Bold lead-in labels that start a new section. Anything else that happens to
# be bold (dialogue speakers, cross-reference links) stays inline.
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
# The colon sometimes sits inside the bold markers ("<strong>Description:</strong>"),
# sometimes just outside them ("<strong>Description</strong>:"), and sometimes not
# at all. Bold markers can also nest ("<strong><strong>Description</strong></strong>"),
# which is why the marker runs are matched with a "+" rather than exactly once.
# The label has to span the whole bold element, so a bold word in the middle of
# a sentence ("<b>Note</b> that ...") is not mistaken for a section lead-in.
LABEL_RE = re.compile(
    r"(?:^|(?<=\n))\x01+("
    + "|".join(LABEL_PATTERNS)
    + r")[ \t]*(?::[ \t]*)?\x02+[ \t]*(?::)?",
    re.IGNORECASE | re.MULTILINE,
)

# Div blocks that carry no entry content.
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
    """Remove a <div class="...class_name...">...</div> block, depth aware."""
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
    """Return the raw HTML of the entry body, without the site chrome.

    The cut point is the opening tag of the footer, so the dangling "<div"
    of the footer is not left behind in the text.
    """
    # Scripts hold site configuration, not entry content, and their strings
    # confuse the div depth counting in _remove_div_by_class.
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
        # Back up to the start of the element that owns the attribute, so its
        # opening tag is cut away with it.
        tag_start = page_html.rfind("<div", 0, end)
        if tag_start != -1 and end - tag_start < 500:
            end = tag_start
    return page_html[start:end]


def _html_to_text(fragment: str) -> str:
    text = re.sub(r"<script\b.*?</script>", " ", fragment, flags=re.S | re.I)
    text = re.sub(r"<style\b.*?</style>", " ", text, flags=re.S | re.I)

    # Bold markers are kept so section labels survive the flattening.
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
    # Any tag whose closing ">" was cut away by the body extraction is left
    # dangling - drop those too.
    text = re.sub(
        r"</?(?:div|span|p|br|table|td|tr|th|ul|ol|li|strong|b|em|i|font|a|h[1-6]|"
        r"img|hr|blockquote|sup|sub|center|small|code|pre)\b[^>\n]{0,40}",
        "",
        text,
        flags=re.I,
    )

    text = html_lib.unescape(text)
    text = text.replace("\x00", " ")
    # Wikidot cross-reference chrome: "view Mulhausen Report docid:00.023.603".
    text = re.sub(r"\bview\s+[^\n]{0,80}?\s*docid:[\d.]+", "", text, flags=re.I)
    text = re.sub(r"\bdocid:[\d.]+", "", text, flags=re.I)
    # The older wiki layout leaves placeholders and menu links behind.
    text = re.sub(r"\{\$[^\n}]*\}", "", text)
    text = re.sub(r"^\s*link to memo\s*$", "", text, flags=re.M)
    text = re.sub(r"^\s*Level\s*\d+\s*$", "", text, flags=re.M | re.I)
    # The older wiki layout writes its header labels as plain text instead of
    # bold lead-ins. Give them the same marker form, so one regex finds both.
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
        # The older wiki layout calls the object class "Containment Class".
        return "containment class"
    if "containment" in label:
        return "containment"
    return label


def _strip_markers(text: str) -> str:
    """Remove the bold markers used to carry section labels."""
    return text.replace("\x01", "").replace("\x02", "").strip()


def split_sections(text: str) -> tuple[list[Section], str]:
    """Split flattened entry text into named sections.

    Returns (sections, object_class).
    """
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
            # Everything we recognised was metadata (Item # / Object Class), so
            # the lead-in text is the entry's actual content.
            sections.append(Section("Introduction", _strip_markers(prefix)))

    if not sections:
        # No usable section at all - keep the entry as one section rather than
        # dropping it from the corpus.
        return ([Section("Description", whole)] if whole else []), object_class

    return sections, object_class


def parse_entry(page_html: str, scp_id: str, title: str = "", url: str = "") -> Entry:
    """Parse one cached entry page into an :class:`Entry`."""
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
    """Parse the series index page into {scp_id: title}.

    The index page is the only place the entry titles appear - the entry pages
    themselves only carry "SCP-002" in their <title> tag.

    The list is walked item by item rather than with one big regex, because
    some entries put their title inside a tag ("SCP-055 - <span>[unknown]</span>")
    and a naive pattern drops those entries from the corpus entirely.
    """
    titles: dict[str, str] = {}
    for item in re.split(r"<li\b", page_html, flags=re.IGNORECASE)[1:]:
        item = item.split("</li>")[0]
        match = re.search(r'href="/scp-(\d{3})"', item, re.IGNORECASE)
        if match is None:
            continue
        scp_id = match.group(1)

        # Everything after the link is the title, possibly wrapped in markup.
        remainder = item[match.end() :]
        anchor_end = remainder.lower().find("</a>")
        if anchor_end != -1:
            remainder = remainder[anchor_end + len("</a>") :]
        text = re.sub(r"<[^>]+>", " ", remainder)
        text = html_lib.unescape(text)
        text = re.sub(r"\s+", " ", text).strip()
        text = re.sub(r"^[-–—:,\s]+", "", text)
        # A trailing bracket note ("[Revised]") is not part of the title.
        text = re.sub(r"\s*\[[^\]]*\]\s*$", "", text).strip()
        if text.lower() == "[unknown]":
            text = ""

        # Keep the entry even when it has no usable title - a missing title
        # must not cost us the whole entry.
        titles.setdefault(scp_id, text)
    return titles
