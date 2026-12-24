"""Plain data structures shared across the pipeline."""

from dataclasses import dataclass, field


@dataclass
class Section:
    """One named section of an SCP entry (e.g. "Special Containment Procedures")."""

    name: str
    text: str


@dataclass
class Entry:
    """A parsed SCP entry."""

    scp_id: str
    title: str
    url: str
    object_class: str = ""
    sections: list[Section] = field(default_factory=list)

    @property
    def display_name(self) -> str:
        return f"{self.scp_id} - {self.title}" if self.title else self.scp_id

    @property
    def word_count(self) -> int:
        return sum(len(s.text.split()) for s in self.sections)


@dataclass
class Parent:
    """A chunk of context handed to the LLM (one wiki section, size-capped)."""

    parent_id: str
    scp_id: str
    title: str
    object_class: str
    section: str
    text: str
    header: str
    word_count: int


@dataclass
class Child:
    """A chunk that is embedded and scored at retrieval time."""

    chunk_id: str
    parent_id: str
    scp_id: str
    header: str
    body: str
    start_word: int

    @property
    def embed_text(self) -> str:
        """Exactly what gets embedded (the task prefix is added by the wrapper)."""
        return f"{self.header}\n{self.body}"
