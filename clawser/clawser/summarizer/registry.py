from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SectionSpec:
    name: str
    title: str
    template: str
    default_enabled: bool = True


SECTIONS = {
    "header": SectionSpec("header", "Header", "header.j2"),
    "board": SectionSpec("board", "Board", "board.j2"),
    "trends": SectionSpec("trends", "Trends", "trends.j2"),
    "key_moments": SectionSpec("key_moments", "Key Moments", "key_moments.j2"),
    "derived": SectionSpec("derived", "Derived Metrics", "derived.j2"),
    "model_view": SectionSpec("model_view", "Model View", "model_view.j2"),
    "similar_boards": SectionSpec("similar_boards", "Similar Boards", "similar_boards.j2"),
    "closing": SectionSpec("closing", "Closing", "closing.j2"),
}
