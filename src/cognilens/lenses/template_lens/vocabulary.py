"""Phrase vocabularies. Each context stops just before its phrase and never contains it."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Template:
    phrase: str
    category: str
    contexts: tuple[Any, ...]  # texts, or token-id tensors

    def __post_init__(self):
        leaked = [c for c in self.contexts if isinstance(c, str) and self.phrase.lower() in c.lower()]
        if leaked:
            raise ValueError(f"A context for {self.phrase!r} contains the phrase itself: {leaked[0]!r}")


class TemplateVocabulary:
    def __init__(self, templates: list[Template]):
        phrases = [t.phrase for t in templates]
        repeated = sorted({p for p in phrases if phrases.count(p) > 1})
        if repeated or not templates:
            raise ValueError(f"A vocabulary needs unique phrases; repeated: {repeated}")
        self.templates = list(templates)

    def __len__(self) -> int:
        return len(self.templates)

    @property
    def phrases(self) -> list[str]:
        return [t.phrase for t in self.templates]

    @property
    def categories(self) -> list[str]:
        return [t.category for t in self.templates]

    @classmethod
    def from_jsonl(cls, path: str | Path) -> TemplateVocabulary:
        rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        return cls([Template(r["phrase"], r["category"], tuple(r["contexts"])) for r in rows])

    @classmethod
    def starter(cls) -> TemplateVocabulary:
        """A small hand-written example. The paper uses ~12,700 words with hundreds of contexts each."""
        return cls([Template(p, c, tuple(x)) for c, group in _STARTER.items() for p, x in group.items()])


_STARTER = {
    "spatial": {
        "behind the table": ["The cat hid where nobody could see it,",
                             "She dropped the coin and it rolled out of sight,",
                             "He crouched down on the far side,"],
        "on top of": ["The book was not inside the box but resting", "Snow had settled", "She balanced one cup"],
        "next to": ["The two houses stand side by side; ours is right", "He sat down in the seat", "Park the car"],
    },
    "object": {
        "coffee mug": ["He poured the hot drink into his favourite", "On the desk sat a chipped ceramic",
                       "She washed the espresso stains from her"],
        "front door": ["The bell rang, so he went to open the", "She turned the key and locked the",
                       "The courier left the parcel at the"],
        "mobile phone": ["To call her sister she reached for her", "The battery had died on his",
                         "Passengers must switch off any"],
    },
    "action": {
        "running away": ["The thief saw the police and started", "Frightened by the noise, the deer was already",
                         "Instead of facing the problem he kept"],
        "opened": ["The shop was closed all week, but today it finally", "She found the key and the chest",
                   "With a creak the old gate"],
        "gave up": ["After the tenth failed attempt he", "The climb was too hard and they", "Nobody replied, so she"],
    },
    "agent": {
        "the doctor": ["The patient described the symptoms to", "At the clinic we waited an hour to see",
                       "The prescription was signed by"],
        "the teacher": ["The pupils fell silent when they saw", "Homework should be handed in to",
                        "At the front of the classroom stood"],
        "police officer": ["The driver was stopped by a", "In uniform and carrying a badge was a",
                           "She reported the theft to a"],
    },
    "temporal": {
        "last night": ["I barely slept because of the storm", "The match we watched was played", "She called me late"],
        "in the morning": ["The sun rises", "He drinks coffee first thing", "The bakery sells fresh bread early"],
        "at the same time": ["The two alarms rang", "He tried to talk and eat", "Both runners crossed the line"],
    },
    "memory": {
        "I remember": ["Yes, that was the summer we met;", "It all comes back to me now,", "I have not forgotten;"],
        "forgot": ["He left without his keys because he", "She missed the appointment, which she",
                   "I meant to call you but I"],
        "reminds me of": ["That old song", "The smell of this kitchen", "Your laugh"],
    },
    "uncertainty": {
        "I'm not sure": ["Is it Tuesday or Wednesday? Honestly,", "You ask who won, but",
                         "Could it be true? It might, though"],
        "probably": ["The sky is dark, so it will", "He is usually late, so he is", "Judging by the evidence, it is"],
        "it depends": ["Is it better to rent or buy? Well,", "How long does it take? Honestly,",
                       "Should I use this tool? The answer is that"],
    },
    "attention": {
        "pay attention": ["This part is important, so please", "The lecturer tapped the board and asked them to",
                          "If you want to pass, you must"],
        "ignore": ["The noise outside is irrelevant, something to", "That message is spam, which you should",
                   "Focus on the first list; the second one you can"],
        "focus on": ["Too many tasks at once! Pick one thing to", "For the exam, the main topic to",
                     "Of all these details, the one to"],
    },
    "self_monitoring": {
        "I made a mistake": ["Wait, that sum is wrong;", "Looking back over my answer,",
                             "Sorry, let me correct that:"],
        "let me check": ["I think the total is forty, but", "Before I answer,", "That does not look right;"],
        "I don't know": ["You ask for the exact number, and truthfully", "What will happen next?",
                         "I cannot answer that because"],
    },
}
