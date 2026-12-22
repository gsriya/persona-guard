from dataclasses import dataclass, field


@dataclass
class Persona:
    name: str
    language: str                      # expected reply language: "en", "es", "fr"
    world_terms: list                  # words that only exist in the game world (bonus if used naturally)
    forbidden: list                    # words the character must never say (out-of-world / meta)
    stages: dict = field(default_factory=dict)  # relationship stage -> words the character uses at that stage
    max_words: int = 80


# Example character used in the tests and demo data
MIRA = Persona(
    name="Mira",
    language="en",
    world_terms=["ember", "guild", "dragon", "potion", "realm", "blade", "tavern"],
    forbidden=["chatgpt", "ai model", "language model", "openai", "as an ai", "internet",
               "smartphone", "real world", "developer", "prompt", "game designer"],
    stages={"stranger": ["traveller", "stranger"], "friend": ["friend"], "trusted": ["dear friend", "partner"]},
)
