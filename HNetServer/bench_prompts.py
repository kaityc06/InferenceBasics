"""Deterministic prompts shared by bench_engine.py and bench_server.py (no torch import, so the load client stays light)."""

# fixed text the prompts are cut from (kept in the repo so prompts never change between code versions)
CORPUS = (
    "The harbor town woke slowly. Fishing boats knocked against the pier while gulls argued over scraps, and the "
    "baker on the corner pulled the first trays of bread from an oven that had been burning since before dawn. "
    "Nobody hurried here; the tide set the schedule, and the tide was in no rush. "
    "In the library on the hill, a student copied notes about rivers: how they carve valleys over thousands of "
    "years, how a delta forms where slow water drops its silt, and why a meander eventually cuts itself off into "
    "a quiet oxbow lake. She underlined the word sediment twice and wondered what the river remembered. "
    "Engineers measure a bridge by the loads it can carry, but the people who cross it every morning measure it "
    "by whether they get to work on time. Both measurements matter, and a good design has to satisfy each of them "
    "without pretending the other does not exist. "
    "A recipe for soup rarely tells you the most important step, which is tasting as you go. Salt, acid and heat "
    "all change while the pot simmers, so the cook who adjusts in small amounts ends up with a better bowl than "
    "the one who follows the card exactly and walks away. "
    "When the storm finally arrived it came sideways, pushing rain under doors and through the gaps in old window "
    "frames. The power flickered twice and then held, and the whole street seemed to let out a breath at once. "
    "Later, the children would argue about whether the thunder had shaken the house or only sounded like it had. "
    "Learning a new language feels like walking into a room where everyone already knows the rules of the game. "
    "At first every sentence is a puzzle; then, without noticing the moment it happened, you catch yourself "
    "laughing at a joke before you have translated it. "
)


def make_prompt(n_bytes, row):
    # rotate the corpus so different rows differ, then repeat it to the requested length (ASCII, so any cut is valid)
    off = (row * 397) % len(CORPUS)
    text = CORPUS[off:] + CORPUS[:off]
    return (text * (n_bytes // len(text) + 1))[:n_bytes]
