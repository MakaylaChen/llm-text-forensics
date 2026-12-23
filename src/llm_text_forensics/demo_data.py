"""Self-contained synthetic benchmark corpus (zero external or competition data).

Provides illustrative passages across 16 topics written in distinct human and AI-like
stylometric registers for out-of-the-box demos and unit tests.
"""

from typing import List, Tuple

TOPICS: List[Tuple[str, str, str, str]] = [
    ("Voyager golden record", "the copper phonograph disc", "interstellar silence", "recorded laughter"),
    ("Renaissance domes", "Brunelleschi's double-shell vault", "Florence skyline", "herringbone brickwork"),
    ("Bioluminescence", "deep-sea lanternfish", "cold chemical light", "abyssal darkness"),
    ("Goedel incompleteness", "formal arithmetic axioms", "unprovable truths", "Hilbert's program"),
    ("Tidal estuaries", "saltmarsh cordgrass", "brackish currents", "migratory shorebirds"),
    ("Counterpoint music", "Baroque fugue voices", "harmonic tension", "interwoven melodies"),
    ("Urban heat islands", "asphalt thermal mass", "shaded street canopies", "summer nights"),
    ("Glacial moraines", "retreating alpine ice", "unsorted gravel ridges", "meltwater valleys"),
    ("Polynesian wayfinding", "star compass bearings", "ocean swell patterns", "double-hulled canoes"),
    ("Printing press", "movable lead type", "vernacular pamphlets", "European literacy"),
    ("Mycorrhizal networks", "underground fungal hyphae", "forest soil exchange", "birch and fir roots"),
    ("Magnetic compasses", "lodestone needles", "maritime navigation", "cloudy open seas"),
    ("Ceramic glazes", "wood-ash kiln firing", "vitreous silica coats", "stoneware bowls"),
    ("Clockwork escapements", "verge-and-foliot gears", "regular mechanical ticks", "medieval bell towers"),
    ("Coral bleaching", "symbiotic dinoflagellates", "warming reef waters", "calcium skeletons"),
    ("Prime sieves", "Eratosthenes' integer grid", "composite multiples", "sparse prime gaps"),
]


def build_synthetic_corpus() -> Tuple[List[str], List[str], List[str], List[int]]:
    """Return `(texts, binary_labels, model_labels, prompt_groups)` across 16 topics x 4 authors."""
    texts: List[str] = []
    binary_labels: List[str] = []
    model_labels: List[str] = []
    groups: List[int] = []

    for gid, (topic, noun, context, detail) in enumerate(TOPICS):
        # 1. Human-style: conversational contractions, straight apostrophes, concrete hedging, uneven sentence lengths
        t_human = (
            f"When you actually look at {topic.lower()}, {noun} isn't nearly as tidy as textbooks make it sound. "
            f"People kept running into weird edge cases in {context}, and half the time they just improvised around {detail}. "
            f"It's easy to romanticize the breakthrough now, isn't it? Still, if you ask anyone who's worked with this stuff firsthand, "
            f"they'll tell you it wasn't one big 'aha' moment—just years of trial, error, and messy notes."
        )
        # 2. AI-Style Alpha (spaced em-dash, semicolons, nominalization, formal structure)
        t_alpha = (
            f"Examining {topic.lower()} reveals a fundamental transformation — {noun} operates not merely as a technical artifact, "
            f"but as an enduring structural principle within {context}. Rather than relying on isolated improvisation, practitioners established "
            f"systematic calibration; consequently, {detail} became central to sustained reliability. "
            f"Through disciplined integration of form, function, and empirical observation, the discipline achieved remarkable coherence."
        )
        # 3. AI-Style Beta (curly apostrophes, participial opener, triadic cadence, zero contractions)
        t_beta = (
            f"Emerging quietly within {context}, {noun} reshapes our understanding of {topic.lower()}’s underlying architecture. "
            f"Within this intricate framework, researchers trace {detail}’s quiet influence across precision, resilience, and long-term adaptation. "
            f"It is not merely a static solution, but a luminous bridge connecting foundational theory to practical mastery, "
            f"quietly illuminating how enduring complexity unfolds from modest beginnings."
        )
        # 4. AI-Style Gamma (tight em-dashes, prepositional opener, formal contrast)
        t_gamma = (
            f"In the broader history of {topic.lower()}, {noun} stands as an instructive paradox—simple in conception, yet remarkably intricate in execution. "
            f"Across {context}, subtle variations in {detail} continuously refine performance, balance competing constraints, and stabilize outcomes. "
            f"Moreover, this interplay demonstrates that durable innovation rarely emerges from sudden upheaval; instead, it accumulates through patient refinement."
        )

        texts.extend([t_human, t_alpha, t_beta, t_gamma])
        binary_labels.extend(["human", "ai", "ai", "ai"])
        model_labels.extend(["human", "llm-alpha", "llm-beta", "llm-gamma"])
        groups.extend([gid, gid, gid, gid])

    return texts, binary_labels, model_labels, groups
