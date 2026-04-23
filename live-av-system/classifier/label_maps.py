"""
classifier/label_maps.py
------------------------
Defines the label sets used throughout the system and the mapping from
GTZAN genre labels (output of the HuBERT music classifier) to our
custom genre and mood labels.

Why do we need this mapping?
  The HuBERT model outputs 10 GTZAN labels: blues, classical, country,
  disco, hiphop, jazz, metal, pop, reggae, rock. Our system uses 4 custom
  genres (Techno, Bollywood, Jazz, EDM) and 4 moods. This file bridges
  the two label spaces.

How to extend:
  1. Add new strings to GENRE_LABELS or MOOD_LABELS.
  2. Add entries to GTZAN_TO_GENRE / GTZAN_TO_MOOD for any new GTZAN labels
     or if you fine-tune the model with additional classes.
  3. Add corresponding entries to data/video_library.json.
"""

# ---------------------------------------------------------------------------
# Our custom label sets — must match values in video_library.json
# ---------------------------------------------------------------------------

GENRE_LABELS: list[str] = ["Techno", "Bollywood", "Jazz", "EDM"]

MOOD_LABELS: list[str] = ["dark", "energetic", "calm", "euphoric"]

TEMPO_LABELS: list[str] = ["slow", "medium", "fast"]

# ---------------------------------------------------------------------------
# GTZAN label → our genre
#
# GTZAN has 10 classes. Mapping rationale:
#   jazz      → Jazz       (direct match)
#   blues     → Jazz       (similar instruments, slow/mellow character)
#   classical → Jazz       (calm, structured, instrumental)
#   disco     → EDM        (dance floor origins of electronic dance music)
#   hiphop    → EDM        (beat-driven, production-heavy, shares DJ culture)
#   pop       → EDM        (high energy, mainstream, festival-friendly)
#   reggae    → Bollywood  (world music feel, rhythmic, culturally distinct)
#   country   → Bollywood  (storytelling folk music — closest to world genre)
#   metal     → Techno     (dark, intense, driving rhythm, industrial feel)
#   rock      → Techno     (driving beat, high energy, industrial character)
#
# How to extend: if you fine-tune the model with new classes, add them here.
# ---------------------------------------------------------------------------

GTZAN_TO_GENRE: dict[str, str] = {
    "blues":     "Jazz",
    "classical": "Jazz",
    "country":   "Bollywood",
    "disco":     "EDM",
    "hiphop":    "EDM",
    "jazz":      "Jazz",
    "metal":     "Techno",
    "pop":       "EDM",
    "reggae":    "Bollywood",
    "rock":      "Techno",
}

# ---------------------------------------------------------------------------
# GTZAN label → our mood
#
# Mapping rationale:
#   blues     → dark       (mournful, melancholic character)
#   classical → calm       (structured, serene, non-aggressive)
#   country   → energetic  (upbeat storytelling, lively)
#   disco     → euphoric   (pure dancefloor joy)
#   hiphop    → energetic  (swagger, movement, beat-driven energy)
#   jazz      → calm       (introspective, laid-back, late-night feel)
#   metal     → dark       (aggressive, heavy, intense)
#   pop       → euphoric   (uplifting, celebratory)
#   reggae    → calm       (relaxed, positive vibes, easy movement)
#   rock      → energetic  (driving rhythm, rebellious energy)
# ---------------------------------------------------------------------------

GTZAN_TO_MOOD: dict[str, str] = {
    "blues":     "dark",
    "classical": "calm",
    "country":   "energetic",
    "disco":     "euphoric",
    "hiphop":    "energetic",
    "jazz":      "calm",
    "metal":     "dark",
    "pop":       "euphoric",
    "reggae":    "calm",
    "rock":      "energetic",
}

# ---------------------------------------------------------------------------
# Fallback labels when the model returns an unmapped class
# ---------------------------------------------------------------------------

DEFAULT_GENRE = "EDM"
DEFAULT_MOOD  = "energetic"

# ---------------------------------------------------------------------------
# Legacy AudioSet mappings — kept for reference and test_pipeline.py
# Remove if fully migrating away from the AST/AudioSet model.
# ---------------------------------------------------------------------------

AUDIOSET_TO_GENRE: dict[int, str] = {
    0:  "EDM", 13: "EDM",  14: "EDM",  17: "Jazz",
    18: "EDM", 40: "Techno", 41: "Techno", 46: "EDM",
    47: "EDM", 48: "EDM",  57: "Bollywood", 58: "Bollywood",
    59: "Jazz", 69: "Jazz",
}

AUDIOSET_TO_MOOD: dict[int, str] = {
    0:  "energetic", 13: "energetic", 14: "energetic", 17: "calm",
    18: "euphoric",  40: "dark",      41: "dark",      46: "euphoric",
    47: "euphoric",  48: "euphoric",  57: "energetic", 58: "energetic",
    59: "calm",      69: "calm",
}
