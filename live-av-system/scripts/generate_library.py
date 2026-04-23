"""
scripts/generate_library.py
---------------------------
Generates diffusion model prompts for all 48 video entries in
data/video_library.json and saves them to data/prompts.json.

This is a standalone utility — it does NOT call any API.
It builds the prompt strings locally so you can review and edit them
before submitting to a generation service.

Supported generation backends (add API calls as needed):
  - Stable Diffusion video (via Automatic1111 or ComfyUI API)
  - Runway Gen-2 (via https://api.runwayml.com)
  - Pika Labs API
  - Kling / Sora (when API becomes available)

Usage:
    cd live-av-system
    python scripts/generate_library.py

Output:
    data/prompts.json  — mapping of filename → {"prompt": str, "negative_prompt": str}
"""

import json
import logging
import os

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
LIBRARY_PATH = os.path.join(PROJECT_ROOT, "data", "video_library.json")
OUTPUT_PATH = os.path.join(PROJECT_ROOT, "data", "prompts.json")

# ---------------------------------------------------------------------------
# Genre-level style modifiers applied to all prompts for that genre.
# These are prefixed to the source_prompt from the library to ensure
# visual consistency across all clips of the same genre.
# ---------------------------------------------------------------------------
GENRE_STYLE_PREFIX: dict[str, str] = {
    "Techno": (
        "cinematic video loop, industrial techno aesthetic, "
        "high contrast, dark atmosphere, "
    ),
    "Bollywood": (
        "cinematic video loop, vibrant Bollywood aesthetic, "
        "rich saturated colours, festive atmosphere, "
    ),
    "Jazz": (
        "cinematic video loop, intimate jazz aesthetic, "
        "warm analogue film grain, soft lighting, "
    ),
    "EDM": (
        "cinematic video loop, electronic dance music aesthetic, "
        "LED lighting, festival stage, "
    ),
}

# Negative prompts prevent common generation artefacts.
# These are shared across all entries.
NEGATIVE_PROMPT = (
    "text, watermark, logo, subtitles, talking heads, faces, "
    "photorealistic people, low quality, blurry, artifacts, "
    "static image, letterbox, black bars"
)

# ---------------------------------------------------------------------------
# Stable Diffusion video-specific parameters (for Automatic1111 / ComfyUI)
# These are included in the output JSON as metadata.
# ---------------------------------------------------------------------------
SD_VIDEO_PARAMS = {
    "width": 1920,
    "height": 1080,
    "num_frames": 25,        # ~1 second at 25 fps (extend with loopback)
    "fps": 25,
    "motion_bucket_id": 127, # higher = more motion
    "noise_aug_strength": 0.02,
}


def build_prompt(entry: dict) -> str:
    """
    Construct a full generation prompt for a video entry.

    The prompt is built by prepending the genre style prefix to the
    source_prompt already stored in video_library.json, then appending
    quality modifiers and the duration/loop instruction.

    Parameters
    ----------
    entry : dict
        A single entry from video_library.json.

    Returns
    -------
    str
        The complete prompt string ready for submission to a video
        generation API.
    """
    genre = entry.get("genre", "")
    source_prompt = entry.get("source_prompt", "")
    tempo = entry.get("tempo", "")
    bpm = entry.get("bpm", 0)

    # Prefix: genre-level visual style
    prefix = GENRE_STYLE_PREFIX.get(genre, "cinematic video loop, ")

    # Tempo modifier: helps the model set pacing cues
    tempo_descriptor = {
        "slow":   "slow graceful motion, long exposure trails",
        "medium": "steady rhythmic motion, smooth transitions",
        "fast":   "rapid dynamic motion, sharp cuts and energy",
    }.get(tempo, "")

    # Quality suffix: appended to all prompts for consistent output quality
    quality_suffix = (
        "seamless loop, 4K resolution, professional cinematography, "
        "no camera shake, smooth motion, perfect for projection mapping"
    )

    full_prompt = f"{prefix}{source_prompt}, {tempo_descriptor}, {quality_suffix}"
    return full_prompt


def build_runway_prompt(entry: dict) -> dict:
    """
    Build a Runway Gen-2 / Gen-3 compatible prompt payload.

    Runway expects slightly different prompt formatting — shorter and
    more action-oriented. This shows how to generate service-specific
    variants.

    How to connect to Runway API:
      import requests
      headers = {"Authorization": f"Bearer {os.environ['RUNWAY_API_KEY']}"}
      payload = build_runway_prompt(entry)
      response = requests.post(
          "https://api.runwayml.com/v1/text_to_video",
          json=payload,
          headers=headers,
      )
      task_id = response.json()["id"]
      # Poll GET /v1/tasks/{task_id} until status == "SUCCEEDED"
      # Then download result["output"][0] as .mp4

    Parameters
    ----------
    entry : dict
        A single entry from video_library.json.

    Returns
    -------
    dict
        Runway API request payload (minus the Authorization header).
    """
    return {
        "model": "gen3a_turbo",
        "promptText": build_prompt(entry),
        "duration": entry.get("duration", 20),
        "ratio": "1280:768",
        "watermark": False,
    }


def main() -> None:
    # Load the library
    if not os.path.exists(LIBRARY_PATH):
        logger.error("Library not found at: %s", LIBRARY_PATH)
        logger.error("Run this script from the project root: python scripts/generate_library.py")
        return

    with open(LIBRARY_PATH, "r", encoding="utf-8") as f:
        library: list[dict] = json.load(f)

    logger.info("Loaded %d entries from video_library.json", len(library))

    # Build prompt map: filename → {prompt, negative_prompt, runway_payload, sd_params}
    prompts: dict[str, dict] = {}

    for entry in library:
        filename = entry["filename"]
        prompt = build_prompt(entry)
        runway = build_runway_prompt(entry)

        prompts[filename] = {
            "prompt": prompt,
            "negative_prompt": NEGATIVE_PROMPT,
            "runway_payload": runway,
            "sd_video_params": SD_VIDEO_PARAMS,
            # Store metadata for reference
            "genre": entry["genre"],
            "mood": entry["mood"],
            "tempo": entry["tempo"],
            "bpm": entry["bpm"],
        }

        logger.info("Built prompt for: %s", filename)

    # Save to data/prompts.json
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(prompts, f, indent=2, ensure_ascii=False)

    logger.info("Saved %d prompts to: %s", len(prompts), OUTPUT_PATH)

    # Print a sample for inspection
    sample_key = list(prompts.keys())[0]
    print(f"\nSample entry — {sample_key}:")
    print(f"  Prompt          : {prompts[sample_key]['prompt'][:120]}...")
    print(f"  Negative prompt : {prompts[sample_key]['negative_prompt'][:80]}...")
    print(f"\nAll prompts saved to: {OUTPUT_PATH}")
    print("Review prompts.json, then submit to your chosen video generation API.")


if __name__ == "__main__":
    main()
