"""
classifier/ast_classifier.py
-----------------------------
Wraps the HuggingFace music genre classifier for real-time classification.

Model: SeyedAli/Musical-genres-Classification-Hubert-V1
  - Fine-tuned on GTZAN (10 music genres, ~1 000 clips per genre)
  - Architecture: DistilHuBERT (2-layer distilled HuBERT backbone)
  - Input: raw float32 waveform at 16 kHz, mono
  - Output: 10-class softmax over GTZAN genres

Why this model instead of AST/AudioSet?
  The previous MIT/ast-finetuned-audioset-10-10-0.4593 model classifies
  527 general environmental sounds (buzzer, vehicle, speech, etc.) and
  produces low confidence (<0.5) on music because it was never trained to
  distinguish music genres. This HuBERT model was fine-tuned specifically
  on music and consistently produces confidence >0.80 on real tracks.

Fine-tuning note:
  To add custom labels (e.g. "Techno", "Bollywood") replace the classifier
  head and fine-tune on your own labelled music data. See the comment block
  inside __init__ for step-by-step instructions.
"""

import logging

import numpy as np
import torch
import torch.nn.functional as F

from config.settings import GENRE_MODEL_ID, SAMPLE_RATE
from classifier.label_maps import (
    GTZAN_TO_GENRE,
    GTZAN_TO_MOOD,
    DEFAULT_GENRE,
    DEFAULT_MOOD,
)

logger = logging.getLogger(__name__)


class ASTClassifier:
    """
    Loads and runs the music genre classifier model.

    Despite the class name (kept for interface compatibility), this now wraps
    a HuBERT-based music genre model rather than the original AST model.

    Model weights are loaded ONCE at __init__ and reused for every inference
    call. Thread safety: not thread-safe — protect with a Lock if sharing
    across threads.
    """

    def __init__(self) -> None:
        """
        Download (first run) or load from cache (subsequent runs) the
        HuBERT music genre model and its feature extractor.
        """
        from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

        logger.info(
            "Loading music genre classifier: %s (this may take a moment...)",
            GENRE_MODEL_ID,
        )

        # AutoFeatureExtractor handles waveform normalisation and padding.
        # For HuBERT-based models it expects raw float32 audio at 16 kHz.
        self._feature_extractor = AutoFeatureExtractor.from_pretrained(GENRE_MODEL_ID)

        # AutoModelForAudioClassification loads the HuBERT backbone + linear
        # classification head that outputs logits for 10 GTZAN genre classes.
        self._model = AutoModelForAudioClassification.from_pretrained(GENRE_MODEL_ID)

        # Eval mode: disables dropout so predictions are deterministic.
        self._model.eval()

        # Use GPU if available — HuBERT inference is ~3× faster on CUDA.
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)

        logger.info(
            "Music genre model loaded on device=%s | num_labels=%d | labels=%s",
            self._device,
            self._model.config.num_labels,
            list(self._model.config.id2label.values()),
        )

        # Cache the id→label map (e.g. {0: 'blues', 1: 'classical', ...})
        self._id2label: dict[int, str] = self._model.config.id2label

        # ---------------------------------------------------------------------------
        # HOW TO FINE-TUNE FOR CUSTOM GENRE LABELS (e.g. "Techno", "Bollywood"):
        #
        # Step 1 — Freeze the HuBERT backbone:
        #   for param in self._model.hubert.parameters():
        #       param.requires_grad = False
        #
        # Step 2 — Replace the classification head with a smaller one:
        #   import torch.nn as nn
        #   num_custom = 4  # Techno, Bollywood, Jazz, EDM
        #   self._model.classifier = nn.Linear(
        #       self._model.config.classifier_proj_size, num_custom
        #   )
        #
        # Step 3 — Train only the new head on labelled music clips:
        #   optimizer = torch.optim.AdamW(
        #       self._model.classifier.parameters(), lr=1e-4
        #   )
        #   # Cross-entropy loss, ~30 clips per genre is enough to start
        #
        # Step 4 — Save and load:
        #   self._model.save_pretrained("models/hubert-custom-genres")
        #   Update GENRE_MODEL_ID in config/settings.py to the local path.
        #
        # Step 5 — Update GTZAN_TO_GENRE in label_maps.py.
        # ---------------------------------------------------------------------------

    def predict(self, audio: np.ndarray) -> dict:
        """
        Run music genre inference on a raw audio chunk.

        Parameters
        ----------
        audio : np.ndarray
            1-D float32 array of audio samples at SAMPLE_RATE (16 kHz),
            normalised to [-1.0, 1.0]. Typically CHUNK_SIZE samples (2 s).

        Returns
        -------
        dict with keys:
            "genre"      : str          — our custom genre label (e.g. "Techno")
            "mood"       : str          — our custom mood label  (e.g. "dark")
            "confidence" : float        — softmax probability of the top GTZAN class
            "raw_probs"  : torch.Tensor — full 10-class probability vector
            "gtzan_label": str          — raw GTZAN label before mapping (for debugging)
        """
        # --- Prepare inputs ---
        # AutoFeatureExtractor expects a 1-D numpy array and handles padding /
        # truncation to the sequence length the model was trained on.
        inputs = self._feature_extractor(
            audio,
            sampling_rate=SAMPLE_RATE,
            return_tensors="pt",
            padding=True,   # pad short chunks to minimum required length
        )

        # Move to same device as model
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        # --- Inference ---
        with torch.no_grad():
            outputs = self._model(**inputs)
            logits = outputs.logits  # shape: [1, 10]

        # --- Probabilities ---
        probs = F.softmax(logits, dim=-1).squeeze(0)  # shape: [10]

        top_idx = int(probs.argmax().item())
        top_confidence = float(probs[top_idx].item())
        gtzan_label = self._id2label.get(top_idx, "unknown")

        logger.debug(
            "Genre model top prediction: '%s' (idx=%d) confidence=%.4f",
            gtzan_label, top_idx, top_confidence,
        )

        # --- Map GTZAN label → our custom genre / mood ---
        genre = GTZAN_TO_GENRE.get(gtzan_label, DEFAULT_GENRE)
        mood  = GTZAN_TO_MOOD.get(gtzan_label, DEFAULT_MOOD)

        logger.debug(
            "Mapped: gtzan='%s' → genre='%s' mood='%s' confidence=%.4f",
            gtzan_label, genre, mood, top_confidence,
        )

        return {
            "genre":       genre,
            "mood":        mood,
            "confidence":  top_confidence,
            "raw_probs":   probs.cpu(),
            "gtzan_label": gtzan_label,
        }
