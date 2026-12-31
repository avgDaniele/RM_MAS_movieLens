"""Encoder GTE locale riservato all'orchestrazione live. Nessuna patch globale."""

import os
import re
from dataclasses import dataclass
from pathlib import Path

from movie_rag.resource_embeddings import (
    DenseEncoderSpec,
    GTE_MULTILINGUAL_BASE,
    SentenceTransformerResourceEncoder,
)

REVISION_PATTERN = r"^[0-9a-f]{40}$"


@dataclass(kw_only=True)
class FrozenGTEEncoder(SentenceTransformerResourceEncoder):
    snapshot: Path

    def load(self) -> "FrozenGTEEncoder":
        if self._model is not None:
            return self
        from sentence_transformers import SentenceTransformer

        try:
            model = SentenceTransformer(
                str(self.snapshot),
                local_files_only=True,
                trust_remote_code=self.spec.trust_remote_code,
                device=self.device,
            )
            if self.spec.max_seq_length is not None:
                model.max_seq_length = int(self.spec.max_seq_length)
            if model.get_sentence_embedding_dimension() != self.dimension:
                raise ValueError(f"Dimensione GTE incompatibile con i vettori v3 ({self.dimension})")
        except Exception as exc:
            raise RuntimeError(f"Caricamento GTE locale fallito in {self.snapshot}: {exc}") from exc
        self._model = model
        return self


def build_frozen_gte_encoder(spec: DenseEncoderSpec, revision: str) -> FrozenGTEEncoder:
    """Conserva l'ID del modello v3, risolvendo solo il percorso dei pesi."""
    if spec.model_name != GTE_MULTILINGUAL_BASE.model_name:
        raise ValueError(f"Modello v3 non supportato dall'encoder GTE: {spec.model_name}")
    if not re.fullmatch(REVISION_PATTERN, revision):
        raise ValueError("embedding_revision deve essere un commit completo di 40 cifre esadecimali")
    cache = Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "huggingface"
    home = Path(os.getenv("HF_HOME", str(cache)))
    hub = Path(os.getenv("HF_HUB_CACHE") or os.getenv("HUGGINGFACE_HUB_CACHE") or home / "hub")
    repo = "models--" + spec.model_name.replace("/", "--")
    snapshot = hub.expanduser().absolute() / repo / "snapshots" / revision
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(
            f"Snapshot GTE assente o incompleto: {snapshot}. Controlla HF_HUB_CACHE "
            "e la revisione configurata. Nessun download automatico."
        )
    return FrozenGTEEncoder(spec=spec, snapshot=snapshot)
