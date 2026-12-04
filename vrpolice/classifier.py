"""Toxicity model. The pipeline only calls `score(texts) -> list of floats`, so tests can pass
in a simple fake and a different model can be swapped in."""

DEFAULT_MODEL = "unitary/toxic-bert"


class ToxicityModel:
    """Wraps a Hugging Face toxicity classifier.

    unitary/toxic-bert is multi-label (toxic, severe_toxic, obscene, threat, insult, identity_hate),
    so each label gets an independent sigmoid score. We use the general "toxic" label, or the
    highest label for models that do not have one. It is an English model, which fits transcripts
    that were translated into English."""

    def __init__(self, model_name=DEFAULT_MODEL, batch_size=32):
        from transformers import pipeline      # imported here so tests run without transformers
        self.batch_size = batch_size
        self.pipe = pipeline("text-classification", model=model_name, top_k=None,
                             function_to_apply="sigmoid")
        

    def score(self, texts):
        outputs = self.pipe(texts, batch_size=self.batch_size, truncation=True)  # long text is cut, not a crash
        return [toxicity_from_labels({d["label"].lower(): d["score"] for d in out}) for out in outputs]


def toxicity_from_labels(label_scores):
    if "toxic" in label_scores:
        return float(label_scores["toxic"])
    return float(max(label_scores.values(), default=0.0))
