from __future__ import annotations

from typing import Dict, List

from transformers import pipeline


class ExtractiveQA:
    """Offline QA using a small extractive model.

    This avoids needing any API keys. It won't be as fluent as GPT, but it's reliable for demos.
    """

    def __init__(self, model: str = "distilbert-base-cased-distilled-squad"):
        self.qa = pipeline("question-answering", model=model)

    def answer(self, question: str, contexts: List[str]) -> Dict:
        if not contexts:
            return {"answer": "I don't know.", "score": 0.0}

        # score per context and pick best
        best = {"answer": "I don't know.", "score": 0.0, "context": ""}
        for ctx in contexts:
            if not ctx.strip():
                continue
            pred = self.qa(question=question, context=ctx)
            if float(pred.get("score", 0.0)) > float(best["score"]):
                best = {
                    "answer": pred.get("answer", ""),
                    "score": float(pred.get("score", 0.0)),
                    "context": ctx,
                }
        return best
