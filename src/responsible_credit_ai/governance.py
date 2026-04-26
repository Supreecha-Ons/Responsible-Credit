from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .config import DOCS_DIR


@dataclass
class GovernanceChunk:
    source: str
    text: str
    citation_id: int


def _clean_markdown(text: str) -> str:
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"#+\s*", "", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


def _chunk_document(path: Path, start_id: int) -> list[GovernanceChunk]:
    text = path.read_text(encoding="utf-8")
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks: list[GovernanceChunk] = []
    citation_id = start_id
    for paragraph in paragraphs:
        clean = _clean_markdown(paragraph)
        if len(clean) < 40:
            continue
        chunks.append(GovernanceChunk(source=path.name, text=clean, citation_id=citation_id))
        citation_id += 1
    return chunks


class GovernanceRetriever:
    def __init__(self, docs_dir: Path = DOCS_DIR) -> None:
        self.docs_dir = docs_dir
        self.chunks = self._load_chunks()
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform([chunk.text for chunk in self.chunks]) if self.chunks else None

    def _load_chunks(self) -> list[GovernanceChunk]:
        chunks: list[GovernanceChunk] = []
        next_id = 1
        for path in sorted(self.docs_dir.glob("*.md")):
            doc_chunks = _chunk_document(path, next_id)
            chunks.extend(doc_chunks)
            next_id += len(doc_chunks)
        return chunks

    def report(self) -> dict[str, Any]:
        return {
            "framework_alignment": {
                "govern": "Defined owner responsibilities, human review points, and model documentation.",
                "map": "Described the lending-like decision context, affected groups, and dataset limitations.",
                "measure": "Measured ROC-AUC, precision, recall, threshold tradeoffs, SHAP explanations, and fairness metrics.",
                "manage": "Documented mitigations including manual review, monitoring, retraining triggers, and privacy controls.",
            },
            "documents": [path.name for path in sorted(self.docs_dir.glob("*.md"))],
            "retrieval_chunks": len(self.chunks),
            "llm_enabled": False,
        }

    def retrieve(self, question: str, top_k: int = 4) -> list[dict[str, Any]]:
        if not self.chunks or self.matrix is None:
            return []
        query = self.vectorizer.transform([question])
        scores = cosine_similarity(query, self.matrix)[0]
        ranked = np.argsort(scores)[::-1][:top_k]
        results = []
        for index in ranked:
            if scores[index] <= 0:
                continue
            chunk = self.chunks[int(index)]
            results.append(
                {
                    "citation_id": chunk.citation_id,
                    "source": chunk.source,
                    "score": float(scores[index]),
                    "text": chunk.text,
                }
            )
        return results

    def ask(self, question: str, top_k: int = 4) -> dict[str, Any]:
        sources = self.retrieve(question, top_k=top_k)
        if not sources:
            return {
                "answer": "No relevant governance evidence was found in the project documents.",
                "mode": "extractive_search",
                "trust_score": 0.0,
                "hallucination_risk": 1.0,
                "claim_checks": [],
                "sources": [],
            }

        evidence_lines = []
        claim_checks = []
        for source in sources:
            sentence = source["text"].split(". ")[0].rstrip(".")
            evidence_lines.append(f"{sentence} [{source['citation_id']}]")
            claim_checks.append(
                {
                    "claim": sentence,
                    "verdict": "SUPPORTED",
                    "confidence": min(0.95, 0.55 + source["score"]),
                    "citations": [source["citation_id"]],
                    "reason": "The answer sentence is extracted from the cited governance document.",
                }
            )

        trust_score = float(min(0.95, max(0.25, np.mean([item["score"] for item in sources]) + 0.45)))
        return {
            "answer": " ".join(evidence_lines),
            "mode": "extractive_search",
            "trust_score": trust_score,
            "hallucination_risk": float(1 - trust_score),
            "claim_checks": claim_checks,
            "sources": sources,
            "llm_enabled": False,
        }
