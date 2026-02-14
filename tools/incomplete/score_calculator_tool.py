from pydantic import BaseModel, Field, model_validator
from typing import Optional, Dict, Type, Any, Set
from paper_class import PaperInfo
from crewai.tools import BaseTool
from dataclasses import asdict
from bson import json_util
from pprint import pprint
import pandas as pd
import datetime
import sqlite3
import math
import json
import re


class ScoreCalculatorInput(BaseModel):
    paper_info_raw: str = Field(..., description="Normalized PaperInfo JSON string.")
    agent_relevance_score: str = Field(
        ..., description="Agent-calculated relevance score (0.0–1.0)."
    )


class ScoreCalculatorTool(BaseTool):
    name: str = "Article Score Calculator Tool"
    description: str = (
        "Calculates a fully normalized priority score for a research paper."
    )
    args_schema: Type[BaseModel] = ScoreCalculatorInput

    # ---- Configuration ----
    journal_db_path: Optional[str] = None
    citation_cap_per_year: int = 100
    min_publication_year: int = 1980
    weights: Dict[str, float]
    subject_keywords: str

    # ---- Internal state ----
    current_year: int = datetime.datetime.now().year
    journal_scores: Dict[str, float] = {}
    wanted_keywords: Set[str] = set()
    max_sjr: float = 1.0

    # weights: Dict[str, float] = Field(
    #     ..., description="Weights for scoring factors like recency, citations, llm."
    # )
    # subject_keywords: str = Field(
    #     ..., description="A string of keywords defining the research topic."
    # )
    # scimagojr_file_path: str = Field(
    #     ..., description="Path to the ScimagoJR Excel file for journal scores."
    # )
    @model_validator(mode="after")
    def _initialize(self) -> "ScoreCalculatorTool":
        weight_sum = sum(self.weights.values())
        if not math.isclose(weight_sum, 1.0, rel_tol=1e-3):
            print(f"⚠️ Warning: Weights sum to {weight_sum}, not 1.0")

        # self.wanted_keywords = set(re.findall(r"\w+", self.subject_keywords.lower()))
        self.wanted_keywords = {
            w.lower() for w in re.findall(r"\w+", self.subject_keywords)
        }

        if self.journal_db_path:
            self._load_journal_scores_from_sqlite(self.journal_db_path)
        # self.journal_dict = self._load_journal_scores_excel_file(
        #     self.scimagojr_file_path
        # )
        # self.current_year = datetime.datetime.now().year
        return self

    def _run(self, paper_info_raw: str, agent_relevance_score: str) -> str:
        # paper_dict = json_util.loads(paper_info_raw)
        # paper_info = PaperInfo(**paper_dict)
        # if not paper_info or not paper_info.abstract:
        #     print("⚠️ Paper info or abstract is missing. Defaulting to EXCLUDE.")
        #     return ""
        try:
            paper = PaperInfo(**json.loads(paper_info_raw))
        except Exception as e:
            return json_util.dumps(
                {"error": "Invalid PaperInfo", "message": str(e)}, indent=4
            )

        # Agent relevance
        try:
            agent_score = float(agent_relevance_score)
        except Exception:
            print(
                f"⚠️ Warning: Could not convert '{agent_relevance_score}' to a float. Using 0.0"
            )
            agent_score = 0.0
        agent_score = self._clamp(agent_score)

        # Component scores
        citation = self._citation_score(paper.citation_count, paper.year)
        journal = self._journal_score(paper.journal_conference)
        keyword = self._keyword_score(paper.keywords)
        recency = self._recency_score(paper.year)

        final_score = (
            recency * self.weights.get("recency", 0.0)
            + citation * self.weights.get("citations", 0.0)
            + keyword * self.weights.get("keyword", 0.0)
            + journal * self.weights.get("journal", 0.0)
            + agent_score * self.weights.get("agent", 0.0)
        )

        return json_util.dumps(
            {
                "final_score": round(self._clamp(final_score), 4),
                "components": {
                    "recency": round(recency, 4),
                    "citations": round(citation, 4),
                    "keyword": round(keyword, 4),
                    "journal": round(journal, 4),
                    "agent": round(agent_score, 4),
                },
            },
            indent=4,
        )

    # ---------- Normalized calculation functions ----------

    def _recency_score(self, year: Optional[int]) -> float:
        if not year or year < self.min_publication_year:
            return 0.0

        return self._clamp(
            (year - self.min_publication_year + 1)
            / (self.current_year - self.min_publication_year + 1)
        )

    def _citation_score(
        self, citations: Optional[int], publication_year: Optional[int]
    ) -> float:
        if not citations:
            return 0.0
        if citations <= 0:
            return 0.0
        if not publication_year:
            publication_year = self.min_publication_year

        age_years = max(1, self.current_year - publication_year + 1)
        citations_per_year = citations / age_years
        return self._clamp(citations_per_year / self.citation_cap_per_year)

    def _keyword_score(self, keywords: Optional[list[str]]) -> float:
        if not keywords or not self.wanted_keywords:
            return 0.0
        matches = set(k.lower() for k in keywords) & self.wanted_keywords
        return self._clamp(len(matches) / len(self.wanted_keywords))

    def _journal_score(self, journal_name: Optional[str]) -> float:
        if not journal_name:
            return 0.0
        if journal_name.lower() not in self.journal_scores:
            return 0.0
        if self.max_sjr <= 0:
            return 0.0

        sjr = self.journal_scores[journal_name.lower()]
        return self._clamp(sjr / self.max_sjr)

    def _load_journal_scores_from_sqlite(self, db_path: str):
        try:
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()
            cursor.execute("SELECT name, sjr FROM journals WHERE sjr IS NOT NULL")
            rows = cursor.fetchall()
            conn.close()

            self.journal_scores = {
                name.strip().lower(): float(sjr) for name, sjr in rows
            }
            self.max_sjr = max(self.journal_scores.values(), default=1.0)

            print(
                f"✅ Loaded {len(self.journal_scores)} journals "
                f"(max SJR={self.max_sjr:.2f})"
            )

        except Exception as e:
            print(f"⚠️ Failed to load journal DB: {e}")
            self.journal_scores = {}
            self.max_sjr = 1.0

    # Ensure the score value is within bounds 0 and 1
    @staticmethod
    def _clamp(value: float) -> float:
        return max(0.0, min(1.0, value))


if __name__ == "__main__":
    scoring_weights = {
        "recency": 0.25,
        "citations": 0.15,
        "agent": 0.25,
        "journal": 0.15,
        "keyword": 0.2,
    }

    # Instantiate the tool by providing all the required configuration fields
    calculator = ScoreCalculatorTool(
        weights=scoring_weights,
        subject_keywords="Variational Autoencoders, Generative Models, Medical Data Synthesis",
        scimagojr_file_path="../data/scimagojr_2024.xlsx",  # <-- IMPORTANT: Provide a real path
    )

    # 1. A recent, highly relevant paper but with few citations yet
    paper_A = PaperInfo(
        doi=None, title="New Hot Paper", year=2024, citation_count=5, abstract="..."
    )
    llm_score_A = 0.95
    score_A = calculator.run(
        paper_info_raw=json_util.dumps(asdict(paper_A)),
        llm_relevance_score=str(llm_score_A),
    )
    print(f"\nPriority for '{paper_A.title}': {score_A:.4f}")

    # 2. A foundational, highly-cited paper that is older but still relevant
    paper_B = PaperInfo(
        doi=None, title="Old Classic Paper", year=2005, citation_count=15000
    )
    llm_score_B = 0.80
    score_B = calculator.run(
        paper_info_raw=json_util.dumps(asdict(paper_B)),
        llm_relevance_score=str(llm_score_B),
    )
    print(f"\nPriority for '{paper_B.title}': {score_B:.4f}")

    # 3. A somewhat recent paper with mediocre citations and relevance
    paper_C = PaperInfo(doi=None, title="Average Paper", year=2018, citation_count=150)
    llm_score_C = 0.60
    score_C = calculator.run(
        paper_info_raw=json_util.dumps(asdict(paper_C)),
        llm_relevance_score=str(llm_score_C),
    )
    print(f"\nPriority for '{paper_C.title}': {score_C:.4f}")

    # 4. A recent but totally irrelevant paper
    paper_D = PaperInfo(doi=None, title="Off-Topic Paper", year=2023, citation_count=10)
    llm_score_D = 0.10
    score_D = calculator.run(
        paper_info_raw=json_util.dumps(asdict(paper_D)),
        llm_relevance_score=str(llm_score_D),
    )
    print(f"\nPriority for '{paper_D.title}': {score_D:.4f}")

    # The scores can be used to sort a list of papers
    papers_to_process = [
        (score_A, paper_A),
        (score_B, paper_B),
        (score_C, paper_C),
        (score_D, paper_D),
    ]

    papers_to_process.sort(key=lambda x: x[0], reverse=True)

    print("\n--- Prioritized Processing Order ---")
    for score, paper in papers_to_process:
        print(f"  Score: {score:.4f} -> {paper.title}")
