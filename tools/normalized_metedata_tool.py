from agentic_kb_ft.tools.done.search_paper_tool import SearchPaperTool
from pydantic import BaseModel, Field
from typing import Type, Dict, Any
from crewai.tools import BaseTool
from agentic_kb_ft.tools.done.paper_class import PaperInfo
from dataclasses import asdict
from bson import json_util
from pprint import pprint
import logging
import json


# If PaperInfo is a Pydantic model, it has .dict(); if it's a dataclass, you can use asdict.
# We'll implement a tiny helper to be robust to both cases.
def to_plain_dict(paper_info) -> Dict[str, Any]:
    if paper_info is None:
        return {}
    if hasattr(paper_info, "dict"):
        return paper_info.dict()
    if isinstance(paper_info, dict):
        return paper_info
    try:
        return asdict(paper_info)
    except Exception:
        # Fallback: try to access __dict__
        return getattr(paper_info, "__dict__", {})


# Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(ch)


# Input model
class NormalizeMetadataToolInput(BaseModel):
    raw_api_response: str = Field(..., description="Raw API response as JSON string.")


# improved_normalize_metadata_tool.py

import logging
import json
from typing import Dict, Any, Type
from pydantic import BaseModel
from bson import json_util
from dataclasses import asdict
from crewai.tools import BaseTool


# If PaperInfo is a Pydantic model, it has .dict(); if it's a dataclass, you can use asdict.
# We'll implement a tiny helper to be robust to both cases.
def to_plain_dict(paper_info) -> Dict[str, Any]:
    if paper_info is None:
        return {}
    if hasattr(paper_info, "dict"):
        return paper_info.dict()
    if isinstance(paper_info, dict):
        return paper_info
    try:
        return asdict(paper_info)
    except Exception:
        # Fallback: try to access __dict__
        return getattr(paper_info, "__dict__", {})


# %% Setup logging
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(ch)


# %% Input model
class NormalizeMetadataToolInput(BaseModel):
    raw_api_response: str = Field(..., description="Raw API response as JSON string.")


# %% Tool
class NormalizeMetadataTool(BaseTool):
    name: str = "Normalize Metadata Tool"
    description: str = "Normalize raw academic API responses into PaperInfo schema."
    args_schema: Type[NormalizeMetadataToolInput] = NormalizeMetadataToolInput

    def _run(self, raw_api_response: str) -> str:
        try:
            raw: Dict[str, Any] = json.loads(raw_api_response)

            # Build PaperInfo from the raw API data
            paper_info = PaperInfo(
                title=raw.get("title"),
                abstract=raw.get("abstract"),
                year=raw.get("year"),
                doi=(raw.get("externalIds") or {}).get("DOI"),
                journal_conference=raw.get("venue"),
                citation_count=raw.get("citationCount"),
                pdf_url=(raw.get("openAccessPdf") or {}).get("url"),
                authors=[
                    a.get("name") for a in raw.get("authors", []) if isinstance(a, dict)
                ],
                keywords=raw.get("fieldsOfStudy", []),
                raw_references=[
                    ref.get("externalIds", {}).get("DOI")
                    for ref in raw.get("references", [])
                    if ref.get("externalIds")
                ],
                raw_api_response=raw,
            )

            logger.info(
                "✅ [SearchPaperTool] Normalized paper: %s (%s)",
                paper_info.title,
                paper_info.year,
            )
            # print(f"✅ [SearchPaperTool] Normalized paper: {paper_info.title} ({paper_info.year})")

            payload = to_plain_dict(paper_info)
            return json_util.dumps(payload, indent=4, ensure_ascii=False)

        except Exception as e:
            logger.exception("❌ [SearchPaperTool] Normalization failed: %s", e)
            error_payload = {
                "error": "Normalization failed",
                "message": str(e),
            }
            return json_util.dumps(error_payload, indent=4, ensure_ascii=False)

# %% Test
if __name__ == "__main__":
    normalize_tool = NormalizeMetadataTool()
    search_tool = SearchPaperTool()

    # test 1:
    # Example: seed with a raw API response string (you can replace with a real sample)
    example_raw = """
    {
        "title": "Sample Paper Title",
        "abstract": "This is a sample abstract.",
        "year": 2023,
        "externalIds": {"DOI": "10.1234/sample.doi"},
        "venue": "Journal of Samples",
        "citationCount": 42,
        "openAccessPdf": {"url": "https://example.org/sample.pdf"},
        "authors": [{"name": "Alice"}, {"name": "Bob"}],
        "fieldsOfStudy": ["AI", "NLP"],
        "references": [
            {"externalIds": {"DOI": "10.1000/ref1"}},
            {"externalIds": {"DOI": "10.1000/ref2"}}
        ]
    }
    """
    # Call with a dummy string
    print(normalize_tool.run(NormalizeMetadataToolInput(raw_api_response=example_raw)))

    # test 2:
    query = "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    # query = "Lecanemab in Early Alzheimer Disease"
    # query = "A machine learning approach to predicting psychosis using semantic density and latent content analysis"
    # query = "On the Orchestration of SIM and UAV"
    # query = "Quantum Complexity vs Classical Complexity: A Survey"
    # query = "Harmonizing Flexibility and Intelligence: RIS-Aided Flexible Intelligent Metasurface Systems"

    # query = "The Gut-Brain Axis: The Missing Link in Depression"

    raw_json = search_tool.run(query)
    pprint(raw_json)

    if raw_json:
        normalized_json = normalize_tool.run(raw_json)
        paper_info = PaperInfo(**json.loads(normalized_json))
        # paper_info = PaperInfo(**raw_json)

        if paper_info:
            print(f"Title: {paper_info.title}")
            print(f"DOI: {paper_info.doi}")
            print(f"Year: {paper_info.year}")
            print(f"Abstract: {paper_info.abstract[:200]}...")
            print(f"PDF URL: {paper_info.pdf_url}")
            print(f"Citation count: {paper_info.citation_count}")
    else:
        print("Paper Information not found!")
