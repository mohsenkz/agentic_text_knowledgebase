from semanticscholar import SemanticScholar, Paper
from pydantic import BaseModel, Field
from typing import Type, Dict, Any
from crewai.tools import BaseTool
from bson import json_util
import logging
import re


# %% Configure a module-level logger
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
if not logger.handlers:
    # Simple console handler if you haven't configured logging yet
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
    logger.addHandler(ch)


# %% Input
class SearchPaperToolInput(BaseModel):
    article_doi_title: str = Field(..., description="Article DOI or full title.")
    # restrict_to_open_access: bool = Field(
    #     default=False,
    #     description="If true, return only papers with open access PDFs (best-effort)."
    # )


# %% Tool
class SearchPaperTool(BaseTool):
    name: str = "Search Paper Tool"
    description: str = "Fetch raw paper metadata from Semantic Scholar."
    # Keep the existing args schema type
    args_schema: Type[SearchPaperToolInput] = SearchPaperToolInput

    # Simple in-memory cache to avoid repeated API calls for the same query
    _cache: Dict[str, Dict[str, Any]] = {}

    def _is_doi(self, query: str) -> bool:
        return bool(re.match(r"^10\.\d{4,9}/", query))

    def _to_serializable(self, paper: Paper) -> Dict[str, Any]:
        # SemanticScholar Paper object exposes raw_data as a dict
        return getattr(paper, "raw_data", {}) if paper is not None else {}

    def _open_access_possible(self, paper: Paper) -> bool:
        # Heuristic: check common keys used by the library's raw_data
        data = self._to_serializable(paper)
        if not data:
            return False
        # Open access flags vary; try common keys
        oa_keys = ["openAccess", "openAccessPdf", "is_open_access", "open_access"]
        return any(bool(data.get(k)) for k in oa_keys)

    # %% Run method
    def _run(self, input_model: SearchPaperToolInput) -> str:
        query = input_model.article_doi_title.strip()
        restrict_oa = bool(input_model.restrict_to_open_access)
        logger.info("🔍 [SearchPaperTool] Query: %s", query[:50])
        # print(f"🔍 [SearchPaperTool] Query: {query[:50]}")

        cache_key = query.lower()
        if cache_key in self._cache:
            logger.info("Cache hit for query: %s", query)
            cached = self._cache[cache_key]
            return json_util.dumps(cached, indent=4, ensure_ascii=False)

        s2 = SemanticScholar(timeout=60)

        try:
            if self._is_doi(query):
                paper: Paper = s2.get_paper(query)
                if paper is None:
                    raise ValueError("DOI not found in Semantic Scholar.")
                if restrict_oa and not self._open_access_possible(paper):
                    raise ValueError("Open access not available for this paper.")
            else:
                results = s2.search_paper(query, limit=1)
                if not results:
                    raise ValueError("Paper not found for the given title.")
                paper: Paper = results[0]
                if restrict_oa and not self._open_access_possible(paper):
                    raise ValueError("Open access not available for this paper.")

            serializable = self._to_serializable(paper)
            # Cache and return
            self._cache[cache_key] = serializable
            logger.info(
                "✅ [SearchPaperTool] Found paper: %s",
                serializable.get("title", str(paper)),
            )
            # print(f"✅ [SearchPaperTool] Found: {paper}")
            return json_util.dumps(serializable, indent=4, ensure_ascii=False)

        except Exception as e:
            logger.exception(
                "❌ [SearchPaperTool] Search failed for query: %s | error: %s", query, e
            )
            # print(f"❌ [SearchPaperTool] Error: {e}")
            error_payload = {
                "error": "Search failed",
                "message": str(e),
                "query": query,
            }
            return json_util.dumps(error_payload, indent=4, ensure_ascii=False)

    # # Optional: explicit public entry if the framework wraps run() automatically
    # def run(self, input_data: SearchPaperToolInput) -> str:
    #     return self._run(input_data)


# %% Test this tool
if __name__ == "__main__":
    print("run python3.11 ./normalized_metedata_tool.py")
