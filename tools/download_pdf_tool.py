from urllib.parse import urlparse, urlunparse, parse_qs, urlencode
from tools.done.find_pdf_urls_tool import FindOpenAccessTool
from tools.done.search_paper_tool import SearchPaperTool
from tools.done.paper_class import PaperInfo
from typing import List, Type, Dict, Any
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from bson import json_util
from pprint import pprint
from pathlib import Path
from typing import Type
from tqdm import tqdm
import requests
import logging
import json
import ast
import os
import re


# %% Input
class DownloadPdfToolInput(BaseModel):
    pdf_urls: List[str] = Field(..., description="List of direct URLs to the PDFs.")
    save_dir: str = Field(..., description="Directory to save the PDF.")
    filename: str = Field(..., description="Base filename (without extension).")


# %% Tool
class DownloadPdfTool(BaseTool):
    name: str = "Download PDF Tool"
    description: str = (
        "Downloads a research paper PDF from a list of URLs, trying each until success."
    )
    args_schema: Type[DownloadPdfToolInput] = DownloadPdfToolInput

    def __init__(self):
        super().__init__()
        self._logger = logging.getLogger(self.__class__.__name__)
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            self._logger.addHandler(logging.StreamHandler())

    # Helpers
    def _clean_pdf_url(self, url: str) -> str:
        parsed = urlparse(url)
        query = parse_qs(parsed.query)

        for junk in ["articleTools", "utm_source", "utm_medium", "utm_campaign"]:
            query.pop(junk, None)

        cleaned_query = urlencode(query, doseq=True)
        return urlunparse(parsed._replace(query=cleaned_query))

    def _sanitize_filename(self, name: str) -> str:
        name = name.strip()
        name = re.sub(r"[^\w\-_. ]", "_", name)
        return name[:150]

    def _looks_like_pdf(self, url: str) -> bool:
        if not url:
            return False
        if url.lower().endswith(".pdf"):
            return True
        try:
            resp = requests.head(url, allow_redirects=True, timeout=15)
            ct = resp.headers.get("Content-Type", "")
            return "pdf" in ct.lower()
        except Exception:
            return False

    def _download_one(
        self, pdf_url: str, save_dir: str, filename: str
    ) -> Dict[str, Any]:
        if not pdf_url:
            return {"status": "failed", "reason": "Empty PDF URL"}

        # Normalize
        cleaned_url = self._clean_pdf_url(pdf_url)
        # If it doesn't look like a PDF, still try; we'll verify Content-Type after request
        Path(save_dir).mkdir(parents=True, exist_ok=True)

        safe_filename = self._sanitize_filename(filename)
        pdf_path = os.path.join(save_dir, f"{safe_filename}.pdf")

        self._logger.info(
            "Attempting to download PDF from %s -> %s", cleaned_url, pdf_path
        )

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "application/pdf,*/*",
        }

        try:
            resp = requests.get(cleaned_url, headers=headers, stream=True, timeout=60)
            resp.raise_for_status()

            content_type = resp.headers.get("Content-Type", "").lower()
            if "pdf" not in content_type:
                return {
                    "status": "failed",
                    "reason": f"URL did not return PDF (Content-Type: {content_type})",
                    "url": cleaned_url,
                }

            with open(pdf_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)

            self._logger.info("PDF downloaded successfully to: %s", pdf_path)
            return {"status": "success", "pdf_path": pdf_path, "url": cleaned_url}

        except requests.exceptions.HTTPError as e:
            self._logger.exception("HTTP error while downloading PDF: %s", e)
            return {
                "status": "failed",
                "reason": "HTTP error",
                "code": getattr(e.response, "status_code", None),
                "url": cleaned_url,
            }
        except requests.exceptions.RequestException as e:
            self._logger.exception("Network error downloading PDF: %s", e)
            return {
                "status": "failed",
                "reason": "Network error",
                "message": str(e),
                "url": cleaned_url,
            }

    # Public entrypoint
    def _run(self, input_data: DownloadPdfToolInput) -> str:
        # Deduplicate while preserving order
        urls = []
        seen = set()
        for u in input_data.pdf_urls:
            if not u:
                continue
            if u not in seen:
                seen.add(u)
                urls.append(u)

        last_result = None
        for url in urls:
            last_result = self._download_one(
                pdf_url=url,
                save_dir=input_data.save_dir,
                filename=input_data.filename,
            )
            if last_result and last_result.get("status") == "success":
                return json_util.dumps(last_result, indent=4, ensure_ascii=False)

        # If none succeeded, return the last failure (or a summary)
        if last_result:
            summary = {
                "status": "failed",
                "reason": "All provided URLs failed to download",
                "last_attempt": last_result,
                "attempted_urls": urls,
            }
            return json_util.dumps(summary, indent=4, ensure_ascii=False)

        return json_util.dumps(
            {"status": "failed", "reason": "No URLs to try"},
            indent=4,
            ensure_ascii=False,
        )

    # # Optional: alias for compatibility
    # def run(self, input_data: DownloadPdfToolInput) -> str:
    #     return self._run(input_data)


# %% Example usage (adjust to your integration flow)
if __name__ == "__main__":
    downloader = DownloadPdfTool()
    oafider = FindOpenAccessTool()
    detailer = SearchPaperTool()
    # Test 1
    input_data = DownloadPdfToolInput(
        pdf_urls=[
            "https://example.com/paper1.pdf",
            "https://example.org/paper2.pdf",
            "https://mirror.example/paper3.pdf",
        ],
        save_dir="downloaded_pdfs",
        filename="paper_title_example",
    )
    print(downloader.run(input_data))

    # Test 2
    query = "A machine learning approach to predicting psychosis using semantic density and latent content analysis"
    # query = "BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"
    # query = "On the Orchestration of SIM and UAV"
    # query = "Lecanemab in Early Alzheimer Disease"
    # query = "Quantum Complexity vs Classical Complexity: A Survey"
    # query = "Harmonizing Flexibility and Intelligence: RIS-Aided Flexible Intelligent Metasurface Systems"
    # query = "The Gut-Brain Axis: The Missing Link in Depression"

    raw_paper_string = detailer.run(query)
    print("✅ raw paper: ")
    pprint(raw_paper_string)

    if raw_paper_string:
        raw_paper_dict = json.loads(raw_paper_string)
        paper_info = PaperInfo(**raw_paper_dict)
        if paper_info:
            print(f"Title: {paper_info.title}")
            print(f"DOI: {paper_info.doi}")
            print(f"Year: {paper_info.year}")
            print(f"Abstract: {paper_info.abstract[:200]}...")
            print(f"PDF URL: {paper_info.pdf_url}")
            print(f"Citation count: {paper_info.citation_count}")

            if paper_info.pdf_url:
                safe_filename = (
                    paper_info.doi.replace("/", "_")
                    if paper_info.doi
                    else paper_info.title[:30].replace(" ", "_")
                )
                downloaded_file_path = downloader.download_pdf(
                    pdf_url=paper_info.pdf_url,
                    save_path="downloaded_pdfs",
                    filename=safe_filename,
                )

                if downloaded_file_path:
                    print(f"PDF saved at: {downloaded_file_path}")
                else:
                    print("PDF downloading failed.")
            else:
                # paper_info.pdf_url = ArticleFetcher.create_doi_search_url(paper_info.doi)
                # DownloadPdfTool.find_and_download_paywalled_paper(
                #     "", paper_info.doi, "sd.mohsenkazemi@yahoo.com"
                # )

                print("No open-access PDF link available via the API.")

# 10.1038/s41586-021-03392-8
# 10.1109/ICC52391.2025.11161971
