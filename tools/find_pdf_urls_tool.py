from typing import Any, Type, Optional, List, Dict
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from urllib.parse import urlparse
from bson import json_util
import requests
import logging
import json
import re


# %% Optional: a structured link item model to keep provenance clear
class LinkItem(BaseModel):
    provenance: Optional[Dict[str, Any]] = None  # any extra provenance/context
    host_type: Optional[str] = None
    license: Optional[str] = None
    pmc_id: Optional[str] = None
    type: Optional[str] = None  # e.g., "oa_pdf", "direct_pdf", "paid_link"
    note: Optional[str] = None
    pdf_url: str
    source: str


# %% Input
class FindPdfLinksToolInput(BaseModel):
    doi: Optional[str] = Field(
        None, description="DOI of the paper (preferred if available)."
    )
    title: Optional[str] = Field(
        None, description="Title of the paper (used as fallback)."
    )
    email: str = Field(..., description="Contact email required by Unpaywall API.")
    article_url: Optional[str] = Field(
        None, description="Direct article URL (optional)."
    )


# %% Tool
class FindPdfLinksTool(BaseTool):
    name: str = "Find Link to download PDF Tool"
    description: str = (
        "Find open access PDF links via Unpaywall; if OA is not available, "
        "return publisher paywall page URL by resolving the DOI. Also searches "
        "PubMed Central (PMC) by title when DOI is not provided."
    )
    args_schema: Type[FindPdfLinksToolInput] = FindPdfLinksToolInput

    def __init__(self):
        super().__init__()
        self._logger = logging.getLogger(self.__class__.__name__)
        self._logger.setLevel(logging.INFO)
        if not self._logger.handlers:
            ch = logging.StreamHandler()
            ch.setFormatter(
                logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")
            )
            self._logger.addHandler(ch)

        # Simple in-process cache to avoid duplicate lookups in a single run
        self._oa_cache: Dict[str, str] = {}

    def _fetch_oa_via_unpaywall(self, doi: str, email: str) -> List[Dict[str, Any]]:
        # Return a list of OA PDF link entries via Unpaywall.
        # Each entry looks like: {"source": "unpaywall", "pdf_url": "...", "host_type": "...", "license": "..."}

        results: List[Dict[str, Any]] = []
        if not doi or not email:
            return results
        api_url = f"https://api.unpaywall.org/v2/{doi}"
        try:
            resp = requests.get(api_url, params={"email": email}, timeout=60)
            resp.raise_for_status()
            data = resp.json() or {}

            locations = []
            if data.get("best_oa_location"):
                locations.append(data["best_oa_location"])
            locations.extend(data.get("oa_locations", []))

            for loc in locations:
                pdf_url = loc.get("url_for_pdf") or loc.get("url")
                if pdf_url:
                    results.append(
                        {
                            "source": "unpaywall",
                            "pdf_url": pdf_url,
                            "host_type": loc.get("host_type"),
                            "license": loc.get("license"),
                        }
                    )
        except requests.exceptions.RequestException as e:
            self._logger.warning("Unpaywall request failed for DOI %s: %s", doi, e)
        except Exception as e:
            self._logger.exception("Unpaywall lookup failed for DOI %s: %s", doi, e)
        return results

    def _resolve_publisher_page(
        self, doi: Optional[str], article_url: Optional[str]
    ) -> Optional[str]:
        # Priority: explicit article_url
        if article_url:
            self._logger.info(
                "Using explicit article URL as paywalled/publisher page: %s",
                article_url,
            )
            return article_url

        if doi:
            try:
                r = requests.get(
                    f"https://doi.org/{doi}", timeout=15, allow_redirects=True
                )
                if r.url:
                    self._logger.info("Resolved publisher page via DOI to: %s", r.url)
                    return r.url
            except Exception as e:
                self._logger.exception("DOI resolution failed for %s: %s", doi, e)
        return None

    def _query_pmc(
        self, doi: Optional[str] = None, title: Optional[str] = None
    ) -> List[Dict[str, str]]:
        # Query PubMed Central via NCBI E-utilities.

        results: List[Dict[str, str]] = []
        if not doi and not title:
            return results

        # Build search term
        if doi:
            term = f"{doi}[DOI]"
        else:
            # Title fallback (quoted for precision)
            safe_title = re.sub(r"[^\w\s]", " ", title)
            term = f'"{safe_title}"[Title]'

        search_url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"

        try:
            search_resp = requests.get(
                search_url,
                params={
                    "db": "pmc",
                    "term": term,
                    "retmode": "json",
                },
                timeout=30,
            )
            search_resp.raise_for_status()
            ids = search_resp.json().get("esearchresult", {}).get("idlist", [])

            for pmc_id in ids:
                pdf_url = f"https://www.ncbi.nlm.nih.gov/pmc/articles/PMC{pmc_id}/pdf"
                results.append(
                    {
                        "source": "pmc",
                        "pdf_url": pdf_url,
                        "pmc_id": pmc_id,
                    }
                )
        except requests.exceptions.RequestException:
            pass

        return results

    def _looks_like_pdf(self, url: str) -> bool:
        if not url:
            return False
        if url.lower().endswith(".pdf"):
            return True
        try:
            resp = requests.head(url, allow_redirects=True, timeout=15)
            ct = resp.headers.get("Content-Type", "")
            if "pdf" in ct.lower():
                return True
        except Exception:
            pass
        return False

    def _resolve_final_doi_pdf(self, doi: Optional[str]) -> Optional[str]:
        if not doi:
            return None
        try:
            r = requests.get(f"https://doi.org/{doi}", timeout=15, allow_redirects=True)
            final_url = r.url if r else None
            if final_url and (
                final_url.lower().endswith(".pdf")
                or "pdf" in r.headers.get("Content-Type", "").lower()
            ):
                return final_url
        except Exception as e:
            self._logger.exception("DOI resolution failed for %s: %s", doi, e)
        return None

    def _collect_all_pdf_links(
        self,
        doi: Optional[str],
        title: Optional[str],
        article_url: Optional[str],
        email: str,
    ) -> List[Dict[str, Any]]:
        """
        Collect all possible PDF links from:
        1) Unpaywall OA locations (all, in order)
        2) DOI.org final PDF (if available)
        3) PubMed Central (PMC) PDFs by title (when no DOI)
        4) Direct article URL (if it points to a PDF)

        Returns a list of dicts, each with provenance info.
        """
        links: List[Dict[str, Any]] = []

        # 1) Unpaywall OA locations (all)
        if doi:
            oa_links = self._fetch_oa_via_unpaywall(doi, email)
            for loc in oa_links:
                pdf_url = loc.get("pdf_url") or loc.get("url_for_pdf") or loc.get("url")
                if not pdf_url:
                    continue
                links.append(
                    LinkItem(
                        pdf_url=pdf_url,
                        source="unpaywall",
                        type="oa_pdf",
                        host_type=loc.get("host_type"),
                        license=loc.get("license"),
                        provenance={"best_oa_location": loc, "oa_url_entry": True},
                        note="Unpaywall OA location",
                    ).dict()
                )

        # 2) Optional: doi.org final PDF as an extra source (even if OA exists)
        if doi:
            doi_pdf = self._resolve_final_doi_pdf(doi)
            if doi_pdf:
                links.append(
                    LinkItem(
                        pdf_url=doi_pdf,
                        source="doi.org",
                        type="direct_pdf",
                        provenance={"resolved_via": "DOI.org", "final_url": doi_pdf},
                        note="DOI.org resolution to direct PDF",
                    ).dict()
                )

        # 3) PMC search by title if no DOI
        if not doi and title:
            self._Logger.info(
                "No DOI provided; attempting PMC search by title: %s", title
            )
            pmc_results = self._query_pmc(doi=None, title=title)
            for r in pmc_results:
                pdf_url = r.get("pdf_url")
                if pdf_url:
                    links.append(
                        LinkItem(
                            pdf_url=pdf_url,
                            source="pmc",
                            pmc_id=r.get("pmc_id"),
                            type="oa_pdf",
                            provenance={
                                "pmc_id": r.get("pmc_id"),
                                "source": "PMC esearch",
                            },
                            note="PMC PDF",
                        ).dict()
                    )

        # 4) Direct article URL if applicable
        if article_url and self._looks_like_pdf(article_url):
            links.append(
                LinkItem(
                    pdf_url=article_url,
                    source="direct_url",
                    type="direct_pdf",
                    provenance={"source_url": article_url},
                    note="Direct article URL detected as PDF",
                ).dict()
            )

        # Deduplicate by URL while preserving order
        seen = set()
        uniq: List[Dict[str, Any]] = []
        for l in links:
            u = l.get("pdf_url")
            if not u:
                continue
            if u not in seen:
                seen.add(u)
                uniq.append(l)

        return uniq

    def _run(self, input_model: FindPdfLinksToolInput) -> str:
        doi = (input_model.doi or "").strip() if input_model.doi else ""
        title = (input_model.title or "").strip() if input_model.title else ""
        article_url = (
            (input_model.article_url or "").strip() if input_model.article_url else ""
        )
        email = (input_model.email or "").strip()

        if not doi:
            if not title:
                if not article_url:
                    return json_util.dumps(
                        {
                            "status": "failed",
                            "reason": "No DOI or article_url or title provided",
                        },
                        indent=4,
                    )

        # Collect all possible PDF links from all sources with provenance
        pdf_links = self._collect_all_pdf_links(
            doi=doi, title=title, article_url=article_url, email=email
        )

        if pdf_links:
            result = {
                "status": "success",
                "links": pdf_links,
            }
            return json_util.dumps(result, indent=4)

        # If nothing OA found, fall back to publisher page (unchanged)
        paywalled_url = self._resolve_publisher_page(doi, article_url)
        if paywalled_url:
            result = {"status": "not_open_access", "paywalled_url": paywalled_url}
            return json_util.dumps(result, indent=4)

        result = {
            "status": "not_found",
            "message": "Could not locate OA or publisher link.",
        }
        return json_util.dumps(result, indent=4)


if __name__ == "__main__":
    tool = FindPdfLinksTool()
    sample = FindPdfLinksToolInput(
        doi="10.1038/s41586-020-2649-2",
        article_url=None,
        email="your_email@example.com",
    )
    print(tool.run(sample))
