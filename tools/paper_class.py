from typing import List, Optional, Dict, Any

# from dataclasses import dataclass, field
from pydantic import BaseModel, Field
import uuid


class PaperInfo(BaseModel):
    paper_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    # Raw provenance
    raw_api_response: Dict[str, Any] = Field(default_factory=dict)
    raw_references: List[str] = Field(default_factory=list)
    # references: Optional[PaperInfo] = None
    raw_reference_text: Optional[str] = None
    # Core metadata
    pdf_urls: List[str] = Field(default_factory=list)
    keywords: List[str] = Field(default_factory=list)
    authors: List[str] = Field(default_factory=list)
    journal_conference: Optional[str] = None
    citation_count: Optional[int] = None
    abstract: Optional[str] = None
    title: Optional[str] = None
    year: Optional[int] = None
    doi: Optional[str] = None
    # Scoring
    priority_score: Optional[float] = None
