from dataclasses import asdict, dataclass, field
from typing import List, Optional, Type
from langchain_ollama import OllamaLLM
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from paper_class import PaperInfo
from pprint import pprint
import json
import re


# %% Input
class StructuredTextExtractionToolInput(BaseModel):
    raw_references_text: str = Field(
        ..., description="The raw text extracted from an article PDF to be parsed."
    )
    paper_info: str = Field(
        ..., description="PaperInfo object of the article of the PDF."
    )


# %% Tool
class StructuredTextExtractionTool(BaseTool):
    name: str = "References Extractor Tool"
    description: str = (
        "Processes raw references part text from an academic paper to extract structured bibliographic references and return list of new PaperInfo objects"
    )
    args_schema: Type[BaseModel] = StructuredTextExtractionToolInput

    ollama_llm = OllamaLLM(
        model="ollama/qwen3:8b", base_url="http://localhost:11434", timeout=1200
    )

    @staticmethod
    def _split_body_and_references(raw_text: str) -> tuple[str, str]:
        # Splits the document into main body and references section.
        pattern = r"^\s*(References|REFERENCES|Bibliography|Citations|Works Cited)\s*$"
        match = re.search(pattern, raw_text, re.MULTILINE)

        if match:
            body = raw_text[: match.start()]
            references_text = raw_text[match.end() :]
            print(f"✅ Found and split references section.")
            return body.strip(), references_text.strip()
        else:
            print(f"⚠️ References section header not found. Treating all text as body.")
            return raw_text.strip(), ""

    @staticmethod
    def _clean_and_chunk_body(body_text: str) -> List[str]:
        # Cleans and chunks the main body text into paragraphs.

        # Fix words hyphenated across lines
        cleaned_text = re.sub(r"-\n", "", body_text)
        # Split into paragraphs based on double newlines
        paragraphs = cleaned_text.split("\n\n")

        cleaned_chunks = []
        for para in paragraphs:
            # Normalize all whitespace within a paragraph to a single space
            clean_para = re.sub(r"\s+", " ", para).strip()
            if len(clean_para) > 150:  # Keep only meaningful paragraphs
                cleaned_chunks.append(clean_para)

        print(f"✅ Cleaned and split body into {len(cleaned_chunks)} chunks.")
        return cleaned_chunks

    def _run(self, raw_text: str) -> str:
        print("Starting Text Processing ...")
        if not raw_text or len(raw_text) < 100:
            return '{"error": "Input text is empty or too short."}'

        body_text, references_text = self._split_body_and_references(raw_text)
        body_chunks = self._clean_and_chunk_body(body_text)
        references = self._parse_references(references_text)

        processed_data = ProcessedText(
            body_chunks=body_chunks,
            references_extracted=references,
        )

        return json.dumps(asdict(processed_data), indent=2)


if __name__ == "__main__":
    sample_raw_text = """
    1. Abstract
    An Abstract about Important Things. This is the first paragraph.
    
    2. Introduction
    This is the second, much longer paragraph. It delves deep into the methodology.

    REFERENCES
    [1] A. Author, B. Coauthor, "Title of an Important Paper," Journal of Great Research, 2020.
    [2] Smith, J. and Doe, A. "A study on novel biomarkers in Alzheimer's." Journal of Neuroscience, (2022). doi:10.1234/neuro.2022.001
    [3] Reyes, E. et al. The role of ARIA in clinical trials. The Lancet Neurology. 2021. doi: 10.1016/S1474-4422(20)30456-7.
    """

    processor_tool = StructuredTextExtractionTool()
    result_json_string = processor_tool.run(raw_text=sample_raw_text)

    print("\n--- Tool Execution Complete ---")
    print("Tool returned the following JSON string:\n")
    print(result_json_string)

    try:
        processed_data = json.loads(result_json_string)
        print("\n--- Parsed Results ---")
        print(f"Found {len(processed_data['body_chunks'])} Body Chunks.")
        pprint(processed_data["body_chunks"][0][:100] + "...")
        print(f"\nFound {len(processed_data['references_extracted'])} References.")
        pprint(processed_data["references_extracted"])
    except json.JSONDecodeError as e:
        print(f"\n🔴 Failed to parse the tool's output string as JSON. Error: {e}")
