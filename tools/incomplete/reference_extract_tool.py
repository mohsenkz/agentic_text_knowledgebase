from langchain_core.prompts import ChatPromptTemplate
from dataclasses import asdict, dataclass, field
from langchain_ollama import ChatOllama
from typing import List, Optional, Type
from langchain_ollama import OllamaLLM
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from paper_class import PaperInfo
from pprint import pprint
import json
import re

# %% Input
class ReferenceExtractToolInput(BaseModel):
    raw_text: str = Field(
        ..., description="The full, raw text content extracted from a PDF."
    )
    paper_info: str = Field(
        ..., description="PaperInfo object of the article of the PDF."
    )


# %% Tool
class ReferenceExtractTool(BaseTool):
    name: str = "Scholarly Text Processor"
    description: str = (
        "Processes raw text from an academic paper to extract clean body chunks and structured bibliographic references."  # <--- CORRECTION: Added a clear description.
    )
    args_schema: Type[BaseModel] = ReferenceExtractToolInput

    @staticmethod
    def _extract_doi_from_reference(text: str) -> Optional[str]:
        match = re.search(r"doi[:\s/]+([\S]+)", text, re.IGNORECASE)
        return match.group(1).strip("., ") if match else None

    @staticmethod
    def _extract_title_from_reference(text: str) -> Optional[str]:
        match = re.search(r'[`"“]([^"”]+)[`"”]', text)
        return match.group(1).strip() if match else None

    def _parse_references(self, references_text: str) -> List[PaperInfo]:
        # Hybrid approach to parse references using regex and an LLM for validation.
        if not references_text:
            return []

        # Split into entries. Looks for a newline followed by [d] or d.
        reference_entries = re.split(r"\n\s*(?:\[\d+\]|\d+\.)", references_text)

        parsed_papers: List[PaperInfo] = []
        for ref_entry in reference_entries:
            ref_entry = ref_entry.strip()
            if len(ref_entry) < 25:
                continue  # Skip short, invalid entries

            pre_extracted = {
                "title": self._extract_title_from_reference(ref_entry),
                "doi": self._extract_doi_from_reference(ref_entry),
            }

            # Assuming LLMClient can take a prompt and return a structured JSON string.
            try:
                prompt = self._generate_guided_prompt(ref_entry, pre_extracted)

                # In a real scenario, you have to call your llm_client instance
                response_json_str = self.llm_client.generate_json(prompt)

                # For this corrected example, we'll simulate the LLM fixing the data
                simulated_llm_data = pre_extracted
                if not simulated_llm_data[
                    "title"
                ]:  # Simulate LLM finding title if regex failed
                    simulated_llm_data["title"] = (
                        f"Simulated Title for Ref: {ref_entry[:30]}..."
                    )

                final_data_dict = simulated_llm_data

                paper = PaperInfo(**final_data_dict)
                parsed_papers.append(paper)

            except (json.JSONDecodeError, TypeError) as e:
                print(
                    f"❌ Failed to parse LLM response for: '{ref_entry[:50]}...'. Error: {e}"
                )
                continue

        print(f"✅ Parsed {len(parsed_papers)} references.")
        return parsed_papers

    def _run(self, raw_references_text: str) -> str:
        print("Starting Text Processing ...")
        if not raw_references_text or len(raw_references_text) < 20:
            return '{"error": "Input references text is empty or too short."}'

        references = self._parse_references(raw_references_text)

        return json.dumps(asdict(references), indent=2)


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

    processor_tool = ReferenceExtractTool()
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
