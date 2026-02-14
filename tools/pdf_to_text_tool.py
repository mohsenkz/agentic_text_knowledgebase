from download_pdf_tool import DownloadPdfTool
from search_paper_tool import SearchPaperTool
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from bson import json_util
from typing import Type
import fitz  # PyMuPDF
import json
import os


# %% Input
class PdfToTextToolInput(BaseModel):
    pdf_path: str = Field(..., description="Full local path to the PDF file.")


# %% Tool
class PdfToTextTool(BaseTool):
    name: str = "PDF To Text Tool"
    description: str = (
        "Extracts raw text content from a local PDF file and reports extraction quality."
    )
    args_schema: Type[PdfToTextToolInput] = PdfToTextToolInput

    def _run(self, input_model: PdfToTextToolInput) -> str:
        pdf_path = input_model.pdf_path

        if not os.path.isfile(pdf_path):
            return json_util.dumps(
                {
                    "reason": "file_not_found",
                    "pdf_path": pdf_path,
                    "status": "error",
                },
                indent=4,
            )

        try:
            doc = fitz.open(pdf_path)
        except Exception as e:
            return json_util.dumps(
                {
                    "reason": "cannot_open_pdf",
                    "pdf_path": pdf_path,
                    "message": str(e),
                    "status": "error",
                },
                indent=4,
            )

        text_pages = []
        empty_pages = 0

        for page in doc:
            text = page.get_text().strip()
            if text:
                text_pages.append(text)
            else:
                empty_pages += 1

        doc.close()

        full_text = "\n\n".join(text_pages)
        total_pages = len(text_pages) + empty_pages
        extracted_pages = len(text_pages)

        # --- Basic quality heuristics ---
        char_count = len(full_text)
        avg_chars_per_page = char_count / extracted_pages if extracted_pages > 0 else 0

        extraction_quality = "good"
        if extracted_pages == 0:
            extraction_quality = "failed"
        elif avg_chars_per_page < 200:
            extraction_quality = "poor"

        return json_util.dumps(
            {
                "status": "success" if extraction_quality != "failed" else "failed",
                "avg_chars_per_page": round(avg_chars_per_page, 2),
                "extraction_quality": extraction_quality,
                "extracted_pages": extracted_pages,
                "empty_pages": empty_pages,
                "total_pages": total_pages,
                "char_count": char_count,
                "pdf_path": pdf_path,
                "text": full_text,
            },
            indent=4,
        )


# %% test
if __name__ == "__main__":
    downloader_tool = DownloadPdfTool()
    details_tool = SearchPaperTool()
    text_tool = PdfToTextTool()

    print("Simulating Agent Workflow ...")

    # First, the 'researcher' agent uses the GetPaperDetailsTool
    print("\n1. Calling GetPaperDetailsTool...")
    query = "A machine learning approach to predicting psychosis using semantic density and latent content analysis"
    details_str = details_tool.run(article_doi_title=query)

    downloaded_file_path = None

    if "Error:" in details_str:
        print(f"🔴 Failed to get paper details: {details_str}")
    else:
        # Then the agent receives a JSON string and must parse it for the next step
        print("   - Parsing details...")
        paper_info = json.loads(details_str)
        pdf_url = paper_info.get("pdf_url")
        doi = paper_info.get("doi")

        if pdf_url and doi:
            # Next, the 'manager' agent uses the DownloadPdfTool
            print("\n2. Calling DownloadPdfTool...")
            safe_filename = doi.replace("/", "_")
            downloaded_file_path = downloader_tool.run(
                pdf_url=pdf_url,
                save_path="downloaded_pdfs",
                filename=safe_filename,
            )
            if "Error:" in downloaded_file_path:
                print(f"🔴 {downloaded_file_path}")
                downloaded_file_path = None  # Reset path on error
            else:
                print(f"   - PDF saved to: {downloaded_file_path}")
        else:
            print("🔴 Paper details received, but no PDF URL or DOI was found.")

    # --- Finally test the actual PdfToTextTool ---
    if downloaded_file_path:
        print(f"\n3. Testing PdfToTextTool on '{downloaded_file_path}'...")

        extracted_text = text_tool.run(pdf_path=downloaded_file_path)

        if not extracted_text.startswith("Error:"):
            print("\n✅ Tool executed successfully.")
            print("--- First 1000 characters of extracted text: ---\n")
            print(extracted_text[:1000])
            print(f"\n--- Total characters extracted: {len(extracted_text)} ---")
        else:
            print(f"\n🔴 Tool returned an error: {extracted_text}")
    else:
        print("\nSkipping PdfToTextTool test because no PDF was downloaded.")
