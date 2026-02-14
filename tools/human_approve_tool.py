from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from dataclasses import dataclass
from agentic_kb_ft.tools.done.paper_class import PaperInfo
from dataclasses import asdict
from bson import json_util
from typing import Type
from pydantic import BaseModel, Field
from crewai.tools import BaseTool
from agentic_kb_ft.tools.done.paper_class import PaperInfo
from bson import json_util
from typing import Type
import os
import json


# %% Iuput
class HumanApprovePdfInput(BaseModel):
    paper_info_raw: str = Field(
        ..., description="PaperInfo JSON string for the paper under review."
    )


# %% Tool
class HumanApprovePdfTool(BaseTool):
    name: str = "Human PDF Approval Tool"
    description: str = (
        "Human-in-the-loop tool to approve or reject a paper after manual PDF download."
    )
    args_schema: Type[BaseModel] = HumanApprovePdfInput

    def _run(self, paper_info_raw: str) -> str:
        try:
            paper = PaperInfo(**json.loads(paper_info_raw))
        except Exception as e:
            return json_util.dumps(
                {
                    "status": "error",
                    "reason": "Invalid PaperInfo",
                    "message": str(e),
                },
                indent=4,
            )

        print("\n" + "=" * 80)
        print("🕵️  HUMAN-IN-THE-LOOP PDF APPROVAL  🕵️")
        print("=" * 80)

        print(f"\n📄 Title: {paper.title}")
        print(f"   DOI: {paper.doi}")
        print(f"   Year: {paper.year}")
        print(f"   Citations: {paper.citation_count}")
        print(f"   Original PDF URL: {paper.pdf_url}")

        print(
            "\nIf you decide to approve this article, please download the PDF file manually. Otherwise, you can exclude it."
        )

        while True:
            decision = (
                input("\n➡️ Approve this paper after manual PDF download? (y/n): ")
                .strip()
                .lower()
            )

            if decision in {
                "y",
                "yes",
                "yeah",
                "yep",
                "yea",
                "ye",
                "ok",
                "okay",
                "done",
                "downloaded",
                "completed",
            }:
                pdf_path = input(
                    "📂 Enter the FULL path to the downloaded PDF file: "
                ).strip()

                if not pdf_path:
                    print("⚠️ No path provided. Please try again.")
                    continue

                if not os.path.isfile(pdf_path):
                    print("❌ File not found. Please check the path and try again.")
                    continue

                note = input("📝 Optional note (press Enter to skip): ").strip()

                print("✅ Human approved the paper and PDF file.")

                return json_util.dumps(
                    {
                        "status": "approved",
                        "pdf_path": pdf_path,
                        "note": note,
                    },
                    indent=4,
                )

            elif decision in {"n", "no", "nope", "nah", "not", "skip", "reject"}:
                reason = input(
                    "📝 Optional rejection reason (press Enter to skip): "
                ).strip()

                print("❌ Human rejected the paper.")

                return json_util.dumps(
                    {
                        "status": "rejected",
                        "reason": reason or "human_rejected",
                    },
                    indent=4,
                )

            else:
                print("Invalid input. Please enter 'y' or 'n'.")


if __name__ == "__main__":
    dummy_sample_paper = PaperInfo(
        title="A Novel Approach to Generating Synthetic Medical Data Using VAEs",
        doi="10.1101/2023.dummy.paper",
        citation_count=12,
        year=2024,
        abstract=(
            "Generative models, particularly variational autoencoders (VAEs), present a promising "
            "avenue for creating synthetic datasets that mimic the statistical properties of real-world "
            "models trained on the original data, thereby preserving patient privacy without "
            "sacrificing utility."
        ),
    )
    paper_dict = asdict(dummy_sample_paper)
    paper_json_string = json_util.dumps(paper_dict)
    human_tool = HumanApprovePdfTool()
    decision_str = human_tool.run(paper_info_raw=paper_json_string)

    print("\nMain Script Resumes ...")
    if decision_str:
        print("The main script would now proceed to download.", decision_str)
    else:
        print("The main script would now discard this paper.", decision_str)
