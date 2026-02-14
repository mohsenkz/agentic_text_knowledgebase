from knowledge_base_agentic.tools.get_paper_details_tool import GetPaperDetailsTool
from knowledge_base_agentic.tools.score_calculator_tool import ScoreCalculatorTool
from embedding_generator import EmbeddingGenerator
from knowledge_base.paper_class import PaperInfo
from knowledge_base.llm_client import LLMClient
from crewai import Process, Task, Crew, Agent
from vector_db_client import VectorDBClient
from dotenv import load_dotenv
from agents import (
    academic_researcher_agent,
    article_scorer_agent,
    knowledge_base_agent,
)
import heapq
import yaml
import time
import json
import os


load_dotenv()

CONFIG = {
    "research_topic": "ARIA (Amyloid-Related Imaging Abnormalities) and Alzheimer's Disease",
    "seed_queries": [
        "Privacy-preserving generative deep neural networks in medicine",
        "Synthetic data generation for electronic health records",
        "10.1136/bmj.m3933",
    ],
    # Scoring Weights (must sum to 1.0)
    "scoring_weights": {
        "citations": 0.01,
        "journal": 0.225,
        "recency": 0.2,
        "keyword": 0.2,
        "llm": 0.365,
    },
    "max_articles_to_process": 100,  # Stop after processing this many articles
    "human_review_threshold": 0.75,
    "journal_scores_file": "./scimagojr_journal_scores.xlsx",
    "db_collection_name": "medical_knowledge_base",
    "db_path": "./final_knowledge_base_db",
    "pdf_download_path": "./final_pdfs",
    "articles_folder": "./articles",
}


class MainController:
    def __init__(self, config: dict):
        self.processed_dois = set()
        self.priority_queue = []
        self.config = config

        self.crew = self._assemble_crew()

        print("--- Initializing Controller's Triage Tools ---")
        self.details_tool = GetPaperDetailsTool()
        self.llm_client = LLMClient()
        self.score_calculator = ScoreCalculatorTool(
            weights=config.get("scoring_weights"),
            subject_keywords=config.get("research_topic"),
        )
        print("✅ Main Controller and all components are ready.")

    @staticmethod
    def _load_task(task_file_name: str, agent_: Agent) -> Task:
        try:
            with open(f"tasks/{task_file_name}.yaml") as stream:
                tasks_config = yaml.safe_load(stream)
                return Task(**tasks_config[task_file_name], agent=agent_)
        except Exception as e:
            print(f"Error loading task '{task_file_name}': {e}")
            return None

    def _assemble_crew(self) -> Crew:
        researching_task = self._load_task(
            "paper_acquisition_and_initial_vetting_task", academic_researcher_agent
        )
        scoring_task = self._load_task(
            "comprehensive_scoring_and_quality_assurance_task", article_scorer_agent
        )
        db_writing_task = self._load_task(
            "content_ingestion_and_new_lead_generation_task", knowledge_base_agent
        )

        return Crew(
            agents=[
                academic_researcher_agent,
                article_scorer_agent,
                knowledge_base_agent,
            ],
            tasks=[researching_task, scoring_task, db_writing_task],
            process=Process.sequential,
            verbose=2,
        )

    def _triage_and_queue_papers(self, queries: list[str]):
        print(f"\n Triage Phase: Assessing {len(queries)} new leads ...")
        for query in queries:
            if not query or len(query) < 5:
                continue
            if not isinstance(query, str):
                continue

            details_str = self.details_tool.run(article_doi_title=query)
            if "Error:" in details_str:
                print(f"   - Triage failed for query '{query[:50]}...': {details_str}")
                continue

            paper_data = json.loads(details_str)
            paper_info = PaperInfo(**paper_data)  # Create the PaperInfo object

            if not paper_info.doi or paper_info.doi in self.processed_dois:
                continue

            llm_relevance_score = self.llm_client.score_abstract(
                paper_info.abstract, self.config["research_topic"]
            )

            priority_score_str = self.score_calculator.run(
                paper_info_raw=json.dumps(paper_data),
                llm_relevance_score=str(llm_relevance_score),
            )
            priority_score = float(priority_score_str)

            # We add the DOI to processed_dois THE MOMENT it enters the queue to prevent it from ever being added again.
            self.processed_dois.add(paper_info.doi)
            heapq.heappush(self.priority_queue, (-priority_score, paper_info))
            print(
                f"   + Queued '{paper_info.title[:50]}...' with score {priority_score:.3f}"
            )
            time.sleep(1)

    def run(self):
        self._triage_and_queue_papers(self.config["seed_queries"])

        while (
            self.priority_queue
            and len(self.processed_dois) <= self.config["max_articles_to_process"]
        ):
            neg_score, paper_to_process = heapq.heappop(self.priority_queue)
            current_query = paper_to_process.doi
            priority_score = -neg_score

            print("\n" + "=" * 50)
            print(
                f"🚀 Crew starting work on HIGHEST PRIORITY paper (Score: {priority_score:.3f})"
            )
            print(f"   - DOI: {current_query}")
            print("=" * 50)

            # Kick Off the Crew
            crew_result = self.crew.kickoff(
                inputs={
                    "query": current_query,
                    "research_topic": self.config["research_topic"],
                }
            )

            try:
                new_references = json.loads(crew_result)
                if isinstance(new_references, list) and new_references:
                    self._triage_and_queue_papers(new_references)
            except (json.JSONDecodeError, TypeError):
                print(
                    f"⚠️ Could not parse new references from crew output: {crew_result}"
                )

            time.sleep(2)

        print("\n\n🎉 Knowledge Base Creation Complete 🎉")
        print(f"Processed a total of {len(self.processed_dois)} unique papers.")


# %% ==============================================================================
if __name__ == "__main__":
    controller = MainController(config=CONFIG)
    controller.run()

    # Final Step: Test the newly created knowledge base.
    print("\n--- Performing a final test search on the knowledge base ---")
    try:
        print("Initializing DB client for final test...")
        embedder = EmbeddingGenerator()
        db_client = VectorDBClient(
            collection_name=CONFIG["db_collection_name"],
            embedder=embedder,
            path=CONFIG["db_path"],
        )

        final_query = "What are the main privacy concerns when creating artificial health records?"
        search_results = db_client.search(final_query, n_results=3)

        if (
            search_results
            and search_results.get("documents")
            and search_results["documents"][0]
        ):
            print("\n--- Top 3 Search Results ---")
            docs = search_results["documents"][0]
            metadatas = search_results["metadatas"][0]
            for doc, meta in zip(docs, metadatas):
                print(
                    f"\n📄 From Paper: '{meta.get('title')}' (DOI: {meta.get('doi')})"
                )
                print(f"   Chunk: '{doc}'")
        else:
            print("\nSearch returned no results.")
    except Exception as e:
        print(f"🔴 An error occurred during the final search test: {e}")
