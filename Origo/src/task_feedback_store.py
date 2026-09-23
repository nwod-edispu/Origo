"""Per-task feedback knowledge base using ChromaDB.

Stores task_feedback_analyst breakdowns per task and retrieves them during
task execution to modify each task's query prompt.
"""

import hashlib
import os
import re
from datetime import datetime
from typing import List, Dict, Optional

import chromadb
from chromadb.config import Settings
from openai import OpenAI


class TaskFeedbackStore:
    """Stores and retrieves task-specific feedback summaries from per-task ChromaDB collections."""

    def __init__(
        self,
        feedback_dir: str = "feedbacks",
        top_k: int = 3,
        similarity_threshold: float = 0.5,
        max_feedbacks: int = 10000,
        unused_days: int = 90,
        cleanup_on_init: bool = True,
    ):
        """
        Initialize the task feedback store.

        Args:
            feedback_dir: Base path (used to determine ChromaDB storage location, same as FeedbackRetriever)
            top_k: Number of top similar feedbacks to retrieve per task
            similarity_threshold: Minimum similarity score (0-1) to include feedback
            max_feedbacks: Maximum number of feedbacks per task collection
            unused_days: Days before unused feedback is considered for deletion
            cleanup_on_init: Whether to run cleanup on initialization
        """
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.max_feedbacks = max_feedbacks
        self.unused_days = unused_days
        self.cleanup_on_init = cleanup_on_init

        self.openai_client = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("OPENROUTER_API_BASE"),
        )
        self.embedding_model = "text-embedding-3-large"

        chroma_db_path = os.path.join(
            os.path.dirname(feedback_dir) or ".", "db", "feedback_chroma"
        )
        os.makedirs(chroma_db_path, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=chroma_db_path,
            settings=Settings(anonymized_telemetry=False),
        )

        self._collections: Dict[str, any] = {}

        if self.cleanup_on_init:
            self._cleanup_all_task_collections()

    @staticmethod
    def _chroma_collection_name_for_task(task_name: str) -> str:
        """Build a ChromaDB-valid collection name (max 63 chars, alnum + _ - only).

        Long task names like computation_based_retrosynthesis_pathway_discovery exceed
        Chroma's limit; use a stable MD5 suffix in that case.
        """
        prefix = "task_feedback_"
        safe_name = task_name.replace(" ", "_").replace("/", "_")
        legacy = f"{prefix}{safe_name}"
        # Chroma: 3–63 chars; start/end alphanumeric; only [a-zA-Z0-9_-]
        valid = (
            3 <= len(legacy) <= 63
            and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{1,61}[a-zA-Z0-9]", legacy)
            is not None
        )
        if valid:
            return legacy
        digest = hashlib.md5(task_name.encode("utf-8")).hexdigest()
        # prefix (14) + 32 hex = 46 chars
        return f"{prefix}{digest}"

    def _get_collection(self, task_name: str):
        """Get or create a ChromaDB collection for a task."""
        coll_name = self._chroma_collection_name_for_task(task_name)
        if coll_name not in self._collections:
            self._collections[coll_name] = self.client.get_or_create_collection(
                name=coll_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collections[coll_name]

    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a text string."""
        if not text or not text.strip():
            raise ValueError("Cannot embed empty text")
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=text,
        )
        return response.data[0].embedding

    def _cleanup_all_task_collections(self):
        """Run cleanup on all known task collections."""
        try:
            collections = self.client.list_collections()
            now = datetime.now()
            for coll in collections:
                if coll.name.startswith("task_feedback_"):
                    self._cleanup_collection(coll, now)
        except Exception as e:
            print(f"Warning: Task feedback cleanup error: {e}")

    def _cleanup_collection(self, collection, now: datetime):
        """Remove old feedbacks from a collection."""
        try:
            results = collection.get()
            if not results.get("ids") or len(results["ids"]) == 0:
                return
            ids_to_remove = []
            metadatas = results.get("metadatas", [])
            for i, doc_id in enumerate(results["ids"]):
                meta = metadatas[i] if i < len(metadatas) else {}
                last_str = meta.get("last_accessed", meta.get("timestamp", ""))
                if last_str:
                    try:
                        dt = datetime.strptime(last_str, "%Y%m%d_%H%M%S")
                        days = (now - dt).total_seconds() / 86400
                        if days > self.unused_days:
                            ids_to_remove.append(doc_id)
                    except Exception:
                        pass
            if ids_to_remove:
                collection.delete(ids=ids_to_remove)
        except Exception as e:
            print(f"Warning: Cleanup error for {collection.name}: {e}")

    def store_task_feedbacks(
        self,
        feedback_id: str,
        task_chain: List[str],
        user_query: str,
        task_feedback_dict: Dict[str, str],
    ) -> None:
        """
        Store task-specific feedback summaries from task_feedback_analyst.

        Args:
            feedback_id: Unique identifier for the feedback run
            task_chain: List of task names in the run
            user_query: The user query for the run
            task_feedback_dict: Dict mapping task_name to feedback summary string
        """
        if not task_feedback_dict:
            return

        task_chain_str = ", ".join(task_chain) if task_chain else ""
        text_to_embed = f"Task chain: {task_chain_str}\nUser query: {user_query}"
        timestamp_str = datetime.now().strftime("%Y%m%d_%H%M%S")

        try:
            embedding = self._get_embedding(text_to_embed)
        except Exception as e:
            print(f"Warning: Failed to get embedding for task feedback store: {e}")
            return

        for task_name, feedback_summary in task_feedback_dict.items():
            if not feedback_summary or not feedback_summary.strip():
                continue

            doc_id = f"{feedback_id}_{task_name}"
            metadata = {
                "feedback_id": feedback_id,
                "task_name": task_name,
                "task_chain": task_chain_str,
                "timestamp": timestamp_str,
                "last_accessed": timestamp_str,
            }

            try:
                collection = self._get_collection(task_name)
                collection.upsert(
                    ids=[doc_id],
                    embeddings=[embedding],
                    documents=[feedback_summary],
                    metadatas=[metadata],
                )
            except Exception as e:
                print(f"Warning: Failed to store task feedback for {task_name}: {e}")

    def retrieve_for_task(
        self,
        task_name: str,
        task_chain: List[str],
        top_k: Optional[int] = None,
    ) -> str:
        """
        Retrieve relevant feedback summaries for a task by task chain similarity.

        Args:
            task_name: The task to retrieve feedback for
            task_chain: Current task chain for similarity search
            top_k: Number of results (default from init)

        Returns:
            Concatenated feedback summary strings, or empty string if none found
        """
        k = top_k if top_k is not None else self.top_k
        task_chain_str = ", ".join(task_chain) if task_chain else ""

        if not task_chain_str.strip():
            return ""

        try:
            query_embedding = self._get_embedding(task_chain_str)
        except Exception as e:
            print(f"Warning: Failed to get embedding for task feedback retrieve: {e}")
            return ""

        try:
            collection = self._get_collection(task_name)
            results = collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
            )
        except Exception as e:
            print(f"Warning: Failed to query task feedback for {task_name}: {e}")
            return ""

        if not results.get("ids") or not results["ids"][0]:
            return ""

        parts = []
        for i, doc_id in enumerate(results["ids"][0]):
            distance = (
                results["distances"][0][i]
                if results.get("distances")
                else 1.0
            )
            similarity = 1.0 - distance
            if similarity < self.similarity_threshold:
                continue

            doc = (
                results["documents"][0][i]
                if results.get("documents")
                else None
            )
            if doc:
                parts.append(doc)

        return "\n\n---\n\n".join(parts) if parts else ""
