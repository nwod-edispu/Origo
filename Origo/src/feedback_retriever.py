import os
import json
from datetime import datetime
from typing import List, Dict, Any, Optional
import chromadb
from chromadb.config import Settings
from openai import OpenAI


class FeedbackRetriever:
    """Semantic retriever for feedback using ChromaDB and OpenAI embeddings."""
    
    def __init__(self, feedback_dir: str, max_days: int = 30, top_k: int = 5, similarity_threshold: float = 0.7,
                 max_feedbacks: int = 10000, unused_days: int = 90, cleanup_on_init: bool = True):
        """
        Initialize the feedback retriever.
        
        Args:
            feedback_dir: Base directory path (used to determine ChromaDB storage location)
            max_days: Maximum age of feedbacks to consider (in days)
            top_k: Number of top similar feedbacks to retrieve
            similarity_threshold: Minimum similarity score (0-1) to include feedback
            max_feedbacks: Maximum number of feedbacks to keep in ChromaDB
            unused_days: Days before unused feedback is considered for deletion
            cleanup_on_init: Whether to run cleanup on initialization
        """
        self.max_days = max_days
        self.top_k = top_k
        self.similarity_threshold = similarity_threshold
        self.max_feedbacks = max_feedbacks
        self.unused_days = unused_days
        self.cleanup_on_init = cleanup_on_init
        
        # Initialize OpenAI client for embeddings
        self.openai_client = OpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url=os.getenv("OPENROUTER_API_BASE")
        )
        self.embedding_model = "text-embedding-3-large"
        
        # Initialize ChromaDB
        chroma_db_path = os.path.join(os.path.dirname(feedback_dir), "db", "feedback_chroma")
        os.makedirs(chroma_db_path, exist_ok=True)
        
        self.client = chromadb.PersistentClient(
            path=chroma_db_path,
            settings=Settings(anonymized_telemetry=False)
        )
        
        # Get or create collection for query-based retrieval
        self.collection = self.client.get_or_create_collection(
            name="feedbacks",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Get or create collection for task chain-based retrieval
        self.task_chain_collection = self.client.get_or_create_collection(
            name="feedback_task_chains",
            metadata={"hnsw:space": "cosine"}
        )
        
        # Run cleanup if enabled
        if self.cleanup_on_init:
            self._cleanup_old_feedbacks()
    
    def _get_embedding(self, text: str) -> List[float]:
        """Get embedding for a text string."""
        response = self.openai_client.embeddings.create(
            model=self.embedding_model,
            input=text
        )
        return response.data[0].embedding
    
    def _is_feedback_valid(self, data: Dict[str, Any], timestamp: datetime) -> bool:
        """Check if feedback is valid based on time and content."""
        now = datetime.now()
        delta = now - timestamp
        days = delta.total_seconds() / 86400
        
        if days > self.max_days:
            return False
        
        # Skip feedbacks with "Not" rating and no feedback text
        if "Not" in data.get("rating", "") and not data.get("feedback", ""):
            return False
        
        return True
    
    def _store_full_feedback(self, feedback_id: str, data: Dict[str, Any], timestamp_str: str):
        """
        Store full feedback data in ChromaDB.
        
        Args:
            feedback_id: Unique identifier for the feedback (timestamp string)
            data: Full feedback data dictionary
            timestamp_str: Timestamp string for the feedback
        """
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Serialize full feedback data to JSON string
        full_data_json = json.dumps(data, ensure_ascii=False)
        
        # Create text for embedding (user query for semantic search)
        text_to_embed = f"User Query: {data.get('user_query', '')}\n"
        
        # Get embedding for query-based retrieval
        try:
            embedding = self._get_embedding(text_to_embed)
        except Exception as e:
            print(f"Error getting embedding for feedback {feedback_id}: {e}")
            return
        
        # Prepare metadata
        task_chain = data.get("task_chain", [])
        task_chain_str = ", ".join(task_chain) if task_chain else ""
        
        metadata = {
            "user_query": data.get("user_query", "")[:500],  # Limit length for metadata
            "rating": data.get("rating", ""),
            "has_feedback": bool(data.get("feedback", "")),
            "timestamp": timestamp_str,
            "task_chain": task_chain_str,
            "last_accessed": now_str  # Initialize with current time
        }
        
        # Store in ChromaDB for query-based retrieval
        try:
            self.collection.upsert(
                ids=[feedback_id],
                embeddings=[embedding],
                documents=[full_data_json],  # Store full JSON as document
                metadatas=[metadata]
            )
        except Exception as e:
            print(f"Error storing feedback {feedback_id} in ChromaDB: {e}")
            return
        
        # Also store task chain embedding if task_chain exists
        if task_chain:
            try:
                task_chain_embedding = self._get_embedding(task_chain_str)
                
                # Store in task chain collection
                self.task_chain_collection.upsert(
                    ids=[feedback_id],
                    embeddings=[task_chain_embedding],
                    documents=[full_data_json],  # Store full JSON here too
                    metadatas=[metadata]
                )
            except Exception as e:
                print(f"Error storing task chain for feedback {feedback_id}: {e}")
    
    def _update_last_accessed(self, feedback_id: str):
        """Update last_accessed timestamp for a feedback."""
        now_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        try:
            # Get current metadata
            results = self.collection.get(ids=[feedback_id])
            if results["ids"] and len(results["ids"]) > 0:
                current_metadata = results["metadatas"][0] if results["metadatas"] else {}
                current_metadata["last_accessed"] = now_str
                
                # Update metadata (ChromaDB doesn't have direct update, so we need to upsert)
                # Get current embedding and document
                current_embedding = results["embeddings"][0] if results["embeddings"] else None
                current_document = results["documents"][0] if results["documents"] else None
                
                if current_embedding and current_document:
                    self.collection.upsert(
                        ids=[feedback_id],
                        embeddings=[current_embedding],
                        documents=[current_document],
                        metadatas=[current_metadata]
                    )
        except Exception as e:
            print(f"Error updating last_accessed for feedback {feedback_id}: {e}")
        
        # Also update in task chain collection
        try:
            task_results = self.task_chain_collection.get(ids=[feedback_id])
            if task_results["ids"] and len(task_results["ids"]) > 0:
                current_metadata = task_results["metadatas"][0] if task_results["metadatas"] else {}
                current_metadata["last_accessed"] = now_str
                
                current_embedding = task_results["embeddings"][0] if task_results["embeddings"] else None
                current_document = task_results["documents"][0] if task_results["documents"] else None
                
                if current_embedding and current_document:
                    self.task_chain_collection.upsert(
                        ids=[feedback_id],
                        embeddings=[current_embedding],
                        documents=[current_document],
                        metadatas=[current_metadata]
                    )
        except Exception as e:
            print(f"Error updating last_accessed in task chain collection for feedback {feedback_id}: {e}")
    
    
    def _cleanup_old_feedbacks(self):
        """Remove old/unused feedbacks based on size limits and unused_days."""
        try:
            # Get all feedbacks from ChromaDB
            all_results = self.collection.get()
            if not all_results.get("ids") or len(all_results["ids"]) == 0:
                return
            
            feedback_ids = all_results["ids"]
            metadatas = all_results.get("metadatas", [])
            
            # Build list of feedbacks with their last_accessed timestamps
            feedbacks_with_times = []
            now = datetime.now()
            
            for i, feedback_id in enumerate(feedback_ids):
                metadata = metadatas[i] if i < len(metadatas) else {}
                last_accessed_str = metadata.get("last_accessed", "")
                timestamp_str = metadata.get("timestamp", "")
                
                # Use last_accessed if available, otherwise use timestamp
                time_str = last_accessed_str if last_accessed_str else timestamp_str
                
                if time_str:
                    try:
                        time_obj = datetime.strptime(time_str, "%Y%m%d_%H%M%S")
                        delta = now - time_obj
                        days = delta.total_seconds() / 86400
                        
                        feedbacks_with_times.append({
                            "id": feedback_id,
                            "days_since_access": days,
                            "metadata": metadata
                        })
                    except Exception:
                        # If parsing fails, treat as very old
                        feedbacks_with_times.append({
                            "id": feedback_id,
                            "days_since_access": self.unused_days + 1,
                            "metadata": metadata
                        })
            
            # Sort by days_since_access (oldest first)
            feedbacks_with_times.sort(key=lambda x: x["days_since_access"], reverse=True)
            
            # Remove feedbacks older than unused_days
            ids_to_remove = []
            for fb in feedbacks_with_times:
                if fb["days_since_access"] > self.unused_days:
                    ids_to_remove.append(fb["id"])
            
            # If still over max_feedbacks limit, remove oldest until under limit
            remaining_count = len(feedback_ids) - len(ids_to_remove)
            if remaining_count > self.max_feedbacks:
                # Remove additional oldest feedbacks
                additional_to_remove = remaining_count - self.max_feedbacks
                for fb in feedbacks_with_times:
                    if fb["id"] not in ids_to_remove and additional_to_remove > 0:
                        ids_to_remove.append(fb["id"])
                        additional_to_remove -= 1
            
            # Remove from both collections
            if ids_to_remove:
                try:
                    self.collection.delete(ids=ids_to_remove)
                    self.task_chain_collection.delete(ids=ids_to_remove)
                    print(f"Cleaned up {len(ids_to_remove)} old/unused feedbacks from ChromaDB")
                except Exception as e:
                    print(f"Error cleaning up feedbacks: {e}")
                    
        except Exception as e:
            print(f"Error in cleanup_old_feedbacks: {e}")
    
    def retrieve(self, query: str) -> str:
        """
        Retrieve relevant feedbacks based on semantic similarity to the query.
        
        Args:
            query: The user query to find similar feedbacks for
            
        Returns:
            Formatted string containing relevant feedbacks
        """
        if not query or not query.strip():
            return ""
        
        # Get embedding for query
        try:
            query_embedding = self._get_embedding(query)
        except Exception as e:
            print(f"Error getting embedding for query: {e}")
            # If embeddings fail, skip retrieval rather than falling back to files
            return ""
        
        # Query ChromaDB
        try:
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=self.top_k
            )
        except Exception as e:
            print(f"Error querying ChromaDB: {e}")
            # If ChromaDB fails, skip retrieval
            return ""
        
        # Format results
        feedback_str = ""
        if results["ids"] and len(results["ids"][0]) > 0:
            for i, feedback_id in enumerate(results["ids"][0]):
                # Get distances (lower is more similar, cosine distance)
                distance = results["distances"][0][i] if results["distances"] else 1.0
                similarity = 1.0 - distance  # Convert distance to similarity
                
                # Filter by similarity threshold
                if similarity < self.similarity_threshold:
                    continue
                
                # Get full feedback data from ChromaDB
                try:
                    # Get document (full JSON) and metadata from ChromaDB
                    db_results = self.collection.get(ids=[feedback_id])
                    if not db_results["ids"] or len(db_results["ids"]) == 0:
                        continue
                    
                    # Deserialize full JSON data
                    full_data_json = db_results["documents"][0] if db_results["documents"] else None
                    if not full_data_json:
                        continue
                    
                    data = json.loads(full_data_json)
                    metadata = db_results["metadatas"][0] if db_results["metadatas"] else {}
                    
                    # Double-check validity using timestamp from metadata
                    timestamp_str = metadata.get("timestamp", feedback_id)
                    try:
                        timestamp = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                        if not self._is_feedback_valid(data, timestamp):
                            continue
                    except Exception:
                        # If timestamp parsing fails, skip
                        continue
                    
                    # Update last_accessed timestamp
                    self._update_last_accessed(feedback_id)
                    
                    feedback_str += f"User Query: {data.get('user_query', '')}," \
                                    f" Report: {data.get('report', '')}," \
                                    f" Feedback: {data.get('feedback', '')}," \
                                    f" rating: {data.get('rating', '')}\n"
                except Exception as e:
                    print(f"Error loading feedback {feedback_id} from ChromaDB: {e}")
                    continue
        
        return feedback_str
    
    def retrieve_by_task_chain(self, task_chain: List[str]) -> List[Dict[str, Any]]:
        """
        Retrieve relevant feedbacks based on semantic similarity to the task chain.
        
        Args:
            task_chain: List of task names in order
            
        Returns:
            List of feedback dictionaries containing task_chain, user_query, rating, and feedback
        """
        if not task_chain:
            return []
        
        # Create query string from task chain
        task_chain_str = ", ".join(task_chain)
        
        # Get embedding for task chain
        try:
            query_embedding = self._get_embedding(task_chain_str)
        except Exception as e:
            print(f"Error getting embedding for task chain: {e}")
            return []
        
        # Query ChromaDB
        try:
            results = self.task_chain_collection.query(
                query_embeddings=[query_embedding],
                n_results=self.top_k
            )
        except Exception as e:
            print(f"Error querying ChromaDB for task chain: {e}")
            return []
        
        # Format results
        feedbacks = []
        if results["ids"] and len(results["ids"][0]) > 0:
            for i, feedback_id in enumerate(results["ids"][0]):
                # Get distances (lower is more similar, cosine distance)
                distance = results["distances"][0][i] if results["distances"] else 1.0
                similarity = 1.0 - distance  # Convert distance to similarity
                
                # Filter by similarity threshold
                if similarity < self.similarity_threshold:
                    continue
                
                # Get full feedback data from ChromaDB
                try:
                    # Get document (full JSON) and metadata from ChromaDB
                    db_results = self.task_chain_collection.get(ids=[feedback_id])
                    if not db_results["ids"] or len(db_results["ids"]) == 0:
                        continue
                    
                    # Deserialize full JSON data
                    full_data_json = db_results["documents"][0] if db_results["documents"] else None
                    if not full_data_json:
                        continue
                    
                    data = json.loads(full_data_json)
                    metadata = db_results["metadatas"][0] if db_results["metadatas"] else {}
                    
                    # Double-check validity using timestamp from metadata
                    timestamp_str = metadata.get("timestamp", feedback_id)
                    try:
                        timestamp = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                        if not self._is_feedback_valid(data, timestamp):
                            continue
                    except Exception:
                        # If timestamp parsing fails, skip
                        continue
                    
                    # Update last_accessed timestamp
                    self._update_last_accessed(feedback_id)
                    
                    # Include task chain, user query, rating, and feedback
                    feedbacks.append({
                        "task_chain": data.get("task_chain", []),
                        "user_query": data.get("user_query", ""),
                        "rating": data.get("rating", ""),
                        "feedback": data.get("feedback", ""),
                        "similarity": similarity
                    })
                except Exception as e:
                    print(f"Error loading feedback {feedback_id} from ChromaDB: {e}")
                    continue
        
        return feedbacks
    
    def store_feedback(self, feedback_id: str, data: Dict[str, Any]):
        """
        Store feedback data directly in ChromaDB.
        
        Args:
            feedback_id: Unique identifier for the feedback (timestamp string)
            data: Full feedback data dictionary
        """
        timestamp_str = feedback_id
        self._store_full_feedback(feedback_id, data, timestamp_str)
        # Run cleanup after storing
        self._cleanup_old_feedbacks()
    
    def update_feedback(self, feedback_id: str, data: Dict[str, Any]):
        """
        Update existing feedback data in ChromaDB.
        
        Args:
            feedback_id: Unique identifier for the feedback (timestamp string)
            data: Updated feedback data dictionary
        """
        # Get existing timestamp from metadata if available
        try:
            existing_results = self.collection.get(ids=[feedback_id])
            if existing_results.get("ids") and len(existing_results["ids"]) > 0:
                metadata = existing_results["metadatas"][0] if existing_results["metadatas"] else {}
                timestamp_str = metadata.get("timestamp", feedback_id)
            else:
                timestamp_str = feedback_id
        except Exception:
            timestamp_str = feedback_id
        
        # Store updated feedback
        self._store_full_feedback(feedback_id, data, timestamp_str)

