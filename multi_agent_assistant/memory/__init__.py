"""
Multi-Agent Personal Assistant - Memory Module

This module provides short-term and optional long-term memory capabilities:
- TaskContext: Short-term memory for current task
- VectorMemory: Optional long-term memory using embeddings
"""

from typing import Any, Dict, List, Optional
from datetime import datetime
import json


class TaskContext:
    """
    Short-term memory that stores context for the current task.
    Maintains conversation history, intermediate results, and shared state.
    """
    
    def __init__(self):
        self.task_id: str = ""
        self.user_request: str = ""
        self.steps: List[Dict[str, Any]] = []
        self.current_step: int = 0
        self.results: Dict[str, Any] = {}
        self.messages: List[Dict[str, str]] = []
        self.metadata: Dict[str, Any] = {}
        self.created_at: datetime = datetime.now()
        self.updated_at: datetime = datetime.now()
    
    def set_task(self, task_id: str, user_request: str):
        """Initialize a new task."""
        self.task_id = task_id
        self.user_request = user_request
        self.steps = []
        self.current_step = 0
        self.results = {}
        self.messages = []
        self.created_at = datetime.now()
        self.updated_at = datetime.now()
    
    def add_step(self, step: Dict[str, Any]):
        """Add a step to the task plan."""
        self.steps.append(step)
        self.updated_at = datetime.now()
    
    def get_current_step(self) -> Optional[Dict[str, Any]]:
        """Get the current step to execute."""
        if self.current_step < len(self.steps):
            return self.steps[self.current_step]
        return None
    
    def advance_step(self):
        """Move to the next step."""
        self.current_step += 1
        self.updated_at = datetime.now()
    
    def store_result(self, key: str, value: Any):
        """Store a result from an agent."""
        self.results[key] = value
        self.updated_at = datetime.now()
    
    def get_result(self, key: str) -> Any:
        """Retrieve a stored result."""
        return self.results.get(key)
    
    def add_message(self, role: str, content: str, agent: Optional[str] = None):
        """Add a message to the conversation history."""
        message = {
            "role": role,
            "content": content,
            "agent": agent,
            "timestamp": datetime.now().isoformat()
        }
        self.messages.append(message)
        self.updated_at = datetime.now()
    
    def get_messages(self, limit: Optional[int] = None) -> List[Dict[str, str]]:
        """Get conversation messages, optionally limited."""
        if limit:
            return self.messages[-limit:]
        return self.messages
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of the task context."""
        return {
            "task_id": self.task_id,
            "user_request": self.user_request,
            "total_steps": len(self.steps),
            "current_step": self.current_step,
            "results_keys": list(self.results.keys()),
            "message_count": len(self.messages),
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }
    
    def to_dict(self) -> Dict[str, Any]:
        """Serialize the context to a dictionary."""
        return {
            "task_id": self.task_id,
            "user_request": self.user_request,
            "steps": self.steps,
            "current_step": self.current_step,
            "results": self.results,
            "messages": self.messages,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat()
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'TaskContext':
        """Deserialize from a dictionary."""
        ctx = cls()
        ctx.task_id = data.get("task_id", "")
        ctx.user_request = data.get("user_request", "")
        ctx.steps = data.get("steps", [])
        ctx.current_step = data.get("current_step", 0)
        ctx.results = data.get("results", {})
        ctx.messages = data.get("messages", [])
        ctx.metadata = data.get("metadata", {})
        # Note: datetime fields would need proper parsing if needed
        return ctx


class VectorMemory:
    """
    Optional long-term memory using vector embeddings.
    Uses FAISS or Chroma for semantic search across past tasks.
    
    For simplicity, this implementation uses in-memory storage.
    In production, integrate with FAISS, Chroma, or Pinecone.
    """
    
    def __init__(self, persistence_path: Optional[str] = None):
        self.documents: List[Dict[str, Any]] = []
        self.embeddings_cache: Dict[str, List[float]] = {}
        self.persistence_path = persistence_path
    
    def add_document(self, text: str, metadata: Optional[Dict[str, Any]] = None):
        """
        Add a document to long-term memory.
        
        Args:
            text: The text content to store
            metadata: Optional metadata (source, task_id, etc.)
        """
        doc = {
            "id": len(self.documents),
            "text": text,
            "metadata": metadata or {},
            "created_at": datetime.now().isoformat()
        }
        self.documents.append(doc)
        
        # In production: compute and store embeddings here
        # embedding = self._compute_embedding(text)
        # self.embeddings_cache[str(doc["id"])] = embedding
    
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Search for relevant documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            
        Returns:
            List of relevant documents with scores
        """
        # Simple keyword-based search for demo
        # In production: use vector similarity search
        
        query_terms = query.lower().split()
        scored_docs = []
        
        for doc in self.documents:
            score = 0
            doc_text = doc["text"].lower()
            for term in query_terms:
                if term in doc_text:
                    score += 1
            
            if score > 0:
                scored_docs.append({
                    **doc,
                    "relevance_score": score
                })
        
        # Sort by relevance and return top_k
        scored_docs.sort(key=lambda x: x["relevance_score"], reverse=True)
        return scored_docs[:top_k]
    
    def get_all(self) -> List[Dict[str, Any]]:
        """Get all stored documents."""
        return self.documents
    
    def clear(self):
        """Clear all documents."""
        self.documents = []
        self.embeddings_cache = {}
    
    def save(self):
        """Persist memory to disk."""
        if self.persistence_path:
            with open(self.persistence_path, 'w') as f:
                json.dump(self.documents, f, indent=2)
    
    def load(self):
        """Load memory from disk."""
        if self.persistence_path and os.path.exists(self.persistence_path):
            with open(self.persistence_path, 'r') as f:
                self.documents = json.load(f)


# Simple in-memory store for active task contexts
class MemoryStore:
    """
    Central memory store that manages multiple task contexts
    and provides access to long-term memory.
    """
    
    def __init__(self, enable_long_term: bool = False, persistence_path: Optional[str] = None):
        self.active_contexts: Dict[str, TaskContext] = {}
        self.current_task_id: Optional[str] = None
        self.enable_long_term = enable_long_term
        self.long_term_memory = VectorMemory(persistence_path) if enable_long_term else None
    
    def create_context(self, task_id: str, user_request: str) -> TaskContext:
        """Create a new task context."""
        ctx = TaskContext()
        ctx.set_task(task_id, user_request)
        self.active_contexts[task_id] = ctx
        self.current_task_id = task_id
        return ctx
    
    def get_context(self, task_id: Optional[str] = None) -> Optional[TaskContext]:
        """Get a task context by ID or current task."""
        tid = task_id or self.current_task_id
        return self.active_contexts.get(tid)
    
    def get_current_context(self) -> Optional[TaskContext]:
        """Get the current active task context."""
        return self.get_context()
    
    def archive_context(self, task_id: str) -> bool:
        """Archive a completed task to long-term memory."""
        ctx = self.active_contexts.get(task_id)
        if not ctx:
            return False
        
        if self.long_term_memory:
            # Store summary in long-term memory
            summary = json.dumps(ctx.get_summary())
            self.long_term_memory.add_document(
                text=f"Task: {ctx.user_request}. Summary: {summary}",
                metadata={"task_id": task_id, "type": "completed_task"}
            )
        
        # Remove from active contexts
        del self.active_contexts[task_id]
        if self.current_task_id == task_id:
            self.current_task_id = None
        
        return True
    
    def search_long_term(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """Search long-term memory."""
        if not self.long_term_memory:
            return []
        return self.long_term_memory.search(query, top_k)


# Singleton instance
memory_store = MemoryStore(enable_long_term=False)
