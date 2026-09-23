from typing import List

from pydantic import BaseModel


class KnowledgeRoutingModel(BaseModel):
    """Output of the knowledge template router (classifies user_query into one template_id)."""

    template_id: str
    rationale: str = ""


class TaskBreakdownModel(BaseModel):    
    selected_tasks: List[str]  # List of task names selected from the task pool, in the order they should be executed


class TaskAllocation(BaseModel):
    task_name: str
    assigned_agent: str


class TaskAllocationModel(BaseModel):
    allocations: List[TaskAllocation]


class ReflectionModel(BaseModel):
    execution_guidelines: str
    reporting_guidelines: str


class FeedbackItem(BaseModel):
    key: str
    value: str


class TaskFeedbackModel(BaseModel):
    task_feedback: List[FeedbackItem]


class HallucinationItem(BaseModel):
    section_or_excerpt: str  # Short excerpt or section name
    risk_level: str  # "Low" | "Medium" | "High"
    reason: str  # Why it may be hallucinated


class HallucinationCheckModel(BaseModel):
    hallucination_items: List[HallucinationItem]
