import os
from typing import List

from crewai import Agent, Task

from src.model import (
    TaskBreakdownModel,
    TaskAllocationModel,
    ReflectionModel,
    TaskFeedbackModel,
    HallucinationCheckModel,
    KnowledgeRoutingModel,
)
from src.utils import load_config
from src.mcp_tool import McpToolAllocator


class TaskFactory:
    """Factory class for creating tasks from a configuration."""

    def __init__(self):
        self.system_tasks_config = load_config("config/system_tasks.yaml")
        self.synbio_tasks_config = load_config("config/synbio_tasks.yaml")
        self.mcp_tool_allocator = McpToolAllocator()

    @staticmethod
    def _knowledge_template_catalog_text() -> str:
        kt = load_config("config/knowledge_templates.yaml")
        templates = kt.get("templates") or {}
        lines = ["TEMPLATE CATALOG (choose exactly one template_id):\n"]
        for tid in sorted(templates.keys()):
            meta = templates[tid] or {}
            summary = (meta.get("summary") or "").strip()
            if summary:
                summary = " ".join(summary.split())
            lines.append(f"- template_id `{tid}`: {summary}\n")
        return "".join(lines)

    def create_knowledge_routing_task(self, knowledge_router: Agent) -> Task:
        """Route user_query to a single knowledge template id."""
        task_config = self.system_tasks_config.get("route_knowledge_template")
        if not task_config:
            raise ValueError("route_knowledge_template not found in config")
        catalog = self._knowledge_template_catalog_text()
        description = task_config["description"].replace("{template_catalog}", catalog)
        return Task(
            description=description,
            expected_output=task_config["expected_output"],
            agent=knowledge_router,
            output_pydantic=KnowledgeRoutingModel,
        )

    def create_breakdown_tasks(self, task_breakdown_specialist: Agent) -> Task:
        """Create a breakdown tasks task.

        Args:
            task_breakdown_specialist (Agent): The agent to use for the task.

        Raises:
            ValueError: If the breakdown tasks task is not found in the configuration.

        Returns:
            Task: The created breakdown tasks task.
        """
        task_config = self.system_tasks_config.get("breakdown_tasks")

        if not task_config:
            raise ValueError("breakdown_tasks not found in config")

        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=task_breakdown_specialist,
            output_pydantic=TaskBreakdownModel,
        )

    def create_allocate_tasks(self, workflow_orchestrator: Agent) -> Task:
        """Create an allocate tasks task."""
        task_config = self.system_tasks_config.get("allocate_tasks")

        if not task_config:
            raise ValueError("allocate_tasks not found in config")

        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=workflow_orchestrator,
            output_pydantic=TaskAllocationModel
        )

    def create_synbio_task(self, task_name: str, synbio_agent: Agent, task_context: List[Task],
                           report_dir: str,  task_specific_feedback: str = "",
                           knowledge_template: str = "") -> Task:
        """Create a synthetic biology task.

        Args:
            task_name (str): The name of the task to create.
            synbio_agent (Agent): The agent to use for the task.
            task_context (List[Task]): List of previous tasks for context.
            report_dir (str): Directory to save the task report.
            execution_guidelines (str): General execution guidelines.
            task_specific_feedback (str): Task-specific feedback from previous runs.

        Returns:
            Task: The created synthetic biology task.
        """
        task_config = self.synbio_tasks_config.get(task_name)

        if not task_config:
            raise ValueError(f"Task {task_name} not found in config")

        extra = ""
        if (task_specific_feedback or "").strip():
            extra += f"\n\n## Task-Specific Feedback from Previous Runs\n{task_specific_feedback}"
        if (knowledge_template or "").strip():
            extra += (
                "\n\n---\nMATCHED KNOWLEDGE TEMPLATE (follow when relevant)\n"
                f"{knowledge_template}\n---\n"
            )
        return Task(
            description=task_config["description"] + extra,
            expected_output=task_config["expected_output"],
            agent=synbio_agent,
            markdown=True,
            tools=self.mcp_tool_allocator.get_tool(task_name),
            output_file=os.path.join(report_dir, f"{task_name}.md"),
            # output_file=f"{report_dir}/{task_name}.md",
            context=task_context
        )

    def create_generate_report_task(self, report_writer: Agent) -> Task:
        """Create a generate report task."""
        task_config = self.system_tasks_config.get("generate_report")
        if not task_config:
            raise ValueError("generate_report not found in config")
        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=report_writer,
        )

    def create_critique_report_task(self, report_critic: Agent) -> Task:
        """Create a critique report task."""
        task_config = self.system_tasks_config.get("critique_report")
        if not task_config:
            raise ValueError("critique_report not found in config")
        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=report_critic,
        )

    def create_reflection_feedback_task(self, reflection_analyst: Agent) -> Task:
        """Create a reflection feedback task."""
        task_config = self.system_tasks_config.get("generate_reflection")
        if not task_config:
            raise ValueError("generate_reflection not found in config")
        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=reflection_analyst,
            output_pydantic=ReflectionModel
        )
    
    def create_revise_task_chain_task(self, task_breakdown_specialist: Agent) -> Task:
        """Create a revise task chain task."""
        task_config = self.system_tasks_config.get("revise_task_chain")
        if not task_config:
            raise ValueError("revise_task_chain not found in config")
        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=task_breakdown_specialist,
            output_pydantic=TaskBreakdownModel
        )
    
    def create_analyze_task_feedback_task(self, task_feedback_analyst: Agent) -> Task:
        """Create an analyze task feedback task."""
        task_config = self.system_tasks_config.get("analyze_task_feedback")
        if not task_config:
            raise ValueError("analyze_task_feedback not found in config")
        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=task_feedback_analyst,
            output_pydantic=TaskFeedbackModel
        )

    def create_check_hallucination_task(self, hallucination_checker: Agent) -> Task:
        """Create a check hallucination task."""
        task_config = self.system_tasks_config.get("check_hallucination")
        if not task_config:
            raise ValueError("check_hallucination not found in config")
        return Task(
            description=task_config["description"],
            expected_output=task_config["expected_output"],
            agent=hallucination_checker,
            output_pydantic=HallucinationCheckModel
        )
