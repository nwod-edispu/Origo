import os
from typing import Callable, List, Dict

from crewai import Crew, LLM, Process
from loguru import logger

from src.agent import AgentFactory
from src.model import TaskAllocation
from src.task import TaskFactory


class CrewFactory:
    """Factory class for creating crews from a configuration."""

    def __init__(self):
        self.agent_factory = AgentFactory()
        self.task_factory = TaskFactory()

    def create_knowledge_routing_crew(self) -> Crew:
        """Classify user_query into one knowledge template id (no file load in crew)."""
        knowledge_router = self.agent_factory.create_knowledge_router()
        route_task = self.task_factory.create_knowledge_routing_task(knowledge_router)
        return Crew(
            agents=[knowledge_router],
            tasks=[route_task],
            process=Process.sequential,
            verbose=True,
        )

    def create_breakdown_tasks_crew(self) -> Crew:
        """Create a breakdown tasks crew.

        Returns:
            Crew: The created breakdown tasks crew.
        """
        task_breakdown_specialist = self.agent_factory.create_task_breakdown_specialist()
        breakdown_tasks = self.task_factory.create_breakdown_tasks(task_breakdown_specialist)

        return Crew(
            agents=[task_breakdown_specialist],
            tasks=[breakdown_tasks],
            process=Process.sequential,
            verbose=True
        )

    def create_task_allocation_crew(self) -> Crew:
        """Create a task allocation crew.

        Returns:
            Crew: The created task allocation crew.
        """
        workflow_orchestrator = self.agent_factory.create_workflow_orchestrator()
        allocate_tasks = self.task_factory.create_allocate_tasks(workflow_orchestrator)

        return Crew(
            agents=[workflow_orchestrator],
            tasks=[allocate_tasks],
            process=Process.sequential,
            verbose=True
        )

    def create_synbio_crew(self,
                           allocations: List[TaskAllocation],
                           report_dir,
                           hierarchical: bool = False,
                           memory: bool = False,
                           task_callback: Callable = None,
                           task_specific_feedback: Dict[str, str] = None,
                           knowledge_template: str = "") -> Crew:
        """Create a synthetic biology crew.

        Args:
            allocations: List of task allocations
            report_dir: Directory for task reports
            execution_guidelines: General execution guidelines
            hierarchical: Whether to use hierarchical process
            memory: Whether to enable memory
            task_callback: Optional callback for tasks
            task_specific_feedback: Dictionary mapping task names to their specific feedback
            knowledge_template: Full text of the matched domain template (injected into each synbio task)

        Returns:
            Crew: The created synthetic biology crew.
        """
        if task_specific_feedback is None:
            task_specific_feedback = {}
        
        agent_map, task_map = {}, {}
        task_context = []
        for allocation in allocations:
            agent_name = allocation.assigned_agent
            task_name = allocation.task_name

            if agent_name not in agent_map:
                agent_map[agent_name] = self.agent_factory.create_synbio_agent(agent_name)
            
            # Get task-specific feedback for this task
            task_feedback = task_specific_feedback.get(task_name, "")
            
            synbio_task = self.task_factory.create_synbio_task(
                task_name, agent_map[agent_name], task_context,
                report_dir,
                task_specific_feedback=task_feedback,
                knowledge_template=knowledge_template or "",
            )
            task_context.append(synbio_task)
            task_map[task_name] = synbio_task
            logger.info(f"Agent Name: {agent_name}, Task Name: {task_name}")

        if hierarchical:
            process = Process.hierarchical
            manager_llm = LLM(model="gpt-4o")
        else:
            process = Process.sequential
            manager_llm = None

        if memory:
            embedder = {
                "provider": "openai",
                "config": {
                    "model": "text-embedding-3-small",
                    "api_base": os.getenv("OPENAI_API_BASE"),
                    "api_key": os.getenv("OPENAI_API_KEY")
                }
            }
        else:
            embedder = None

        return Crew(
            agents=list(agent_map.values()),
            tasks=list(task_map.values()),
            process=process,
            manager_llm=manager_llm,
            task_callback=task_callback,
            memory=memory,
            embedder=embedder,
            verbose=True
        )

    def create_report_writing_crew(self) -> Crew:
        """Creates a crew that only writes the report."""
        report_writer = self.agent_factory.create_report_writer()

        generate_report_task = self.task_factory.create_generate_report_task(
            report_writer
        )

        return Crew(
            agents=[report_writer],
            tasks=[generate_report_task],
            process=Process.sequential,
            verbose=True
        )

    def create_report_critique_crew(self) -> Crew:
        """Creates a crew that only critiques the report."""
        report_critic = self.agent_factory.create_report_critic()

        critique_report_task = self.task_factory.create_critique_report_task(
            report_critic
        )

        return Crew(
            agents=[report_critic],
            tasks=[critique_report_task],
            process=Process.sequential,
            verbose=True)

    def create_reflection_crew(self) -> Crew:
        """Creates a crew that reflects on user feedback."""
        reflection_analyst = self.agent_factory.create_reflection_analyst()

        reflection_feedback_task = self.task_factory.create_reflection_feedback_task(
            reflection_analyst
        )

        return Crew(
            agents=[reflection_analyst],
            tasks=[reflection_feedback_task],
            process=Process.sequential,
            verbose=True)

    def create_revise_task_chain_crew(self) -> Crew:
        """Creates a crew that revises task chain based on feedback."""
        task_breakdown_specialist = self.agent_factory.create_task_breakdown_specialist()

        revise_task_chain_task = self.task_factory.create_revise_task_chain_task(
            task_breakdown_specialist
        )

        return Crew(
            agents=[task_breakdown_specialist],
            tasks=[revise_task_chain_task],
            process=Process.sequential,
            verbose=True)
    
    def create_task_feedback_analysis_crew(self) -> Crew:
        """Creates a crew that analyzes feedback for each task."""
        task_feedback_analyst = self.agent_factory.create_task_feedback_analyst()

        analyze_task_feedback_task = self.task_factory.create_analyze_task_feedback_task(
            task_feedback_analyst
        )

        return Crew(
            agents=[task_feedback_analyst],
            tasks=[analyze_task_feedback_task],
            process=Process.sequential,
            verbose=True)

    def create_hallucination_check_crew(self) -> Crew:
        """Creates a crew that checks the final report for potential hallucinations."""
        hallucination_checker = self.agent_factory.create_hallucination_checker()

        check_hallucination_task = self.task_factory.create_check_hallucination_task(
            hallucination_checker
        )

        return Crew(
            agents=[hallucination_checker],
            tasks=[check_hallucination_task],
            process=Process.sequential,
            verbose=True
        )
