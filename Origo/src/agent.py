import os
from crewai import Agent, LLM
from crewai_tools import FileReadTool, MCPServerAdapter

from src.utils import load_config


class AgentFactory:
    """Factory class for creating agents from a configuration."""

    def __init__(self):
        self.system_agents_config = load_config("config/system_agents.yaml")
        self.synbio_agents_config = load_config("config/synbio_agents.yaml")

    def create_knowledge_router(self) -> Agent:
        """Create the knowledge template router agent (no vector knowledge base)."""
        agent_config = self.system_agents_config.get("knowledge_router")
        if not agent_config:
            raise ValueError("knowledge_router not found in config")
        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(
                temperature=0,
                model=agent_config["llm"],
                base_url=os.getenv("DEEPSEEK_API_BASE"),
                api_key=os.getenv("DEEPSEEK_API_KEY"),
            ),
            verbose=True,
        )

    def create_task_breakdown_specialist(self) -> Agent:
        """Create a task breakdown specialist agent.

        Raises:
            ValueError: If the task breakdown specialist agent is not found in the configuration.

        Returns:
            Agent: The created task breakdown specialist agent.
        """
        agent_config = self.system_agents_config.get("task_breakdown_specialist")

        if not agent_config:
            raise ValueError("task_breakdown_specialist not found in config")

        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            tools=[FileReadTool(file_path="config/synbio_tasks.yaml")],
            llm=LLM(temperature=0,
                    model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
        )

    def create_workflow_orchestrator(self) -> Agent:
        """Create a workflow orchestrator agent.

        Raises:
            ValueError: If the workflow orchestrator agent is not found in the configuration.

        Returns:
            Agent: The created workflow orchestrator agent.
        """
        agent_config = self.system_agents_config.get("workflow_orchestrator")

        if not agent_config:
            raise ValueError("workflow_orchestrator not found in config")

        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            tools=[FileReadTool()],
            llm=LLM(temperature=0,
                    model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
        )

    def create_synbio_agent(self, agent_name: str) -> Agent:
        """Create a synthetic biology agent.

        Returns:
            Agent: The created synthetic biology agent.
        """
        agent_config = self.synbio_agents_config.get(agent_name)

        if not agent_config:
            raise ValueError(f"Agent {agent_name} not found in config")

        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
            allow_code_execution=True
        )

    def create_report_writer(self) -> Agent:
        """Create a report writer agent."""
        agent_config = self.system_agents_config.get("report_writer")
        if not agent_config:
            raise ValueError("report_writer not found in config")
        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
            allow_delegation=False
        )

    def create_report_critic(self) -> Agent:
        """Create a report critic agent."""
        agent_config = self.system_agents_config.get("report_critic")
        if not agent_config:
            raise ValueError("report_critic not found in config")
        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
            allow_delegation=False
        )

    def create_reflection_analyst(self) -> Agent:
        """Create a reflection analyst agent."""
        agent_config = self.system_agents_config.get("reflection_analyst")
        if not agent_config:
            raise ValueError("reflection_analyst not found in config")
        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
            allow_delegation=False
        )

    def create_task_feedback_analyst(self) -> Agent:
        """Create a task feedback analyst agent."""
        agent_config = self.system_agents_config.get("task_feedback_analyst")
        if not agent_config:
            raise ValueError("task_feedback_analyst not found in config")
        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
            allow_delegation=False
        )

    def create_hallucination_checker(self) -> Agent:
        """Create a hallucination checker agent."""
        agent_config = self.system_agents_config.get("hallucination_checker")
        if not agent_config:
            raise ValueError("hallucination_checker not found in config")
        return Agent(
            role=agent_config["role"],
            goal=agent_config["goal"],
            backstory=agent_config["backstory"],
            llm=LLM(model=agent_config["llm"],
                    base_url=os.getenv("DEEPSEEK_API_BASE"),
                    api_key=os.getenv("DEEPSEEK_API_KEY")),
            verbose=True,
            allow_delegation=False
        )
