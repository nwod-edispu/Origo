import os
import sys
import yaml
import json
import shutil
from datetime import datetime
from crewai.flow.flow import Flow, start, listen
# from loguru import logger

from src.crew import CrewFactory
from src.utils import load_config, filter_valid_synbio_tasks, resolve_knowledge_template
from src.feedback_retriever import FeedbackRetriever
from src.task_feedback_store import TaskFeedbackStore

import logging


# logging.basicConfig(level=logging.INFO)

class SynbioFlow(Flow):
    def __init__(self, user_query: str, user_name: str = ""):
        super().__init__()
        self.global_setting = load_config("config/global_setting.yaml")
        self.synbio_tasks = load_config("config/synbio_tasks.yaml")

        self.work_dir = self.gen_work_dir(self.global_setting["output_files_dir"],
                                          self.global_setting["mcp_config_path"])
        rel_path = os.path.relpath(self.work_dir, self.global_setting["base_dir"])
        self.report_dir = os.path.join(rel_path, "reports")
        os.makedirs(self.report_dir)

        # After gen_work_dir updates mcp_config WORKPATH, so tools like docs_tool see the run directory.
        self.crew_factory = CrewFactory()

        # feedback_dir is only used for migration of existing JSON files to ChromaDB
        # New feedbacks are stored directly in ChromaDB, no JSON files created
        self.feedback_dir = "feedbacks"
        os.makedirs(self.feedback_dir, exist_ok=True)
        
        # Initialize feedback retriever
        try:
            self.feedback_retriever = FeedbackRetriever(
                feedback_dir=self.feedback_dir,
                max_days=self.global_setting.get("feedback_max_days", 30),
                top_k=self.global_setting.get("feedback_top_k", 5),
                similarity_threshold=self.global_setting.get("feedback_similarity_threshold", 0.7),
                max_feedbacks=self.global_setting.get("feedback_max_count", 10000),
                unused_days=self.global_setting.get("feedback_unused_days", 90),
                cleanup_on_init=self.global_setting.get("feedback_cleanup_on_init", True)
            )
        except Exception as e:
            print(f"Warning: Failed to initialize feedback retriever: {e}")
            print("Falling back to simple time-based retrieval.")
            self.feedback_retriever = None

        # Initialize per-task feedback knowledge base
        try:
            self.task_feedback_store = TaskFeedbackStore(
                feedback_dir=self.feedback_dir,
                top_k=self.global_setting.get("feedback_top_k", 5),
                similarity_threshold=self.global_setting.get("feedback_similarity_threshold", 0.7),
                max_feedbacks=self.global_setting.get("feedback_max_count", 10000),
                unused_days=self.global_setting.get("feedback_unused_days", 90),
                cleanup_on_init=self.global_setting.get("feedback_cleanup_on_init", True),
            )
        except Exception as e:
            print(f"Warning: Failed to initialize task feedback store: {e}")
            self.task_feedback_store = None

        self.state["user_query"] = user_query
        self.state["user_name"] = user_name

    def gen_work_dir(self, intermediate_files_dir, yml_file):
        now = datetime.now()
        formatted_timestamp = now.strftime("%Y-%m-%d_%H-%M-%S")
        work_dir = os.path.join(intermediate_files_dir, f"output_{formatted_timestamp}")
        os.makedirs(work_dir)

        with open(yml_file, 'r', encoding='utf-8') as f:
            data = yaml.safe_load(f)

        data['WORKPATH'] = work_dir

        with open(yml_file, 'w', encoding='utf-8') as f:
            yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
        return work_dir

    def select_feedback(self):
        """Retrieve relevant feedbacks using semantic similarity to the current user query."""
        if self.feedback_retriever is None:
            # Fallback to simple time-based retrieval
            return self._simple_select_feedback()
        
        user_query = self.state.get("user_query", "")
        return self.feedback_retriever.retrieve(user_query)
    
    def _simple_select_feedback(self):
        """Fallback method for simple time-based feedback selection."""
        feedback_str = ""
        for feedback_file in os.listdir(self.feedback_dir):
            if not feedback_file.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.feedback_dir, feedback_file), "r", encoding="utf-8") as f:
                    data = json.load(f)
                timestamp_str = feedback_file[9:-5].strip()
                t = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                now = datetime.now()
                delta = now - t

                seconds = delta.total_seconds()
                days = seconds / 86400
                if days > 1:
                    continue

                if "Not" in data.get("rating", "") and not data.get("feedback", ""):
                    continue
                feedback_str += f"User Query: {data['user_query']}," \
                              f" Report: {data['report']}," \
                              f" Feedback: {data['feedback']}," \
                              f" rating: {data['rating']}\n"
            except Exception as e:
                print(f"Error processing feedback file {feedback_file}: {e}")
                continue
        return feedback_str

    @start()
    def route_knowledge_template(self):
        """Classify the query into a knowledge domain and load the matching template file."""
        routing_crew = self.crew_factory.create_knowledge_routing_crew()
        result = routing_crew.kickoff(inputs={"user_query": self.state["user_query"]})
        raw_id = ""
        if result.pydantic is not None:
            raw_id = getattr(result.pydantic, "template_id", "") or ""
        base = self.global_setting.get("base_dir", ".")
        canonical_id, content = resolve_knowledge_template(raw_id, base_dir=base)
        self.state["knowledge_template_id"] = canonical_id
        self.state["knowledge_template"] = content
        return result

    # @listen("route_knowledge_template")
    # def generate_reflection(self):
    #     """Step 1: Reflect on past feedback to guide this run."""
    #     reflection_crew = self.crew_factory.create_reflection_crew()
    #     result = reflection_crew.kickoff(inputs={
    #         'user_query': self.state['user_query'],
    #         'past_feedback_list': self.select_feedback()
    #     })
    #
    #     self.state["reporting_guidelines"] = result.pydantic.reporting_guidelines
    #
    #     return result

    @listen('route_knowledge_template')
    def breakdown_tasks(self):
        """Break down the user query into a sequence of tasks."""
        # logging.info(f"{self.state['user_query']}")
        breakdown_tasks_crew = self.crew_factory.create_breakdown_tasks_crew()
        kt = self.state.get("knowledge_template") or ""
        result = breakdown_tasks_crew.kickoff(
            inputs={
                "user_query": self.state["user_query"],
                "knowledge_template": kt,
            }
        )

        valid_tasks = filter_valid_synbio_tasks(
            getattr(result.pydantic, "selected_tasks", None),
            self.synbio_tasks,
        )
        try:
            result.pydantic.selected_tasks = valid_tasks
        except Exception:
            pass

        self.state["breakdown_tasks_result"] = result

        return result

    # @listen('breakdown_tasks')
    # def revise_task_chain(self, breakdown_result):
    #     """Revise the task chain based on feedback from similar past task chains."""
    #     initial_task_chain = filter_valid_synbio_tasks(
    #         getattr(breakdown_result.pydantic, "selected_tasks", None),
    #         self.synbio_tasks,
    #     )
    #
    #     # Retrieve feedbacks based on task chain similarity
    #     task_chain_feedbacks = []
    #     if self.feedback_retriever is not None:
    #         try:
    #             task_chain_feedbacks = self.feedback_retriever.retrieve_by_task_chain(initial_task_chain)
    #         except Exception as e:
    #             print(f"Warning: Failed to retrieve task chain feedbacks: {e}")
    #     # Format feedbacks for the revision task
    #     feedback_str = ""
    #     if task_chain_feedbacks:
    #         for fb in task_chain_feedbacks:
    #             feedback_str += f"Task Chain: {', '.join(fb.get('task_chain', []))}\n"
    #             feedback_str += f"User Query: {fb.get('user_query', '')}\n"
    #             feedback_str += f"Rating: {fb.get('rating', '')}\n"
    #             feedback_str += f"Feedback: {fb.get('feedback', '')}\n\n"
    #     else:
    #         # No relevant feedback, skip revision
    #         self.state["revised_task_chain_result"] = breakdown_result
    #         return breakdown_result
    #
    #     # Revise task chain based on feedback
    #     revise_crew = self.crew_factory.create_revise_task_chain_crew()
    #     result = revise_crew.kickoff(inputs={
    #         'user_query': self.state['user_query'],
    #         'initial_task_chain': ', '.join(initial_task_chain),
    #         'task_chain_feedback': feedback_str,
    #         'knowledge_template': self.state.get('knowledge_template') or '',
    #     })
    #
    #     revised_valid = filter_valid_synbio_tasks(
    #         getattr(result.pydantic, "selected_tasks", None),
    #         self.synbio_tasks,
    #     )
    #     if not revised_valid:
    #         revised_valid = initial_task_chain
    #     try:
    #         result.pydantic.selected_tasks = revised_valid
    #     except Exception:
    #         pass
    #
    #     self.state["revised_task_chain_result"] = result
    #
    #     return result

    @listen('breakdown_tasks')
    def allocate_tasks(self, revised_result):
        """Allocate the revised tasks to the appropriate agents."""
        task_list = filter_valid_synbio_tasks(
            getattr(revised_result.pydantic, "selected_tasks", None),
            self.synbio_tasks,
        )
        allocation_crew = self.crew_factory.create_task_allocation_crew()

        result = allocation_crew.kickoff(inputs={'task_list': task_list})

        self.state["task_allocations_result"] = result

        return result

    @listen('allocate_tasks')
    def execute_tasks(self, allocation_result):
        """Execute the allocated tasks."""
        allocations = allocation_result.pydantic.allocations
        
        # Retrieve task-specific feedback from per-task knowledge bases
        task_specific_feedback = {}
        task_chain = []
        if "breakdown_tasks_result" in self.state:
            breakdown_result = self.state["breakdown_tasks_result"]
            if hasattr(breakdown_result, 'pydantic') and hasattr(breakdown_result.pydantic, 'selected_tasks'):
                task_chain = breakdown_result.pydantic.selected_tasks


        if self.task_feedback_store is not None and task_chain:
            try:
                for allocation in allocations:
                    task_name = allocation.task_name
                    feedback_summary = self.task_feedback_store.retrieve_for_task(
                        task_name=task_name,
                        task_chain=task_chain,
                        top_k=3,
                    )
                    if feedback_summary:
                        task_specific_feedback[task_name] = feedback_summary
            except Exception as e:
                print(f"Warning: Failed to retrieve task-specific feedback: {e}")

        try:
            synbio_crew = self.crew_factory.create_synbio_crew(
                allocations,
                self.report_dir,
                hierarchical=self.global_setting["hierarchical"],
                memory=self.global_setting["memory"],
                task_specific_feedback=task_specific_feedback,
                knowledge_template=self.state.get("knowledge_template") or "",
            )
            result = synbio_crew.kickoff(inputs={'user_query': self.state['user_query']})
        except Exception as e:
            print(f"An error occurred during manual SSE MCP integration: {e}")
            print("Ensure the SSE MCP server is running and accessible.")
            sys.exit(0)
        finally:
            self.crew_factory.task_factory.mcp_tool_allocator.stop()

        return result

    @listen("execute_tasks")
    def generate_report(self):
        """Generate a final report from the results and critique it."""
        results_dict = {}
        # Only read reports for tasks that were actually allocated, and skip missing files
        task_allocations = self.state["task_allocations_result"].pydantic.allocations
        for allocation in task_allocations:
            task_name = allocation.task_name
            short_rep = f"{task_name}.md"
            report_path = os.path.join(self.report_dir, short_rep)
            if not os.path.exists(report_path):
                print(f"Warning: Report file not found for task {task_name}: {report_path}")
                continue
            try:
                with open(report_path, "r", encoding="utf-8") as f:
                    content = f.read()
                results_dict[short_rep] = content
            except Exception as e:
                print(f"Warning: Failed to read report for task {task_name}: {e}")

        self.state["output_reports"] = results_dict
        reporting_crew = self.crew_factory.create_report_writing_crew()

        selected_tasks = {}
        for allocation in task_allocations:
            task_name = allocation.task_name
            task_description = self.synbio_tasks[task_name]
            task_description.pop("expected_output")
            selected_tasks[task_name] = task_description
        self.state["selected_task_description"] = selected_tasks

        temp_report = reporting_crew.kickoff(
            {"execution_results": results_dict, 'user_query': self.state['user_query'],
             'task_descriptions': selected_tasks})

        self.state["draft_report"] = temp_report
        return temp_report

    @listen('generate_report')
    def critique_report(self, report_result):
        """Critique the generated draft report."""
        draft_report = report_result.raw
        critique_crew = self.crew_factory.create_report_critique_crew()

        critique_result = critique_crew.kickoff(inputs={
            "user_query": self.state["user_query"],
            "task_descriptions": self.state["selected_task_description"],
            "execution_results": self.state["output_reports"],
            "draft_report": draft_report
        })

        self.state["final_critique"] = critique_result

        # Save final report to disk
        final_report_path = os.path.join(self.work_dir, "final_report.md")
        try:
            with open(final_report_path, "w", encoding="utf-8") as f:
                f.write(critique_result.raw)
            print(f"Final report saved to: {final_report_path}")
        except Exception as e:
            print(f"Warning: Failed to save final report to disk: {e}")

        history_dir = os.path.join(self.global_setting.get("base_dir", "."), "history")
        os.makedirs(history_dir, exist_ok=True)
        history_path = os.path.join(
            history_dir, f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        )
        try:
            user_name = (self.state.get("user_name") or "").strip()
            with open(history_path, "w", encoding="utf-8") as hf:
                json.dump(
                    {
                        "user_query": self.state["user_query"],
                        "report": critique_result.raw,
                        "work_dir": self.work_dir,
                        "user_name": user_name,
                    },
                    hf,
                    ensure_ascii=False,
                    indent=4,
                )
        except Exception as e:
            print(f"Warning: Failed to save run history: {e}")

        return critique_result

    @listen('critique_report')
    def check_report_hallucination(self, critique_result):
        """Run hallucination check on the final report."""
        final_report = critique_result.raw
        hallucination_crew = self.crew_factory.create_hallucination_check_crew()

        result = hallucination_crew.kickoff(inputs={
            "user_query": self.state["user_query"],
            "task_descriptions": self.state["selected_task_description"],
            "execution_results": self.state["output_reports"],
            "final_report": final_report
        })

        hallucination_items = (
            getattr(result.pydantic, "hallucination_items", [])
            if result.pydantic
            else []
        )
        self.state["hallucination_check_result"] = hallucination_items

        return result


    @listen('check_report_hallucination')
    def save_run_prepare_feedback(self, hallucination_result=None):
        # Extract task chain from breakdown_tasks_result
        task_chain = []
        if "breakdown_tasks_result" in self.state:
            breakdown_result = self.state["breakdown_tasks_result"]
            if hasattr(breakdown_result, 'pydantic') and hasattr(breakdown_result.pydantic, 'selected_tasks'):
                task_chain = breakdown_result.pydantic.selected_tasks
        
        # Extract task report paths
        task_report_paths = {}
        if "task_allocations_result" in self.state:
            task_allocations = self.state["task_allocations_result"].pydantic.allocations
            for allocation in task_allocations:
                task_name = allocation.task_name
                # Store relative path from base_dir
                rel_report_path = os.path.join(self.report_dir, f"{task_name}.md")
                task_report_paths[task_name] = rel_report_path
        
        # Get the final critique report text from state
        critique_obj = self.state.get("final_critique")
        critique_report_text = getattr(critique_obj, "raw", "") if critique_obj is not None else ""

        # Create structured feedback data
        data = {
            "user_query": self.state["user_query"],
            "task_chain": task_chain,
            "selected_task_description": self.state["selected_task_description"],
            "task_report_paths": task_report_paths,
            "report": critique_report_text
        }
        
        # Generate feedback ID (timestamp); persisted to ChromaDB when the user submits the form.
        feedback_id = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.state["feedback_id"] = feedback_id
        # UI reads this to render the feedback form (no Streamlit from Flow)
        self.state["feedback_form_data"] = data

    @listen('save_run_prepare_feedback')
    def analyze_task_feedback(self, save_result=None):
        """Analyze user-submitted feedback and generate task-specific feedback summaries.

        Called from the UI after the user submits the feedback form. Requires user
        rating or free-text feedback; historical feedback is only used as extra context.
        """
        try:
            # Get task information
            task_chain = []
            if "breakdown_tasks_result" in self.state:
                breakdown_result = self.state["breakdown_tasks_result"]
                if hasattr(breakdown_result, 'pydantic') and hasattr(breakdown_result.pydantic, 'selected_tasks'):
                    task_chain = breakdown_result.pydantic.selected_tasks

            task_descriptions = self.state.get("selected_task_description", {})

            # Build task report paths (relative paths for JSON storage)
            task_report_paths = {}
            if "task_allocations_result" in self.state:
                task_allocations = self.state["task_allocations_result"].pydantic.allocations
                for allocation in task_allocations:
                    task_name = allocation.task_name
                    # Store relative path for JSON
                    task_report_paths[task_name] = os.path.join(self.report_dir, f"{task_name}.md")

            # Get the final critique report text from state
            critique_obj = self.state.get("final_critique")
            critique_report_text = getattr(critique_obj, "raw", "") if critique_obj is not None else ""

            # Get user feedback if available (from ChromaDB)
            user_feedback = ""
            feedback_id = self.state.get("feedback_id")
            if feedback_id and self.feedback_retriever is not None:
                try:
                    # Get feedback data from ChromaDB
                    db_results = self.feedback_retriever.collection.get(ids=[feedback_id])
                    if db_results.get("ids") and len(db_results["ids"]) > 0:
                        full_data_json = db_results["documents"][0] if db_results["documents"] else None
                        if full_data_json:
                            feedback_data = json.loads(full_data_json)
                            # Check if user has submitted feedback
                            if "rating" in feedback_data and "feedback" in feedback_data:
                                rating = feedback_data.get("rating", "")
                                feedback_text = feedback_data.get("feedback", "")
                                if rating or feedback_text:
                                    user_feedback = f"Rating: {rating}\nFeedback: {feedback_text}"
                except Exception as e:
                    print(f"Warning: Failed to read user feedback from ChromaDB: {e}")

            # Retrieve relevant historical feedback
            historical_feedback = ""
            if self.feedback_retriever is not None and task_chain:
                try:
                    task_chain_feedbacks = self.feedback_retriever.retrieve_by_task_chain(task_chain)
                    if task_chain_feedbacks:
                        for fb in task_chain_feedbacks:
                            historical_feedback += f"Task Chain: {', '.join(fb.get('task_chain', []))}\n"
                            historical_feedback += f"User Query: {fb.get('user_query', '')}\n"
                            historical_feedback += f"Rating: {fb.get('rating', '')}\n"
                            historical_feedback += f"Feedback: {fb.get('feedback', '')}\n\n"
                except Exception as e:
                    print(f"Warning: Failed to retrieve historical feedback: {e}")

            if not user_feedback:
                print("Skipping task feedback analysis: no user feedback submitted yet")
                return None

            # Analyze task feedback
            feedback_analysis_crew = self.crew_factory.create_task_feedback_analysis_crew()
            feedback_result = feedback_analysis_crew.kickoff(inputs={
                'task_chain': ', '.join(task_chain),
                'task_descriptions': str(task_descriptions),
                'task_report_paths': str(task_report_paths),
                'critic_report': critique_report_text,
                'user_feedback': user_feedback,
                'historical_feedback': historical_feedback
            })

            task_feedback_dict = {
                item.key: item.value
                for item in feedback_result.pydantic.task_feedback
            }
            self.state["task_specific_feedback"] = task_feedback_dict

            # Store task feedback summaries to per-task knowledge bases
            if self.task_feedback_store is not None and feedback_id and task_chain:
                try:
                    user_query = self.state.get("user_query", "")
                    self.task_feedback_store.store_task_feedbacks(
                        feedback_id=feedback_id,
                        task_chain=task_chain,
                        user_query=user_query,
                        task_feedback_dict=task_feedback_dict,
                    )
                except Exception as e:
                    print(f"Warning: Failed to store task feedbacks to knowledge base: {e}")

            # Append feedback to each task's report file
            for task_name, feedback_summary in task_feedback_dict.items():
                if feedback_summary:
                    # Build absolute path to report file
                    report_path = os.path.join(self.report_dir, f"{task_name}.md")
                    if os.path.exists(report_path):
                        try:
                            with open(report_path, "a", encoding="utf-8") as f:
                                f.write("\n\n## 📝 Feedback from Previous Runs\n\n")
                                f.write(feedback_summary)
                        except Exception as e:
                            print(f"Warning: Failed to append feedback to {report_path}: {e}")

            return feedback_result
        except Exception as e:
            print(f"Error in analyze_task_feedback: {e}")
            import traceback
            traceback.print_exc()
            return None

    @listen('save_run_prepare_feedback')
    def show_intermediate_files(self):
        self.state["work_dir"] = self.work_dir
