import os
import zipfile
import io
from typing import List

import streamlit as st
from loguru import logger
from datetime import datetime
import json

from src.flow import SynbioFlow
from src.utils import load_config, filter_valid_synbio_tasks


class OrigoApp:
    """Main Streamlit application for Origo"""

    def __init__(self):
        # Set page config
        st.set_page_config(page_title="Origo", page_icon="🧬", layout="wide", initial_sidebar_state="expanded")

        # Set sidebar width
        logger.info(f"Instance: {self}")
        st.markdown("""
                <style>
                    [data-testid="stSidebar"] { width: 325px !important; }
                    /* Center the login container */
                    .login-container {
                        display: flex; justify-content: center; align-items: center;
                        text-align: center; margin-top: 100px;
                    }
                </style>
                """, unsafe_allow_html=True)

        # Load synbio task config
        self.synbio_tasks = load_config("config/synbio_tasks.yaml")
        self.synbio_agents = load_config("config/synbio_agents.yaml")
        self.tasks_to_render = [
            "reflection_feedback",
            "breakdown_tasks",
            "revise_task_chain",
            "allocate_tasks",
            "execute_tasks",
            "critique_report",
            "task_specific_feedback",
            "feedback",
            "download_files",
        ]
        self.task_to_rendering_function = {
            "reflection_feedback": self.render_reflection_feedback,
            "breakdown_tasks": self.render_task_breakdown,
            "allocate_tasks": self.render_task_allocation,
            "execute_tasks": self.render_task_execution,
            "critique_report": self.render_final_report,
            "task_specific_feedback": self.render_task_specific_feedback,
            "feedback": self.render_feedback_form,
            "download_files": self.render_download_files,
            "revise_task_chain": self.render_revise_task_chain,
        }

        logger.info(f"Loaded Synbio Tasks Successfully. Total Tasks: {len(self.synbio_tasks)}")

        # self.init_session_state()

        # Session defaults (must be set before rendering sidebar widgets)
        if "logged_in" not in st.session_state:
            st.session_state["logged_in"] = False
        if "username" not in st.session_state:
            st.session_state["username"] = ""
        if "is_processing" not in st.session_state:
            st.session_state["is_processing"] = False
        if "start_requested" not in st.session_state:
            st.session_state["start_requested"] = False
        if st.session_state.get("is_processing", False):
            st.session_state["history_selectbox"] = st.session_state.get(
                "history_selectbox_locked",
                "(New run)",
            )

        self.nothing_rendered = True
        self.render_sidebar()
        self.render_header()

    def get_username(self) -> str:
        return st.session_state.get("username", "") or ""


    def init_session_state(self):
        """
        Initialize session state for the application.
        Only reset session state in Clear Results.
        """
        st.session_state.is_running = False
        st.session_state.is_processing = False
        st.session_state["start_requested"] = False
        st.session_state["history_mode"] = False
        st.session_state["history_cleared_for"] = None
        st.session_state.user_query = ""
        for key in self.tasks_to_render:
            if key in st.session_state:
                del st.session_state[key]

    def on_history_selectbox_change(self):
        """
        Clear previous run render state when switching to history,
        so old task outputs won't be mixed into the history view.
        """
        chosen = st.session_state.get("history_selectbox", "(New run)")
        history_mode = bool(chosen and chosen != "(New run)")
        st.session_state["history_mode"] = history_mode

        # Always clear run-specific rendering state when the history selection changes.
        st.session_state["is_running"] = False
        st.session_state["is_processing"] = False
        st.session_state["start_requested"] = False
        st.session_state["user_query"] = ""
        for key in self.tasks_to_render:
            if key in st.session_state:
                del st.session_state[key]
        st.session_state["history_cleared_for"] = chosen if history_mode else None

    def get_history_records(self):
        """Load past runs from history/*.json (same format as flow.save history export)."""
        history_dir = os.path.join(os.getcwd(), "history")
        if not os.path.isdir(history_dir):
            return [], [], []

        feedback_files = [f for f in os.listdir(history_dir) if f.endswith(".json")]
        if not feedback_files:
            return [], [], []

        feedback_files.sort(reverse=True)
        records = []
        labels = []
        record_paths = []
        for fname in feedback_files:
            fpath = os.path.join(history_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                continue

            timestamp = fname[:-5]
            user = (data.get("user_name") or "").strip() or "unknown"
            rating = (data.get("rating") or "").strip()
            query = (data.get("user_query") or "").replace("\n", " ").strip()
            if len(query) > 80:
                query = query[:80] + "…"

            label_parts = [timestamp, f"User: {user}"]
            if rating:
                label_parts.append(f"Rating: {rating}")
            if query:
                label_parts.append(f"Query: {query}")

            labels.append(" | ".join(label_parts))
            records.append(data)
            record_paths.append(fpath)

        return labels, records, record_paths

    def render_history_section(self):
        labels, records, record_paths = self.get_history_records()
        if not records:
            return

        chosen = st.session_state.get("history_selectbox", "(New run)")
        if not chosen or chosen == "(New run)" or chosen not in labels:
            return

        st.markdown("# 📜 User Query")
        chosen_idx = labels.index(chosen)
        record = records[chosen_idx]

        st.write(record.get("user_query", ""))

        report = record.get("report", "")
        if report:
            if report.startswith("```markdown"):
                report = report[len("```markdown"):].lstrip()
            if report.endswith("```"):
                report = report[: -len("```")].rstrip()
            st.markdown(report)

        st.title("📦 Download the Results")
        folder_path = record.get("work_dir", "")
        if folder_path and os.path.isdir(folder_path):
            st.success(f"Results Directory: `{folder_path}`")
            total_files = sum(len(files) for _, _, files in os.walk(folder_path))
            st.info(f"Directory contains {total_files} files.")
            zip_buffer = self.create_zip_from_folder(folder_path)
            st.download_button(
                label="⬇️ Download ZIP",
                data=zip_buffer,
                file_name="directory_archive.zip",
                mime="application/zip",
            )
        else:
            st.error("Invalid directory path.")

        st.divider()
        st.subheader("📝 Additional Submission (optional)")
        extra_text = st.text_area(
            "Additional notes for this run:",
            value="",
            height=100,
            key=f"history_extra_text_{chosen_idx}",
        )
        extra_files = st.file_uploader(
            "Upload files (will be saved under record.work_dir):",
            type=None,
            accept_multiple_files=True,
            key=f"history_extra_files_{chosen_idx}",
        )
        submit_extra = st.button(
            "Submit to this historical record",
            key=f"history_extra_submit_{chosen_idx}",
        )
        if submit_extra:
            record_path = record_paths[chosen_idx]
            work_dir = record.get("work_dir") or ""
            if not work_dir:
                st.error("This history record does not contain `work_dir`.")
                return
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            submission_dir = os.path.join(work_dir, "followup_submissions", timestamp)
            os.makedirs(submission_dir, exist_ok=True)
            saved_paths = []
            if extra_files:
                for uploaded_file in extra_files:
                    save_path = os.path.join(submission_dir, uploaded_file.name)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.read())
                    saved_paths.append(save_path)
            if not extra_text.strip() and not saved_paths:
                st.warning("Please enter some text or upload at least one file.")
                return
            entry = {
                "timestamp": timestamp,
                "text": extra_text.strip(),
                "file_paths": saved_paths,
            }
            record.setdefault("followup_submissions", [])
            record["followup_submissions"].append(entry)
            with open(record_path, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=4)
            st.success("Submission saved to history record.")
            st.rerun()

    def create_zip_from_folder(self, folder_path):
        zip_buffer = io.BytesIO()

        with zipfile.ZipFile(zip_buffer, "w", zipfile.ZIP_DEFLATED) as zip_file:
            for root, dirs, files in os.walk(folder_path):
                for file in files:
                    file_path = os.path.join(root, file)
                    arcname = os.path.relpath(file_path, folder_path)

                    zip_file.write(file_path, arcname=arcname)

        zip_buffer.seek(0)
        return zip_buffer

    def render_download_files(self, folder_path):
        st.title("📦 Download the Results")

        if folder_path and os.path.isdir(folder_path):
            st.success(f"Results Directory: `{folder_path}`")

            total_files = sum([len(files) for r, d, files in os.walk(folder_path)])
            st.info(f"Directory contains {total_files} files.")
            zip_buffer = self.create_zip_from_folder(folder_path)
            st.download_button(
                label="⬇️ Download ZIP",
                data=zip_buffer,
                file_name="directory_archive.zip",
                mime="application/zip"
            )
        else:
            st.error("Invalid directory path.")

    def display_folder_structure(self, folder, level=0):
        for item in os.listdir(folder):
            item_path = os.path.join(folder, item)
            if os.path.isdir(item_path):
                st.markdown(f"{'  ' * level}📂 **{item}**")
                self.display_folder_structure(item_path, level + 1)
            else:
                st.markdown(f"{'  ' * level}📄 {item}")
                # with st.expander(f"Browse {item}"):
                #     self.preview_file(item_path)

    def render_sidebar(self):
        """Render sidebar for the application"""
        with st.sidebar:
            st.markdown('<h2 style="text-align: center;">🧬 Origo</h2>', unsafe_allow_html=True)

        with st.sidebar.container(height=320):
            st.markdown("#### 🔑 Configure OpenAI", unsafe_allow_html=True)

            openai_api_key = st.text_input(
                "API Key:",
                type="password",
                placeholder="sk-...",
                help="Your OpenAI API key."
            )

            openai_api_base = st.text_input(
                "API Base URL:",
                value="https://api.openai.com/v1",
                placeholder="https://api.openai.com/v1",
                help="Change this if using a custom endpoint or local LLM."
            )

            if st.button("Confirm Settings", type="primary", use_container_width=True):
                if openai_api_key:
                    os.environ["OPENAI_API_KEY"] = openai_api_key
                    os.environ["OPENAI_API_BASE"] = openai_api_base

                    st.session_state["openai_api_key"] = openai_api_key
                    st.session_state["openai_api_base"] = openai_api_base

                    st.success("Settings saved successfully!", icon="✅")
                else:
                    st.warning("Please enter an API Key.", icon="⚠️")

        with st.sidebar.container(height=200):
            st.markdown('#### 💡 About the App', unsafe_allow_html=True)
            st.markdown(
                ":violet-background[:violet[Origo]] is an AI-powered synthetic biology platform that helps you design and optimize metabolic pathways.")

        # History list in sidebar
        with st.sidebar.container(height=260):
            st.markdown("#### 📜 Run History")
            labels, _, _ = self.get_history_records()

            if not labels:
                st.info("No history yet. After you finish a run and submit feedback, past runs will appear here.")
            else:
                options = ["(New run)"] + labels

                current_value = st.session_state.get("history_selectbox", "(New run)")
                if current_value not in options:
                    current_value = "(New run)"

                # While executing a task, disable switching to history to avoid render conflicts.
                if st.session_state.get("is_processing", False):
                    st.caption("Running... history switching disabled.")
                    st.write(f"Current run: {current_value}")
                else:
                    st.selectbox(
                        "Select a past run:",
                        options=options,
                        index=options.index(current_value),
                        key="history_selectbox",
                        on_change=self.on_history_selectbox_change,
                    )

        # Add copyright
        st.sidebar.caption("© 2025 CataAI. All rights reserved.")

    def render_header(self):
        """Render header for the application"""
        st.markdown('<h1 style="text-align: center;">🧬 Origo</h1>', unsafe_allow_html=True)
        st.markdown(
            '<p style="text-align: center; font-size: 1.2rem; color: #666;">AI-Powered Synthetic Biology Platform</p>',
            unsafe_allow_html=True)

    def render_input_section(self):
        """Render input section for the application"""
        st.markdown('<h2>💭 Your Question</h2>', unsafe_allow_html=True)

        # Add user query input
        user_query = st.text_area(
            "Enter your synthetic biology question or problem:",
            placeholder="e.g., Help me design a metabolic pathway for synthesizing Paclitaxel.",
            height=100,
            help="Describe what you want to achieve in synthetic biology"
        )

        uploaded_files = st.file_uploader("Upload files", type=None, accept_multiple_files=True)
        if uploaded_files is not None:
            st.session_state["uploaded_files"] = uploaded_files

        # Add start button
        cols = st.columns([1, 2, 1])
        with cols[1]:  # Center the button
            start_button = st.button(
                "🚀 Launch Origo",
                type="primary",
                use_container_width=True,
                help="Click to solve your synthetic biology questions",
                key="start_button",
                on_click=self.on_start_button_click,
            )
        return user_query, start_button

    def on_start_button_click(self):
        """Lock history immediately when the run starts."""
        st.session_state.is_processing = True
        st.session_state["history_selectbox_locked"] = st.session_state.get(
            "history_selectbox",
            "(New run)"
        )
        st.session_state["start_requested"] = True

    def render_instructions(self):
        """Render instructions for the application"""
        st.markdown("""
        <div style="text-align: center; padding: 3rem; color: #666;">
            <h3>🎯 How to use Origo Agent</h3>
            <p>1. Enter your synthetic biology question or problem above</p>
            <p>2. Click "Launch Origo" to get AI-powered solutions</p>
            <p>3. View the running process and final results</p>
        </div>
        """, unsafe_allow_html=True)

    def get_history_records(self):
        """Load metadata and contents for historical runs from feedback JSON files."""
        feedback_dir = "history"

        if not os.path.isdir(feedback_dir):
            return [], [], []

        feedback_files = [
            f for f in os.listdir(feedback_dir) if f.endswith(".json")
        ]

        if not feedback_files:
            return [], [], []

        # Sort by timestamp in filename (newest first)
        feedback_files.sort(reverse=True)

        records = []
        labels = []
        record_paths = []
        # print(feedback_files)
        for fname in feedback_files:
            fpath = os.path.join(feedback_dir, fname)
            try:
                with open(fpath, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception as e:
                # print(e)
                continue

            timestamp = fname[:-5]  # strip "feedback_" and ".json"
            user = data.get("user_name", "unknown")
            rating = (data.get("rating") or "").strip()
            query = (data.get("user_query") or "").replace("\n", " ").strip()
            if len(query) > 80:
                query = query[:80] + "…"

            label_parts = [timestamp, f"User: {user}"]
            if rating:
                label_parts.append(f"Rating: {rating}")
            if query:
                label_parts.append(f"Query: {query}")

            labels.append(" | ".join(label_parts))
            records.append(data)
            record_paths.append(fpath)

        return labels, records, record_paths

    def render_history_section(self):
        """Render details of the currently selected historical run in the main area."""
        labels, records, record_paths = self.get_history_records()
        if not records:
            return

        chosen = st.session_state.get("history_selectbox", "(New run)")
        if not chosen or chosen == "(New run)":
            # Default: show nothing
            return

        if chosen not in labels:
            return

        st.markdown("# 📜 User Query")

        chosen_idx = labels.index(chosen)
        record = records[chosen_idx]
        record_path = record_paths[chosen_idx]

        # st.markdown("**User Query**")
        st.write(record.get("user_query", ""))

        # Clean markdown code fences around report, similar to render_final_report
        report = record.get("report", "")
        if report:
            if report.startswith("```markdown"):
                report = report[len("```markdown"):].lstrip()
            if report.endswith("```"):
                report = report[:-len("```")].rstrip()

            st.markdown(report)
        st.title("📦 Download the Results")

        folder_path = record.get("work_dir", "")
        if folder_path and os.path.isdir(folder_path):
            st.success(f"Results Directory: `{folder_path}`")

            total_files = sum([len(files) for r, d, files in os.walk(folder_path)])
            st.info(f"Directory contains {total_files} files.")
            zip_buffer = self.create_zip_from_folder(folder_path)
            st.download_button(
                label="⬇️ Download ZIP",
                data=zip_buffer,
                file_name="directory_archive.zip",
                mime="application/zip"
            )
        else:
            st.error("Invalid directory path.")

        # ---- Additional (late) submission area ----
        st.divider()
        st.subheader("📝 Additional Submission (optional)")

        extra_text = st.text_area(
            "Additional notes for this run:",
            value="",
            height=100,
            key=f"history_extra_text_{chosen_idx}",
        )
        extra_files = st.file_uploader(
            "Upload files (will be saved under record.work_dir):",
            type=None,
            accept_multiple_files=True,
            key=f"history_extra_files_{chosen_idx}",
        )

        submit_extra = st.button(
            "Submit to this historical record",
            key=f"history_extra_submit_{chosen_idx}",
        )

        if submit_extra:
            if not record_path:
                st.error("Cannot locate the history record JSON file.")
                return

            work_dir = record.get("work_dir") or ""
            if not work_dir:
                st.error("This history record does not contain `work_dir`.")
                return

            # Prepare local storage path.
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            submission_dir = os.path.join(work_dir, "followup_submissions", timestamp)
            os.makedirs(submission_dir, exist_ok=True)

            saved_paths = []
            if extra_files:
                for uploaded_file in extra_files:
                    save_path = os.path.join(submission_dir, uploaded_file.name)
                    with open(save_path, "wb") as f:
                        f.write(uploaded_file.read())
                    saved_paths.append(save_path)

            if not extra_text.strip() and not saved_paths:
                st.warning("Please enter some text or upload at least one file.")
                return

            entry = {
                "timestamp": timestamp,
                "text": extra_text.strip(),
                "file_paths": saved_paths,
            }
            record.setdefault("followup_submissions", [])
            record["followup_submissions"].append(entry)

            with open(record_path, "w", encoding="utf-8") as f:
                json.dump(record, f, ensure_ascii=False, indent=4)

            st.success("Submission saved to history record.")
            st.rerun()

    def render_task_breakdown(self, selected_tasks: list):
        """Render task breakdown for the application"""
        # Filter to valid tasks only (LLM may return wrong ids, casing, or literature_review)
        valid_tasks = filter_valid_synbio_tasks(
            selected_tasks, self.synbio_tasks, fallback_first=None
        )
        if not valid_tasks:
            st.warning("No valid tasks selected. Expected task names from config/synbio_tasks.yaml.")
            return
        task_descriptions = [
            self.synbio_tasks.get(task, {}).get("description", f"Unknown task: {task}")
            for task in valid_tasks
        ]
        task_display_names = [task.replace("_", " ").title() for task in valid_tasks]

        with st.container(border=True):
            st.markdown("##### 📝 Task Breakdown")
            tabs = st.tabs(task_display_names)
            for tab, desc in zip(tabs, task_descriptions):
                tab.markdown(f":blue-background[:blue[Description: ]]\n\n{desc}")

    def render_revise_task_chain(self, revised_tasks: list):
        """Render revised task chain based on feedback"""
        if not revised_tasks:
            return
        valid_tasks = filter_valid_synbio_tasks(
            revised_tasks, self.synbio_tasks, fallback_first=None
        )
        if not valid_tasks:
            st.warning("No valid tasks in revised chain. Expected task names from config/synbio_tasks.yaml.")
            return
        task_descriptions = [
            self.synbio_tasks.get(task, {}).get("description", f"Unknown task: {task}")
            for task in valid_tasks
        ]
        task_display_names = [task.replace("_", " ").title() for task in valid_tasks]

        with st.container(border=True):
            st.markdown("##### 🔄 Revised Task Chain (Based on Feedback)")
            st.info("The task chain has been revised based on similar past task chains and feedback.")
            tabs = st.tabs(task_display_names)
            for tab, desc in zip(tabs, task_descriptions):
                tab.markdown(f":blue-background[:blue[Description: ]]\n\n{desc}")

    def render_task_specific_feedback(self, task_feedback_dict: dict):
        """Render task-specific feedback guidance for each task."""
        if not task_feedback_dict:
            return
        tasks_with_feedback = {k: v for k, v in task_feedback_dict.items() if v and v.strip()}
        if not tasks_with_feedback:
            return
        task_display_names = [task.replace("_", " ").title() for task in tasks_with_feedback.keys()]
        with st.container(border=True):
            st.markdown("##### 📋 Task-Specific Guidance from Feedback")
            st.info("The following guidance has been extracted from previous runs to improve each task's execution.")
            tabs = st.tabs(task_display_names)
            for tab, (task_name, feedback) in zip(tabs, tasks_with_feedback.items()):
                with tab:
                    st.markdown("**Task:** " + task_name.replace("_", " ").title())
                    st.markdown("---")
                    st.markdown(feedback)

    def render_hallucination_check(self, hallucination_items: List):
        """Render the hallucination check table marking which parts may be hallucinated."""
        st.markdown('<h2 style="text-align: center;">Potential Hallucinations</h2>', unsafe_allow_html=True)
        with st.container(border=True):
            if not hallucination_items:
                st.info("No potential hallucinations identified. The report appears to be grounded in the source data.")
                return
            headers = "| **Section / Excerpt** | **Risk** | **Reason** |"
            separator = "|----------------------|----------|------------|"
            rows = []
            for item in hallucination_items:
                if isinstance(item, dict):
                    excerpt = item.get("section_or_excerpt", "")
                    risk = item.get("risk_level", "")
                    reason = item.get("reason", "")
                else:
                    excerpt = getattr(item, "section_or_excerpt", "")
                    risk = getattr(item, "risk_level", "")
                    reason = getattr(item, "reason", "")
                excerpt_esc = excerpt.replace("|", "\\|").replace("\n", " ")
                reason_esc = reason.replace("|", "\\|").replace("\n", " ")
                rows.append(f"| {excerpt_esc} | {risk} | {reason_esc} |")
            table_md = "\n".join([headers, separator] + rows)
            st.markdown(table_md)

    def render_task_allocation(self, allocations: List[any]):
        """Render the task allocation results, consistent with the task breakdown UI."""
        if not allocations:
            return

        tab_titles = [alloc.task_name.replace("_", " ").title() for alloc in allocations]

        with st.container(border=True):
            st.markdown("##### 🤖 Agent Task Allocation")
            tabs = st.tabs(tab_titles)

            for i, tab in enumerate(tabs):
                allocation = allocations[i]
                task_name = allocation.task_name
                agent_key = allocation.assigned_agent

                task_info = self.synbio_tasks.get(task_name, {})
                agent_info = self.synbio_agents.get(agent_key, {})

                agent_name_display = agent_key.replace('_', ' ').title()
                agent_goal = agent_info.get("goal", "Goal not specified.")
                task_description = task_info.get('description', 'No description available.')

                with tab:
                    st.markdown(f"**Assigned Agent:**")
                    st.success(f"👤 {agent_name_display}")

                    st.markdown(f"**Agent's Goal:**")
                    st.info(f"{agent_goal}")

                    st.markdown("---")

                    st.markdown(f":blue-background[:blue[Task Description: ]]\n\n{task_description}")

    def render_status(self, message: str):
        """Render a status update message."""
        st.info(message, icon="⏳")

    def render_task_execution(self, task_exec_result: (List[any], str)):
        """Render the task execution results, consistent with the task allocation UI."""
        allocations = task_exec_result[0]
        report_dir = task_exec_result[1]
        with st.container(border=True):
            st.markdown("##### 🚀 Task Execution")

            for allocation in allocations:
                task_name = allocation.task_name
                with open(os.path.join(report_dir, f"{task_name}.md"), "r") as f:
                    task_output = f.read()

                # Remove the markdown syntax from the task output
                if task_output.startswith("```markdown"):
                    task_output = task_output.split("```markdown")[1]
                if task_output.endswith("```"):
                    task_output = task_output[:-3]

                with st.expander(f"🔍 {task_name.replace('_', ' ').title()}"):
                    st.markdown(task_output)

    def render_final_report(self, critique: str):
        """Render the critical review of the report."""

        def remove_markdown_mark(data):
            """Helper function to clean markdown code fences from LLM output."""
            if data.startswith("```markdown"):
                data = data[len("```markdown"):].lstrip()
            if data.endswith("```"):
                data = data[:-len("```")].rstrip()
            return data

        st.markdown('<h2 style="text-align: center;">Report</h2>', unsafe_allow_html=True)

        critique = remove_markdown_mark(critique)

        with st.container(border=True):
            st.markdown(critique)

    def render_feedback_form(self, feedback_and_dir: (dict, str)):
        """Renders a form to collect user feedback after a run."""
        feedback = feedback_and_dir[0]
        st.markdown('<h2 style="text-align: center;">Feedback</h2>', unsafe_allow_html=True)
        with st.container(border=True):
            st.markdown("##### Was this result helpful?")

            with st.form(key='feedback_form'):
                rating = st.radio(
                    "Your rating:",
                    options=["👍 Good", "👎 Not Good"],
                    horizontal=True,
                )
                feedback_text = st.text_area(
                    "Please provide any additional feedback (optional):",
                    placeholder="What did you like or dislike? What could be improved?",
                )
                submit_button = st.form_submit_button("Submit Feedback")

                if submit_button:
                    feedback["rating"] = rating
                    feedback["feedback"] = feedback_text
                    feedback["user_name"] = st.session_state["username"]

                    feedback_id = st.session_state.get("feedback_id")
                    if not feedback_id:
                        feedback_id = datetime.now().strftime("%Y%m%d_%H%M%S")
                        logger.warning(f"No feedback_id in session state, created new one: {feedback_id}")

                    if "flow_instance" not in st.session_state:
                        logger.warning("Flow instance not available in session state")
                        st.error("Unable to save feedback. Please try again.")
                        return

                    flow = st.session_state["flow_instance"]
                    try:
                        if flow.feedback_retriever is not None:
                            flow.feedback_retriever.store_feedback(feedback_id, feedback)
                            logger.info(f"Stored feedback {feedback_id} in ChromaDB")
                        else:
                            logger.warning("Feedback retriever not available")
                            st.error("Feedback storage is unavailable. Please try again.")
                            return
                    except Exception as e:
                        logger.error(f"Error storing feedback in ChromaDB: {e}")
                        st.error(f"Failed to save feedback: {e}")
                        return

                    flow.state["feedback_id"] = feedback_id
                    with st.spinner("Analyzing your feedback..."):
                        try:
                            flow.analyze_task_feedback(None)
                        except Exception as e:
                            logger.error(f"Error analyzing task feedback: {e}")
                            st.error(f"Feedback saved, but analysis failed: {e}")
                            return

                    task_fb = flow.state.get("task_specific_feedback")
                    if task_fb:
                        st.session_state["task_specific_feedback"] = task_fb

                    st.session_state["feedback"] = (feedback, None)
                    st.success("Thank you for your feedback! Analysis complete.")
                    st.rerun()

    def render_reflection_feedback(self, reflection_data):
        """
        Render the reflection report from session_state.
        Handles both the structured dictionary/Pydantic model and legacy string formats.
        """
        with st.expander("🧠 Reflection Report (Learning from History)", expanded=True):
            # st.info("The system analyzed your past feedback to optimize this run.")

            exec_guides = getattr(reflection_data, 'execution_guidelines', [])
            report_guides = getattr(reflection_data, 'reporting_guidelines', [])

            if exec_guides:
                st.markdown("#### ⚙️ Execution Guidelines")
                st.markdown(f"{exec_guides}")

            if report_guides:
                if exec_guides:
                    st.divider()
                st.markdown("#### 📝 Reporting Guidelines")
                st.markdown(f"{report_guides}")

            if not exec_guides and not report_guides:
                st.write("No specific historical risks identified for this run.")

    def signal_rendering_task(self, task_name, task_data):
        if task_name not in self.tasks_to_render:
            raise ValueError(f"{task_name} not defined in rendering keys")
        self.nothing_rendered = False

        st.session_state[task_name] = task_data
        func_obj = self.task_to_rendering_function[task_name]
        func_obj.__call__(task_data)

        # `download_files` is the last render step; release the history lock after it finishes.
        if task_name == "download_files":
            st.session_state["is_processing"] = False

    def process_user_query(self):
        """Process the user query"""

        # Lock UI history switching for the whole execution duration.
        st.session_state.is_processing = True
        try:
            with st.spinner("🤖 Analyzing your question ..."):
                st.session_state.is_running = True
                
                # NOTE:
                # We intentionally do NOT use `flow.kickoff()` here because the
                # new crewai Flow runtime may execute steps in background
                # threads, which breaks direct Streamlit rendering.
                # Instead, we call each step method sequentially in this
                # Streamlit run and manually render after each step.
                flow = SynbioFlow(
                    st.session_state.user_query,
                    user_name=st.session_state.get("username", ""),
                )

                # Save uploads into this run's work_dir, then append file info to the query.
                uploaded_summary = self.save_uploaded_files(flow.work_dir)
                if uploaded_summary:
                    flow.state["user_query"] = (
                        flow.state.get("user_query", "") + "\n" + uploaded_summary
                    )

                # 0) Knowledge template routing (must run before reflection/breakdown when not using kickoff)
                route_result = flow.route_knowledge_template()
            

                # 1) Reflect on past feedback
                # reflection_result = flow.generate_reflection()
                # if hasattr(reflection_result, "pydantic"):
                #     self.signal_rendering_task(
                #         "reflection_feedback",
                #         reflection_result.pydantic,
                #     )

                # 2) Break down tasks
                breakdown_result = flow.breakdown_tasks()
                if hasattr(breakdown_result, "pydantic"):
                    self.signal_rendering_task(
                        "breakdown_tasks",
                        breakdown_result.pydantic.selected_tasks,
                    )

                # 3) Revise task chain (feedback-informed); Flow stores result in state
                # revise_result = flow.revise_task_chain(breakdown_result)
                # rev_for_ui = flow.state.get("revised_task_chain_result", revise_result)
                # if rev_for_ui is not None and hasattr(rev_for_ui, "pydantic"):
                #     revised_tasks = getattr(
                #         rev_for_ui.pydantic, "selected_tasks", None
                #     ) or []
                #     if revised_tasks:
                #         self.signal_rendering_task(
                #             "revise_task_chain", revised_tasks
                #         )

                # 4) Allocate tasks (input is revise step output)
                allocation_result = flow.allocate_tasks(breakdown_result)
                if hasattr(allocation_result, "pydantic"):
                    allocations = allocation_result.pydantic.allocations
                    self.signal_rendering_task("allocate_tasks", allocations)
                else:
                    allocations = []

                # 5) Execute tasks
                if allocations:
                    flow.execute_tasks(allocation_result)
                    self.signal_rendering_task(
                        "execute_tasks",
                        (allocations, flow.report_dir),
                    )

                # 6) Generate report
                report_result = flow.generate_report()

                # 7) Critique report
                critique_result = flow.critique_report(report_result)
                if hasattr(critique_result, "raw"):
                    self.signal_rendering_task(
                        "critique_report",
                        critique_result.raw,
                    )


                hallucination_result = flow.check_report_hallucination(
                    critique_result
                )

                # 9) Persist feedback stub in Chroma + expose form payload in state
                flow.save_run_prepare_feedback(hallucination_result)
                st.session_state["feedback_id"] = flow.state.get(
                    "feedback_id", ""
                )
                st.session_state["flow_instance"] = flow
                feedback_form = flow.state.get("feedback_form_data")
                if feedback_form:
                    self.signal_rendering_task(
                        "feedback", (feedback_form, None)
                    )

                # 10) Download bundle
                flow.show_intermediate_files()
                self.signal_rendering_task(
                    "download_files", flow.work_dir
                )

        except Exception as e:
            st.error(f"Error during task execution: {str(e)}", icon="❌")
            st.session_state["is_processing"] = False
        else:
            st.session_state["is_processing"] = False
            # Force a new run so sidebar can re-render `history_selectbox`
            # (it wasn't instantiated while `is_processing=True`).
            st.rerun()

    def save_uploaded_files(self, work_dir):
        results = ""
        if "uploaded_files" in st.session_state:
            for uploaded_file in st.session_state["uploaded_files"]:
                file_bytes = uploaded_file.read()

                save_path = os.path.join(work_dir, uploaded_file.name)
                with open(save_path, "wb") as f:
                    f.write(file_bytes)
                st.success(f"save: {save_path}")
                results += f"{uploaded_file.name} saved in local path {save_path}\n"

        return results

    def render_main_app(self):
        """Run the application"""
        chosen = st.session_state.get("history_selectbox", "(New run)")
        if st.session_state.get("is_processing", False):
            # Prevent switching to a history record while the current run is executing.
            chosen = "(New run)"

        history_mode = bool(chosen and chosen != "(New run)")
        st.session_state["history_mode"] = history_mode

        # If a history run is selected, hide the user query input area.
        if history_mode:
            # When entering history mode (or switching between history records),
            # clear old run render state to avoid mixing outputs.
            if st.session_state.get("history_cleared_for") != chosen:
                st.session_state["is_running"] = False
                st.session_state["is_processing"] = False
                st.session_state["start_requested"] = False
                st.session_state["user_query"] = ""
                for key in self.tasks_to_render:
                    if key in st.session_state:
                        del st.session_state[key]
                st.session_state["history_cleared_for"] = chosen
            self.render_history_section()
        else:
            # if not st.session_state.is_running:
            user_query, start_button = self.render_input_section()

            # Process the user query
            start_requested = st.session_state.get("start_requested", False) or start_button
            if start_requested and user_query.strip():
                st.session_state["start_requested"] = False
                st.session_state.user_query = user_query
                self.process_user_query()
            elif start_requested and not user_query.strip():
                st.session_state["start_requested"] = False
                st.session_state.is_processing = False
                st.warning("Please enter a valid question or problem.", icon="⚠️")

            # Render instructions
            if not st.session_state.get("is_running", True):
                self.render_instructions()

        # Render tasks
        # This code is only for case when the app is re-init.
        # The nothing_rendered state is to prevent double rendering
        # when the app is not re-init but the run function was called.
        # Do not put it in the __init__ due to rendering order.
        if self.nothing_rendered and not history_mode:
            for task_name in self.tasks_to_render:
                if task_name in st.session_state:
                    func_obj = self.task_to_rendering_function[task_name]
                    func_obj.__call__(st.session_state[task_name])
            self.nothing_rendered = False

        if st.session_state.get("is_running", False):
            cols = st.columns([1, 2, 1])
            with cols[1]:
                if st.button("🔄 Clear Results", use_container_width=True):
                    self.init_session_state()
                    st.rerun()

    def render_login(self):
        """Render a simple centered login interface"""
        col1, col2, col3 = st.columns([1, 2, 1])

        with col2:
            st.markdown("## 🧬 Origo Login")
            with st.container(border=True):
                username = st.text_input("Username", placeholder="Enter your username")

                if st.button("Login", type="primary", use_container_width=True):
                    if username.strip():
                        # Set session state
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = username
                        st.success(f"Welcome, {username}!")
                        st.rerun()  # Rerun to switch to the main interface immediately
                    else:
                        st.warning("Please enter a username.")

    def run(self):
        """Entry point: Controls the flow between Login and Main App"""
        if not st.session_state["logged_in"]:
            self.render_login()
        else:
            self.render_main_app()
