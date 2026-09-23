import json
import shutil

from crewai_tools import MCPServerAdapter
from crewai_tools import DirectoryReadTool, FileReadTool, CSVSearchTool, EXASearchTool
from mcp import StdioServerParameters
import os
import yaml
from typing import Type
from crewai.tools import BaseTool
from pydantic import BaseModel, Field


class SimpleDirectoryReaderInput(BaseModel):
    """Input schema for SimpleDirectoryReader."""
    directory: str = Field(..., description="The directory path to read (absolute or relative path)")


class SimpleDirectoryReader(BaseTool):
    """Tool to read all files and subdirectories in a specified directory."""
    name: str = "Directory Reader"
    description: str = "Reads all files and subdirectories in a specified directory and returns the file paths. Useful for exploring directory structures and finding file you need."
    args_schema: Type[BaseModel] = SimpleDirectoryReaderInput

    def _run(self, directory: str = None) -> str:
        """
        Read all files in directory and subdirectories
        Args:
            directory (str): The directory path to read
        Returns:
            str: List of all file paths in the directory
        """
        target_dir = directory
        if not target_dir:
            return "Error: No directory specified"
        if not os.path.isdir(target_dir):
            return f"Error: Not a directory: {target_dir}"
        files = []
        for root, _, filenames in os.walk(target_dir):
            for filename in filenames:
                files.append(os.path.join(root, filename))
        return "\n".join(files) if files else "No files found"


def _default_node_bin() -> str:
    """Resolve Node for MCP stdio servers when NODE_BIN is unset."""
    path = shutil.which("node")
    return path if path else "node"


class McpToolAllocator:
    def __init__(self):
        # Set defaults for env vars used in mcp_servers.yaml
        os.environ.setdefault("NODE_BIN", _default_node_bin())

        # Load global settings (including EXA API key) from YAML config
        with open("config/global_setting.yaml") as f:
            self.global_config = yaml.safe_load(f)

        with open("config/tool_config.json") as f:
            self.tool_config = json.load(f)

        # Configure EXA API key from global settings
        exa_key = self.global_config.get("exa_key")
        if exa_key:
            os.environ["EXA_API_KEY"] = exa_key

        # Load MCP server configurations from dedicated config file
        self._load_mcp_servers()
        self._initialize_all_builtin_tools()

    def _load_mcp_servers(self):
        """Load MCP server configuration from YAML and build server definitions."""
        config_path = "config/mcp_servers.yaml"
        if not os.path.exists(config_path):
            raise FileNotFoundError(f"MCP server config file not found: {config_path}")

        with open(config_path, "r") as f:
            config = yaml.safe_load(f) or {}

        servers_cfg = config.get("mcp_servers", {})
        self.mcp_servers = {}

        for server_name, server_cfg in servers_cfg.items():
            server_type = server_cfg.get("type", "sse")

            if server_type == "stdio":
                command = os.path.expandvars(
                    server_cfg.get("command", os.environ.get("NODE_BIN", _default_node_bin()))
                )
                args = [os.path.expandvars(str(a)) for a in server_cfg.get("args", [])]
                env = server_cfg.get("env") or {}
                env = {k: os.path.expandvars(str(v)) for k, v in env.items()}
                params = StdioServerParameters(
                    command=command,
                    args=args,
                    env=env,
                )
            else:
                # SSE servers: use local_url or public_url based on config (env MCP_USE_LOCAL_URL overrides)
                use_local = os.getenv("MCP_USE_LOCAL_URL")
                if use_local is not None:
                    use_local = str(use_local).lower() in ("1", "true", "yes")
                else:
                    use_local = self.global_config.get("mcp_use_local_url", True)
                if "url" in server_cfg:
                    url = server_cfg["url"]
                elif use_local and "local_url" in server_cfg:
                    url = server_cfg["local_url"]
                elif "public_url" in server_cfg:
                    url = server_cfg["public_url"]
                else:
                    url = server_cfg.get("local_url") or server_cfg.get("public_url") or ""
                params = {
                    "url": os.path.expandvars(str(url)),
                    "transport": server_cfg.get("transport", "sse"),
                    "timeout": server_cfg.get("timeout", 60 * 120),
                }

            self.mcp_servers[server_name] = {
                "params": params,
                "server_adaptor": None,
            }

    def _docs_tool_directory(self) -> str:
        """Directory for DirectoryReadTool (WORKPATH from mcp config, written by SynbioFlow.gen_work_dir)."""
        cfg_path = self.global_config.get("mcp_config_path", "./mcp_config/config.yaml")
        cfg_path = os.path.abspath(cfg_path)
        if not os.path.isfile(cfg_path):
            return os.getcwd()
        with open(cfg_path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        workpath = data.get("WORKPATH")
        if workpath and isinstance(workpath, str):
            return os.path.abspath(os.path.expandvars(workpath.strip()))
        return os.getcwd()

    def _initialize_all_builtin_tools(self):
        docs_dir = self._docs_tool_directory()
        self.all_builtin_tools = {
            "file_read_tool": FileReadTool(),
            "csv_tool": CSVSearchTool(),
            "exa_search_tool": EXASearchTool(),
            "docs_tool": DirectoryReadTool(directory=docs_dir),
        }

    def get_tool(self, task_name: str):
        if task_name not in self.tool_config:
            return None

        mcp_config = self.tool_config[task_name]
        all_tools = []

        for server_name, tool_names in mcp_config.items():
            if server_name == "builtin_tools":
                tools = self.all_builtin_tools
            else:
                if server_name not in self.mcp_servers:
                    print(f"Server {server_name} not existed.")
                    continue
                elif self.mcp_servers[server_name]["server_adaptor"] is None:
                    self.mcp_servers[server_name]["server_adaptor"] = MCPServerAdapter(
                        self.mcp_servers[server_name]["params"])
                tools = self.mcp_servers[server_name]["server_adaptor"].tools

            for tool_name in tool_names:
                try:
                    tool = tools[tool_name]
                    all_tools.append(tool)
                except Exception as e:
                    print(f"Get {tool_name} in {server_name} error: {e}")

        return all_tools if all_tools else None

    def stop(self):
        for server_name, server_cfg in self.mcp_servers.items():
            if server_cfg["server_adaptor"]:
                print(f"Stopping SSE MCP server {server_name} connection (manual)...")
                server_cfg["server_adaptor"].stop()


if __name__ == "__main__":
    mta = McpToolAllocator()
    print(mta.get_tool("pathway_database_search"))