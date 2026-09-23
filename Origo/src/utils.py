import os
from typing import Any, Dict, List, Optional, Tuple

import yaml

# LLM sometimes returns these instead of the real synbio_tasks.yaml keys
SYNBIO_TASK_ALIASES: Dict[str, str] = {}


def canonical_synbio_task_name(task_name: str, synbio_tasks: Dict[str, Any]) -> Optional[str]:
    """Map model output to a key in synbio_tasks, or None if unknown."""
    if not task_name or not isinstance(task_name, str):
        return None
    t = task_name.strip()
    if t in synbio_tasks:
        return t
    alias = SYNBIO_TASK_ALIASES.get(t)
    if alias and alias in synbio_tasks:
        return alias
    lower_map = {k.lower(): k for k in synbio_tasks}
    tl = t.lower()
    if tl in lower_map:
        return lower_map[tl]
    return None


def filter_valid_synbio_tasks(
    selected: Optional[List[str]],
    synbio_tasks: Dict[str, Any],
    *,
    fallback_first: Optional[str] = None,
) -> List[str]:
    """Keep only names that exist in synbio_tasks; optional fallback when empty."""
    out: List[str] = []
    for name in selected or []:
        c = canonical_synbio_task_name(name, synbio_tasks)
        if c and c not in out:
            out.append(c)
    if not out and fallback_first and fallback_first in synbio_tasks:
        out = [fallback_first]
    return out


def _expand_env_vars(obj: Any) -> Any:
    """Recursively expand ${VAR} and $VAR in string values."""
    if isinstance(obj, dict):
        return {k: _expand_env_vars(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand_env_vars(v) for v in obj]
    if isinstance(obj, str):
        return os.path.expandvars(obj)
    return obj


def resolve_knowledge_template(
    template_id: str,
    *,
    base_dir: str = ".",
) -> Tuple[str, str]:
    """Map router output to canonical template id and loaded file text.

    Unknown ``template_id`` values fall back to ``default_template`` from
    ``config/knowledge_templates.yaml``. Missing files yield empty content.
    """
    cfg = load_config("config/knowledge_templates.yaml")
    templates: Dict[str, Any] = cfg.get("templates") or {}
    tid = (template_id or "").strip()
    if tid not in templates:
        lower_map = {str(k).lower(): k for k in templates}
        tl = tid.lower()
        if tl in lower_map:
            tid = lower_map[tl]
    if tid not in templates:
        fallback = cfg.get("default_template")
        tid = str(fallback) if fallback is not None else "none"
        if tid not in templates:
            tid = "none" if "none" in templates else next(iter(templates), "none")
    meta = templates.get(tid) or {}
    path = meta.get("path")
    if not path:
        return tid, ""
    full = path if os.path.isabs(path) else os.path.normpath(os.path.join(base_dir, path))
    if not os.path.isfile(full):
        return tid, ""
    with open(full, encoding="utf-8") as f:
        return tid, f.read()


def load_config(path: str) -> Dict[str, Any]:
    """Load a YAML configuration file.

    Args:
        path (str): The path to the YAML file.

    Returns:
        Dict[str, Any]: The loaded configuration.
    """
    with open(path, "r") as f:
        return yaml.safe_load(f)
