"""
Prompt Loader Module

Loads prompts from config/prompts.yaml with profile support.
Allows switching between different prompt profiles (e.g., tags vs documents).

Usage:
    # In config/prompts.yaml, set: active_profile: "tags" or "documents"
    # Or set environment variable: PROMPT_PROFILE=documents
    
    from hyper_swap_station.prompt_loader import get_extraction_prompt
    prompt = get_extraction_prompt()
"""

import logging
import os
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# Default prompts (fallback if YAML not found)
DEFAULT_PROMPTS = {
    "extraction": """Extract descriptive tags from the text below that are relevant to the given context.
Return ONLY a JSON array of tag strings, nothing else.

Context: {bridge}

Text: {chunk_content}

Output format: ["tag 1", "tag 2", ...]

JSON array:""",
    "similarity_vote": """You are identifying duplicate tags in a list.

Below is a numbered list of tags. Find pairs of tags that mean the same thing or are redundant.

For each pair of duplicates, output in this exact format:
DUPLICATE: [index1], [index2]

Only report tags that are truly equivalent or redundant.
If there are no duplicates, respond with "NO DUPLICATES FOUND".

Tags to analyze:
{items_list}

Duplicate pairs:""",
    "priority_vote": """You are selecting relevant tags for a topic.

Topic: {bridge}

Below is a numbered list of tags. Select ALL tags that are relevant to the topic above.

Output ONLY the indices of relevant tags as a JSON array of numbers.
Example: [0, 3, 5, 7]

If no tags are relevant, output: []

Tags to evaluate:
{items_list}

Relevant tag indices (JSON array):""",
}


class PromptLoader:
    """Load and manage prompts from YAML configuration with profile support."""

    def __init__(self, config_path: Optional[Path] = None):
        """
        Initialize the prompt loader.

        Args:
            config_path: Path to prompts.yaml. If None, searches common locations.
        """
        self._prompts = DEFAULT_PROMPTS.copy()
        self._config_path = config_path
        self._loaded = False
        self._active_profile: Optional[str] = None

        if config_path:
            self.load(config_path)
        else:
            self._try_auto_load()

    def _try_auto_load(self) -> bool:
        """Try to auto-load from common locations."""
        search_paths = [
            Path("config/prompts.yaml"),
            Path("../config/prompts.yaml"),
            Path(__file__).parent.parent.parent / "config" / "prompts.yaml",
        ]

        for path in search_paths:
            if path.exists():
                return self.load(path)

        logger.debug("No prompts.yaml found, using defaults")
        return False

    def load(self, config_path: Path) -> bool:
        """
        Load prompts from a YAML file.

        Args:
            config_path: Path to the YAML file

        Returns:
            True if loaded successfully
        """
        try:
            config_path = Path(config_path)
            if not config_path.exists():
                logger.warning(f"Prompts config not found: {config_path}")
                return False

            with open(config_path, "r") as f:
                data = yaml.safe_load(f)

            if not isinstance(data, dict):
                logger.warning(f"Invalid prompts config format: {config_path}")
                return False

            # Check for profile system
            profile = os.environ.get("PROMPT_PROFILE") or data.get("active_profile")
            profiles = data.get("profiles", {})

            if profile and profile in profiles:
                # Load from profile
                profile_data = profiles[profile]
                self._active_profile = profile
                logger.info(f"Loading prompt profile: {profile}")

                for key in ["extraction", "similarity_vote", "priority_vote"]:
                    if key in profile_data and isinstance(profile_data[key], str):
                        self._prompts[key] = profile_data[key].strip()
            else:
                # Load from top-level (legacy format)
                self._active_profile = None
                for key in ["extraction", "similarity_vote", "priority_vote"]:
                    if key in data and isinstance(data[key], str):
                        self._prompts[key] = data[key].strip()

            self._config_path = config_path
            self._loaded = True
            logger.info(
                f"Loaded prompts from {config_path}"
                + (f" (profile: {profile})" if self._active_profile else "")
            )
            return True

        except Exception as e:
            logger.error(f"Failed to load prompts from {config_path}: {e}")
            return False

    def reload(self) -> bool:
        """Reload prompts from the current config path."""
        if self._config_path:
            return self.load(self._config_path)
        return self._try_auto_load()

    def set_profile(self, profile: str) -> bool:
        """
        Switch to a different profile.

        Args:
            profile: Profile name (e.g., "tags", "documents")

        Returns:
            True if profile was loaded successfully
        """
        os.environ["PROMPT_PROFILE"] = profile
        return self.reload()

    @property
    def active_profile(self) -> Optional[str]:
        """Get the currently active profile name."""
        return self._active_profile

    @property
    def extraction(self) -> str:
        """Get the extraction prompt template."""
        return self._prompts["extraction"]

    @property
    def similarity_vote(self) -> str:
        """Get the similarity vote prompt template."""
        return self._prompts["similarity_vote"]

    @property
    def priority_vote(self) -> str:
        """Get the priority vote prompt template."""
        return self._prompts["priority_vote"]

    def get(self, name: str) -> Optional[str]:
        """Get a prompt by name."""
        return self._prompts.get(name)

    @property
    def is_loaded(self) -> bool:
        """Check if prompts were loaded from file."""
        return self._loaded

    @property
    def config_path(self) -> Optional[Path]:
        """Get the current config path."""
        return self._config_path


# Global singleton instance
_prompt_loader: Optional[PromptLoader] = None


def get_prompt_loader() -> PromptLoader:
    """Get the global prompt loader instance."""
    global _prompt_loader
    if _prompt_loader is None:
        _prompt_loader = PromptLoader()
    return _prompt_loader


def reload_prompts() -> bool:
    """Reload prompts from config file."""
    return get_prompt_loader().reload()


def set_prompt_profile(profile: str) -> bool:
    """
    Switch to a different prompt profile.

    Args:
        profile: Profile name (e.g., "tags", "documents")

    Returns:
        True if profile was loaded successfully
    """
    return get_prompt_loader().set_profile(profile)


def get_active_profile() -> Optional[str]:
    """Get the currently active profile name."""
    return get_prompt_loader().active_profile


def get_extraction_prompt() -> str:
    """Get the extraction prompt template."""
    return get_prompt_loader().extraction


def get_similarity_vote_prompt() -> str:
    """Get the similarity vote prompt template."""
    return get_prompt_loader().similarity_vote


def get_priority_vote_prompt() -> str:
    """Get the priority vote prompt template."""
    return get_prompt_loader().priority_vote
