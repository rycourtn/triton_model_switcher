"""
Priority Vote System Module

Multi-model voting system for relevance filtering.
Each model votes on whether items are relevant to the Bridge context.
Items meeting the vote threshold are included in the final list.

Requirements: 4.1 - Present deduplicated list to configured ranking models
Requirements: 4.2 - Prompt each model to vote on item relevance
Requirements: 4.3 - Return list of items meeting vote threshold
Requirements: 4.4 - Configurable vote threshold (default 3)
Requirements: 4.5 - Return deduplicated list with error indicator on failure
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, Awaitable

from .similarity_vote import DeduplicatedList, MasterListItem

logger = logging.getLogger(__name__)


@dataclass
class RankedItem:
    """
    A single item with voting information.
    
    Attributes:
        content: The item text content
        rank: Position in the ranked list (1-based, by vote count)
        relevance_score: Normalized vote score (votes / total_models)
        original_index: Index in the deduplicated list
        source_model: Model that originally extracted this item
        source_chunk: Chunk index this item was extracted from
        vote_count: Number of models that voted for this item
        voted_by: List of model names that voted for this item
    """
    content: str
    rank: int
    relevance_score: float
    original_index: int
    source_model: str
    source_chunk: int
    vote_count: int = 0
    voted_by: list[str] = field(default_factory=list)


@dataclass
class RankedList:
    """
    Result of the priority voting process.
    
    Attributes:
        items: List of items that met vote threshold, sorted by votes
        bridge: The Bridge context used for voting
        requested_top_n: The N value requested (may be ignored if fewer items meet threshold)
        ranking_models: Models used for voting
        vote_threshold: Minimum votes required
        ranking_time_s: Time taken for voting
        error: Error message if voting failed
    """
    items: list[RankedItem]
    bridge: str
    requested_top_n: int = 20
    ranking_model: str = ""  # Kept for backward compatibility
    ranking_models: list[str] = field(default_factory=list)
    vote_threshold: int = 3
    ranking_time_s: float = 0.0
    error: Optional[str] = None
    
    def __len__(self) -> int:
        return len(self.items)
    
    @property
    def has_error(self) -> bool:
        """Check if voting encountered an error."""
        return self.error is not None
    
    def get_top(self, n: int) -> list[RankedItem]:
        """Get the top N items from the ranked list."""
        return self.items[:n]


class PriorityVoteSystem:
    """
    Multi-model voting system for relevance filtering.
    
    Key behaviors:
    - Presents deduplicated list to multiple models
    - Each model votes YES/NO on each item's relevance to Bridge
    - Items with votes >= threshold are included
    - Results sorted by vote count (most votes = rank 1)
    
    Requirements: 4.1 - Present deduplicated list to configured ranking models
    Requirements: 4.2 - Prompt each model to vote on item relevance
    Requirements: 4.3 - Return list of items meeting vote threshold
    Requirements: 4.4 - Configurable vote threshold (default 3)
    Requirements: 4.5 - Return deduplicated list with error indicator on failure
    """
    
    # Prompt template for voting - asks model to select relevant items
    DEFAULT_PROMPT_TEMPLATE = """You are evaluating information relevance.

Context: {bridge}

Below is a numbered list of extracted points. Select ALL items that are relevant to the context above.

Output ONLY the indices of relevant items as a JSON array of numbers.
Example: [0, 3, 5, 7]

If no items are relevant, output: []

Items to evaluate:
{items_list}

Relevant item indices (JSON array):"""

    def __init__(
        self,
        ranking_model: str = "",
        ranking_models: Optional[list[str]] = None,
        default_top_n: int = 20,
        vote_threshold: int = 3
    ):
        """
        Initialize the priority vote system.
        
        Args:
            ranking_model: Single model name (backward compatibility)
            ranking_models: List of model names for voting
            default_top_n: Default max items to return
            vote_threshold: Minimum votes required for inclusion
        
        Raises:
            ValueError: If no models specified or threshold < 1
        """
        # Support both single model and list of models
        if ranking_models:
            self._ranking_models = list(ranking_models)
        elif ranking_model and ranking_model.strip():
            self._ranking_models = [ranking_model.strip()]
        else:
            raise ValueError("At least one ranking model must be specified")
        
        if vote_threshold < 1:
            raise ValueError("vote_threshold must be at least 1")
        
        self._default_top_n = default_top_n
        self._vote_threshold = vote_threshold
        
        # Callbacks for model operations
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str], Awaitable[str]]] = None
        
        self._prompt_template = self.DEFAULT_PROMPT_TEMPLATE
    
    @property
    def ranking_model(self) -> str:
        """Get the first ranking model name (backward compatibility)."""
        return self._ranking_models[0] if self._ranking_models else ""
    
    @property
    def ranking_models(self) -> list[str]:
        """Get all ranking model names."""
        return self._ranking_models.copy()
    
    @property
    def default_top_n(self) -> int:
        """Get the default top N value."""
        return self._default_top_n
    
    @property
    def vote_threshold(self) -> int:
        """Get the vote threshold."""
        return self._vote_threshold
    
    def set_callbacks(
        self,
        swap_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        generate: Optional[Callable[[str, str], Awaitable[str]]] = None
    ) -> None:
        """
        Set callbacks for model operations.
        
        Args:
            swap_model: Async callback to swap to a different model
            generate: Async callback to generate text from a model
        """
        if swap_model is not None:
            self._swap_model_callback = swap_model
        if generate is not None:
            self._generate_callback = generate

    def _build_items_list(self, items: list[MasterListItem]) -> str:
        """Build a formatted list of items for the prompt."""
        lines = []
        for item in items:
            lines.append(f"[{item.index}] {item.content}")
        return "\n".join(lines)
    
    def _build_voting_prompt(self, items: list[MasterListItem], bridge: str) -> str:
        """Build the voting prompt."""
        items_list = self._build_items_list(items)
        return self._prompt_template.format(
            bridge=bridge,
            items_list=items_list
        )
    
    def _parse_vote_response(self, response: str, max_index: int) -> list[int]:
        """
        Parse the model's response into a list of voted indices.
        
        Args:
            response: Raw response from the model
            max_index: Maximum valid item index
            
        Returns:
            List of indices the model voted for
        """
        if not response:
            return []
        
        voted_indices: list[int] = []
        
        # Try to find a JSON array in the response
        import json
        
        # Look for array pattern
        bracket_start = response.find('[')
        if bracket_start != -1:
            depth = 0
            for i, char in enumerate(response[bracket_start:], bracket_start):
                if char == '[':
                    depth += 1
                elif char == ']':
                    depth -= 1
                    if depth == 0:
                        try:
                            json_str = response[bracket_start:i+1]
                            parsed = json.loads(json_str)
                            if isinstance(parsed, list):
                                for item in parsed:
                                    if isinstance(item, int) and 0 <= item <= max_index:
                                        if item not in voted_indices:
                                            voted_indices.append(item)
                        except json.JSONDecodeError:
                            pass
                        break
        
        # Fallback: look for individual numbers
        if not voted_indices:
            numbers = re.findall(r'\b(\d+)\b', response)
            for num_str in numbers:
                try:
                    num = int(num_str)
                    if 0 <= num <= max_index and num not in voted_indices:
                        voted_indices.append(num)
                except ValueError:
                    continue
        
        return voted_indices
    
    async def _get_votes_from_model(
        self,
        model: str,
        items: list[MasterListItem],
        bridge: str
    ) -> list[int]:
        """
        Get votes from a single model.
        
        Args:
            model: The model to query
            items: The items to vote on
            bridge: The Bridge context
            
        Returns:
            List of indices the model voted for
        """
        if not self._generate_callback:
            logger.warning(f"No generate callback set, skipping model '{model}'")
            return []
        
        prompt = self._build_voting_prompt(items, bridge)
        max_index = max(item.index for item in items) if items else 0
        
        try:
            response = await self._generate_callback(model, prompt)
            votes = self._parse_vote_response(response, max_index)
            logger.info(f"Model '{model}' voted for {len(votes)} items")
            return votes
        except Exception as e:
            logger.error(f"Voting failed for model '{model}': {e}")
            return []
    
    def _create_fallback_list(
        self,
        dedup_list: DeduplicatedList,
        top_n: int,
        error: str
    ) -> RankedList:
        """Create a fallback ranked list from the deduplicated list."""
        items_to_include = dedup_list.items[:top_n]
        ranked_items = [
            RankedItem(
                content=item.content,
                rank=i + 1,
                relevance_score=0.0,
                original_index=item.index,
                source_model=item.source_model,
                source_chunk=item.source_chunk,
                vote_count=0,
                voted_by=[]
            )
            for i, item in enumerate(items_to_include)
        ]
        
        return RankedList(
            items=ranked_items,
            bridge=dedup_list.bridge,
            requested_top_n=top_n,
            ranking_model=self.ranking_model,
            ranking_models=self._ranking_models,
            vote_threshold=self._vote_threshold,
            ranking_time_s=0.0,
            error=error
        )
    
    async def rank(
        self,
        items: DeduplicatedList,
        bridge: str,
        top_n: Optional[int] = None
    ) -> RankedList:
        """
        Have multiple models vote on item relevance.
        
        Args:
            items: The deduplicated list to vote on
            bridge: The Bridge context for relevance filtering
            top_n: Maximum items to return (items must still meet threshold)
            
        Returns:
            RankedList with items that met vote threshold, sorted by votes
        """
        effective_top_n = top_n if top_n is not None else self._default_top_n
        
        if not items.items:
            return RankedList(
                items=[],
                bridge=bridge,
                requested_top_n=effective_top_n,
                ranking_model=self.ranking_model,
                ranking_models=self._ranking_models,
                vote_threshold=self._vote_threshold,
                ranking_time_s=0.0
            )
        
        logger.info(
            f"Starting priority voting with {len(self._ranking_models)} models "
            f"on {len(items.items)} items (threshold={self._vote_threshold})"
        )
        
        start_time = datetime.now()
        
        # Track votes per item: index -> {count, voted_by}
        vote_counts: dict[int, dict] = {
            item.index: {"count": 0, "voted_by": []}
            for item in items.items
        }
        
        # Get votes from each model
        for model in self._ranking_models:
            # Swap to the model
            if self._swap_model_callback:
                try:
                    await self._swap_model_callback(model)
                except Exception as e:
                    logger.warning(f"Failed to swap to model '{model}': {e}")
                    continue
            
            # Get votes
            votes = await self._get_votes_from_model(model, items.items, bridge)
            
            # Record votes
            for idx in votes:
                if idx in vote_counts:
                    vote_counts[idx]["count"] += 1
                    vote_counts[idx]["voted_by"].append(model)
        
        # Build index lookup
        items_by_index: dict[int, MasterListItem] = {
            item.index: item for item in items.items
        }
        
        # Filter items meeting threshold and create RankedItems
        ranked_items: list[RankedItem] = []
        total_models = len(self._ranking_models)
        
        for idx, vote_info in vote_counts.items():
            if vote_info["count"] >= self._vote_threshold:
                item = items_by_index[idx]
                ranked_items.append(RankedItem(
                    content=item.content,
                    rank=0,  # Will be set after sorting
                    relevance_score=vote_info["count"] / total_models if total_models > 0 else 0.0,
                    original_index=idx,
                    source_model=item.source_model,
                    source_chunk=item.source_chunk,
                    vote_count=vote_info["count"],
                    voted_by=vote_info["voted_by"]
                ))
        
        # Sort by vote count (descending), then by original index (ascending)
        ranked_items.sort(key=lambda x: (-x.vote_count, x.original_index))
        
        # Assign ranks and limit to top_n
        for i, item in enumerate(ranked_items[:effective_top_n]):
            item.rank = i + 1
        
        ranked_items = ranked_items[:effective_top_n]
        
        ranking_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(
            f"Priority voting complete: {len(ranked_items)} items met threshold "
            f"({self._vote_threshold}+ votes) in {ranking_time:.2f}s"
        )
        
        return RankedList(
            items=ranked_items,
            bridge=bridge,
            requested_top_n=effective_top_n,
            ranking_model=self.ranking_model,
            ranking_models=self._ranking_models,
            vote_threshold=self._vote_threshold,
            ranking_time_s=ranking_time
        )


def create_priority_vote_system(
    ranking_model: str = "",
    ranking_models: Optional[list[str]] = None,
    default_top_n: int = 20,
    vote_threshold: int = 3
) -> PriorityVoteSystem:
    """
    Factory function to create a PriorityVoteSystem.
    
    Args:
        ranking_model: Single model name (backward compatibility)
        ranking_models: List of model names for voting
        default_top_n: Default max items to return
        vote_threshold: Minimum votes required for inclusion
        
    Returns:
        Configured PriorityVoteSystem instance
    """
    return PriorityVoteSystem(
        ranking_model=ranking_model,
        ranking_models=ranking_models,
        default_top_n=default_top_n,
        vote_threshold=vote_threshold
    )
