"""
Priority Vote System Module

Ranks items by relevance to the Bridge context using LLM-based voting.
Takes a deduplicated list and returns a ranked list with relevance scores.

Requirements: 4.1 - Present deduplicated list to configured ranking model
Requirements: 4.2 - Prompt for top N items relevant to the Bridge
Requirements: 4.3 - Return ordered list with relevance scores
Requirements: 4.4 - Adjust output count based on user-specified N value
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
    A single item with ranking information.
    
    Attributes:
        content: The item text content
        rank: Position in the ranked list (1-based)
        relevance_score: Score indicating relevance to Bridge (0.0-1.0)
        original_index: Index in the deduplicated list
        source_model: Model that originally extracted this item
        source_chunk: Chunk index this item was extracted from
    """
    content: str
    rank: int
    relevance_score: float
    original_index: int
    source_model: str
    source_chunk: int


@dataclass
class RankedList:
    """
    Result of the priority ranking process.
    
    Requirements: 4.3 - Return ordered list with relevance scores
    
    Attributes:
        items: List of ranked items in order
        bridge: The Bridge context used for ranking
        requested_top_n: The N value requested
        ranking_model: Model used for ranking
        ranking_time_s: Time taken for ranking
        error: Error message if ranking failed
    """
    items: list[RankedItem]
    bridge: str
    requested_top_n: int = 20
    ranking_model: str = ""
    ranking_time_s: float = 0.0
    error: Optional[str] = None
    
    def __len__(self) -> int:
        return len(self.items)
    
    @property
    def has_error(self) -> bool:
        """Check if ranking encountered an error."""
        return self.error is not None
    
    def get_top(self, n: int) -> list[RankedItem]:
        """Get the top N items from the ranked list."""
        return self.items[:n]


class PriorityVoteSystem:
    """
    Rank items by relevance to Bridge context using LLM voting.
    
    Key behaviors:
    - Presents deduplicated list to ranking model with Bridge context
    - Prompts model to identify top N most relevant items
    - Returns ordered list with relevance scores
    - Handles configurable top_n parameter
    - Falls back to original list on failure
    
    Requirements: 4.1 - Present deduplicated list to configured ranking model
    Requirements: 4.2 - Prompt for top N items relevant to the Bridge
    Requirements: 4.3 - Return ordered list with relevance scores
    Requirements: 4.4 - Adjust output count based on user-specified N value
    Requirements: 4.5 - Return deduplicated list with error indicator on failure
    """
    
    # Default prompt template for priority ranking
    DEFAULT_PROMPT_TEMPLATE = """You are an expert at evaluating information relevance.

Context: {bridge}

Below is a numbered list of extracted points. Your task is to identify the {top_n} most relevant items to the context above and rank them by importance.

For each item you select, output in this exact format:
RANK [position]: [original_index] - [relevance_score]

Where:
- position is the rank (1 being most relevant)
- original_index is the number in brackets from the list below
- relevance_score is a decimal from 0.0 to 1.0 indicating relevance

Example output:
RANK 1: 5 - 0.95
RANK 2: 12 - 0.88
RANK 3: 3 - 0.82

Items to rank:
{items_list}

Top {top_n} most relevant items:"""

    def __init__(
        self,
        ranking_model: str,
        default_top_n: int = 20
    ):
        """
        Initialize the priority vote system.
        
        Args:
            ranking_model: Name of the model to use for ranking
            default_top_n: Default number of top items to return
        
        Raises:
            ValueError: If ranking_model is empty or top_n < 1
        """
        if not ranking_model or not ranking_model.strip():
            raise ValueError("Ranking model must be specified")
        if default_top_n < 1:
            raise ValueError("default_top_n must be at least 1")
        
        self._ranking_model = ranking_model.strip()
        self._default_top_n = default_top_n
        
        # Callbacks for model operations
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str], Awaitable[str]]] = None
        
        self._prompt_template = self.DEFAULT_PROMPT_TEMPLATE
    
    @property
    def ranking_model(self) -> str:
        """Get the ranking model name."""
        return self._ranking_model
    
    @property
    def default_top_n(self) -> int:
        """Get the default top N value."""
        return self._default_top_n
    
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
        """
        Build a formatted list of items for the prompt.
        
        Args:
            items: The items to format
            
        Returns:
            Formatted string with numbered items
        """
        lines = []
        for item in items:
            lines.append(f"[{item.index}] {item.content}")
        return "\n".join(lines)
    
    def _build_ranking_prompt(
        self,
        items: list[MasterListItem],
        bridge: str,
        top_n: int
    ) -> str:
        """
        Build the ranking prompt.
        
        Requirements: 4.2 - Prompt for top N items relevant to the Bridge
        
        Args:
            items: The items to rank
            bridge: The Bridge context
            top_n: Number of top items to request
            
        Returns:
            Formatted prompt string
        """
        items_list = self._build_items_list(items)
        return self._prompt_template.format(
            bridge=bridge,
            top_n=top_n,
            items_list=items_list
        )
    
    def _parse_ranking_response(
        self,
        response: str,
        items: list[MasterListItem],
        top_n: int
    ) -> list[RankedItem]:
        """
        Parse the model's response into ranked items.
        
        Args:
            response: Raw response from the model
            items: Original items for lookup
            top_n: Maximum items to return
            
        Returns:
            List of RankedItem objects
        """
        if not response:
            return []
        
        # Build index lookup
        items_by_index: dict[int, MasterListItem] = {
            item.index: item for item in items
        }
        
        ranked_items: list[RankedItem] = []
        seen_indices: set[int] = set()
        
        # Match RANK [position]: [index] - [score] pattern
        # Flexible pattern to handle various formats
        pattern = r'RANK\s*(\d+)\s*:\s*(\d+)\s*-\s*([\d.]+)'
        matches = re.findall(pattern, response, re.IGNORECASE)
        
        for match in matches:
            try:
                rank = int(match[0])
                original_index = int(match[1])
                relevance_score = float(match[2])
                
                # Validate
                if original_index not in items_by_index:
                    continue
                if original_index in seen_indices:
                    continue
                if relevance_score < 0.0:
                    relevance_score = 0.0
                if relevance_score > 1.0:
                    relevance_score = 1.0
                
                item = items_by_index[original_index]
                ranked_items.append(RankedItem(
                    content=item.content,
                    rank=rank,
                    relevance_score=relevance_score,
                    original_index=original_index,
                    source_model=item.source_model,
                    source_chunk=item.source_chunk
                ))
                seen_indices.add(original_index)
                
            except (ValueError, IndexError):
                continue
        
        # Sort by rank and limit to top_n
        ranked_items.sort(key=lambda x: x.rank)
        
        # Re-number ranks to be sequential starting from 1
        for i, item in enumerate(ranked_items[:top_n]):
            item.rank = i + 1
        
        return ranked_items[:top_n]
    
    def _create_fallback_list(
        self,
        dedup_list: DeduplicatedList,
        top_n: int,
        error: str
    ) -> RankedList:
        """
        Create a fallback ranked list from the deduplicated list.
        
        Requirements: 4.5 - Return deduplicated list with error indicator on failure
        
        Args:
            dedup_list: The original deduplicated list
            top_n: Number of items to include
            error: Error message to include
            
        Returns:
            RankedList with items in original order and error indicator
        """
        items_to_include = dedup_list.items[:top_n]
        ranked_items = [
            RankedItem(
                content=item.content,
                rank=i + 1,
                relevance_score=0.0,  # Unknown relevance
                original_index=item.index,
                source_model=item.source_model,
                source_chunk=item.source_chunk
            )
            for i, item in enumerate(items_to_include)
        ]
        
        return RankedList(
            items=ranked_items,
            bridge=dedup_list.bridge,
            requested_top_n=top_n,
            ranking_model=self._ranking_model,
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
        Get model to rank items by Bridge relevance.
        
        Requirements: 4.1 - Present deduplicated list to configured ranking model
        Requirements: 4.2 - Prompt for top N items relevant to the Bridge
        Requirements: 4.3 - Return ordered list with relevance scores
        Requirements: 4.4 - Adjust output count based on user-specified N value
        Requirements: 4.5 - Return deduplicated list with error indicator on failure
        
        Args:
            items: The deduplicated list to rank
            bridge: The Bridge context for relevance filtering
            top_n: Number of top items to return (uses default if None)
            
        Returns:
            RankedList with items ordered by relevance
        """
        effective_top_n = top_n if top_n is not None else self._default_top_n
        
        # Ensure top_n doesn't exceed available items
        effective_top_n = min(effective_top_n, len(items.items))
        
        if not items.items:
            return RankedList(
                items=[],
                bridge=bridge,
                requested_top_n=effective_top_n,
                ranking_model=self._ranking_model,
                ranking_time_s=0.0
            )
        
        logger.info(
            f"Starting priority ranking with model '{self._ranking_model}' "
            f"for top {effective_top_n} items from {len(items.items)} total"
        )
        
        start_time = datetime.now()
        
        # Swap to ranking model if callback is set
        if self._swap_model_callback:
            try:
                await self._swap_model_callback(self._ranking_model)
            except Exception as e:
                error_msg = f"Failed to swap to ranking model: {e}"
                logger.error(error_msg)
                return self._create_fallback_list(items, effective_top_n, error_msg)
        
        # Generate ranking
        if not self._generate_callback:
            error_msg = "No generate callback set"
            logger.warning(error_msg)
            return self._create_fallback_list(items, effective_top_n, error_msg)
        
        prompt = self._build_ranking_prompt(items.items, bridge, effective_top_n)
        
        try:
            response = await self._generate_callback(self._ranking_model, prompt)
            ranked_items = self._parse_ranking_response(
                response, items.items, effective_top_n
            )
            
            ranking_time = (datetime.now() - start_time).total_seconds()
            
            if not ranked_items:
                # Parsing failed, return fallback
                error_msg = "Failed to parse ranking response"
                logger.warning(error_msg)
                return self._create_fallback_list(items, effective_top_n, error_msg)
            
            logger.info(
                f"Priority ranking complete: {len(ranked_items)} items ranked "
                f"in {ranking_time:.2f}s"
            )
            
            return RankedList(
                items=ranked_items,
                bridge=bridge,
                requested_top_n=effective_top_n,
                ranking_model=self._ranking_model,
                ranking_time_s=ranking_time
            )
            
        except Exception as e:
            error_msg = f"Ranking failed: {e}"
            logger.error(error_msg)
            return self._create_fallback_list(items, effective_top_n, error_msg)


def create_priority_vote_system(
    ranking_model: str,
    default_top_n: int = 20
) -> PriorityVoteSystem:
    """
    Factory function to create a PriorityVoteSystem.
    
    Args:
        ranking_model: Name of the model to use for ranking
        default_top_n: Default number of top items to return
        
    Returns:
        Configured PriorityVoteSystem instance
    """
    return PriorityVoteSystem(
        ranking_model=ranking_model,
        default_top_n=default_top_n
    )
