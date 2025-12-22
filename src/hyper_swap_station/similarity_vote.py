"""
Similarity Vote System Module

SLM-based deduplication with consensus voting for the Ensemble Document Pipeline.
Multiple small language models vote on semantically duplicate items in the master list,
and items meeting the consensus threshold are merged while preserving the most detailed version.

Requirements: 3.1 - Present Master List to configured SLM models
Requirements: 3.2 - Prompt for pairs of semantically equivalent items
Requirements: 3.3 - Merge pairs that meet the Consensus Threshold
Requirements: 3.4 - Preserve the most detailed version of duplicate items
Requirements: 3.5 - Return deduplicated list with merge history
"""

import asyncio
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, Awaitable

from .ensemble_extractor import MasterList, MasterListItem

logger = logging.getLogger(__name__)


@dataclass
class DuplicatePair:
    """
    A pair of items identified as semantically equivalent.
    
    Attributes:
        index_a: Index of the first item in the pair
        index_b: Index of the second item in the pair
        votes: Number of models that agreed this is a duplicate pair
    """
    index_a: int
    index_b: int
    votes: int = 1
    
    def __hash__(self) -> int:
        # Ensure (a, b) and (b, a) hash the same
        return hash((min(self.index_a, self.index_b), max(self.index_a, self.index_b)))
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DuplicatePair):
            return False
        return (
            min(self.index_a, self.index_b) == min(other.index_a, other.index_b) and
            max(self.index_a, self.index_b) == max(other.index_a, other.index_b)
        )
    
    def normalized(self) -> tuple[int, int]:
        """Return indices in normalized order (smaller first)."""
        return (min(self.index_a, self.index_b), max(self.index_a, self.index_b))


@dataclass
class MergeRecord:
    """
    Record of a merge operation during deduplication.
    
    Attributes:
        kept_index: Index of the item that was kept
        merged_indices: List of indices that were merged into the kept item
        reason: Description of why these items were merged
    """
    kept_index: int
    merged_indices: list[int]
    reason: str


@dataclass
class DeduplicatedList:
    """
    Result of the deduplication process.
    
    Requirements: 3.5 - Return deduplicated list with merge history
    
    Attributes:
        items: List of deduplicated items with attribution
        merge_history: List of merge operations performed
        original_count: Number of items before deduplication
        bridge: The Bridge context from the original master list
    """
    items: list[MasterListItem]
    merge_history: list[MergeRecord]
    original_count: int = 0
    bridge: str = ""
    
    def __len__(self) -> int:
        return len(self.items)
    
    @property
    def reduction_count(self) -> int:
        """Number of items removed through deduplication."""
        return self.original_count - len(self.items)
    
    @property
    def reduction_percentage(self) -> float:
        """Percentage of items removed through deduplication."""
        if self.original_count == 0:
            return 0.0
        return (self.reduction_count / self.original_count) * 100


class SimilarityVoteSystem:
    """
    SLM-based deduplication with consensus voting.
    
    Key behaviors:
    - Presents master list to multiple SLM models for duplicate detection
    - Collects votes on semantically equivalent pairs
    - Merges pairs that meet the configurable consensus threshold
    - Preserves the most detailed version when merging
    - Tracks merge history for provenance
    
    Requirements: 3.1 - Present Master List to configured SLM models
    Requirements: 3.2 - Prompt for pairs of semantically equivalent items
    Requirements: 3.3 - Merge pairs that meet the Consensus Threshold
    Requirements: 3.4 - Preserve the most detailed version of duplicate items
    Requirements: 3.5 - Return deduplicated list with merge history
    """
    
    # Default prompt template for similarity detection
    DEFAULT_PROMPT_TEMPLATE = """You are an expert at identifying semantically equivalent statements.

Below is a numbered list of extracted points. Your task is to identify pairs of items that express the same meaning or information, even if worded differently.

For each pair of duplicates you find, output them in this exact format:
DUPLICATE: [index1], [index2]

Only report pairs that are truly semantically equivalent - they convey the same core information.
Do not report pairs that are merely related or on the same topic.
If there are no duplicates, respond with "NO DUPLICATES FOUND".

Items to analyze:
{items_list}

Duplicate pairs:"""

    def __init__(
        self,
        slm_models: list[str],
        consensus_threshold: int = 2
    ):
        """
        Initialize the similarity vote system.
        
        Args:
            slm_models: List of SLM model names to use for voting
            consensus_threshold: Minimum votes required to merge a pair
        
        Raises:
            ValueError: If no models specified or threshold < 1
        """
        if not slm_models:
            raise ValueError("At least one SLM model must be specified")
        if consensus_threshold < 1:
            raise ValueError("Consensus threshold must be at least 1")
        
        self._slm_models = list(slm_models)
        self._consensus_threshold = consensus_threshold
        
        # Callbacks for model operations
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str], Awaitable[str]]] = None
        
        self._prompt_template = self.DEFAULT_PROMPT_TEMPLATE
    
    @property
    def slm_models(self) -> list[str]:
        """Get the list of SLM models used for voting."""
        return self._slm_models.copy()
    
    @property
    def consensus_threshold(self) -> int:
        """Get the consensus threshold for merging."""
        return self._consensus_threshold
    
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

    def _build_items_list(self, master_list: MasterList) -> str:
        """
        Build a formatted list of items for the prompt.
        
        Args:
            master_list: The master list to format
            
        Returns:
            Formatted string with numbered items
        """
        lines = []
        for item in master_list.items:
            lines.append(f"[{item.index}] {item.content}")
        return "\n".join(lines)
    
    def _build_similarity_prompt(self, master_list: MasterList) -> str:
        """
        Build the similarity detection prompt.
        
        Requirements: 3.2 - Prompt for pairs of semantically equivalent items
        
        Args:
            master_list: The master list to analyze
            
        Returns:
            Formatted prompt string
        """
        items_list = self._build_items_list(master_list)
        return self._prompt_template.format(items_list=items_list)
    
    def _parse_duplicate_pairs(
        self,
        response: str,
        max_index: int
    ) -> list[DuplicatePair]:
        """
        Parse the model's response into duplicate pairs.
        
        Args:
            response: Raw response from the model
            max_index: Maximum valid item index
            
        Returns:
            List of DuplicatePair objects
        """
        if not response:
            return []
        
        # Check for "no duplicates" response
        if "NO DUPLICATES" in response.upper():
            return []
        
        pairs: list[DuplicatePair] = []
        
        # Match DUPLICATE: [index1], [index2] pattern
        pattern = r'DUPLICATE:\s*\[?(\d+)\]?\s*,\s*\[?(\d+)\]?'
        matches = re.findall(pattern, response, re.IGNORECASE)
        
        for match in matches:
            try:
                index_a = int(match[0])
                index_b = int(match[1])
                
                # Validate indices
                if 0 <= index_a <= max_index and 0 <= index_b <= max_index:
                    if index_a != index_b:  # Can't be duplicate of itself
                        pairs.append(DuplicatePair(index_a=index_a, index_b=index_b))
            except (ValueError, IndexError):
                continue
        
        return pairs
    
    async def _get_votes_from_model(
        self,
        model: str,
        master_list: MasterList
    ) -> list[DuplicatePair]:
        """
        Get duplicate pair votes from a single model.
        
        Requirements: 3.1 - Present Master List to configured SLM models
        
        Args:
            model: The model to query
            master_list: The master list to analyze
            
        Returns:
            List of duplicate pairs identified by this model
        """
        if not self._generate_callback:
            logger.warning(f"No generate callback set, skipping model '{model}'")
            return []
        
        prompt = self._build_similarity_prompt(master_list)
        max_index = len(master_list.items) - 1 if master_list.items else 0
        
        try:
            response = await self._generate_callback(model, prompt)
            pairs = self._parse_duplicate_pairs(response, max_index)
            logger.debug(
                f"Model '{model}' identified {len(pairs)} duplicate pairs"
            )
            return pairs
        except Exception as e:
            logger.error(f"Similarity vote failed for model '{model}': {e}")
            return []
    
    async def vote(self, master_list: MasterList) -> list[DuplicatePair]:
        """
        Run SLMs to identify duplicate pairs.
        
        Requirements: 3.1 - Present Master List to configured SLM models
        Requirements: 3.2 - Prompt for pairs of semantically equivalent items
        
        Args:
            master_list: The master list to analyze
            
        Returns:
            List of duplicate pairs with vote counts
        """
        if not master_list.items:
            return []
        
        logger.info(
            f"Starting similarity voting with {len(self._slm_models)} models "
            f"on {len(master_list.items)} items"
        )
        
        # Collect votes from all models
        vote_counts: dict[tuple[int, int], int] = {}
        
        for model in self._slm_models:
            # Swap to the model if callback is set
            if self._swap_model_callback:
                try:
                    await self._swap_model_callback(model)
                except Exception as e:
                    logger.warning(f"Failed to swap to model '{model}': {e}")
                    continue
            
            pairs = await self._get_votes_from_model(model, master_list)
            
            for pair in pairs:
                key = pair.normalized()
                vote_counts[key] = vote_counts.get(key, 0) + 1
        
        # Convert to DuplicatePair objects with vote counts
        result: list[DuplicatePair] = []
        for (index_a, index_b), votes in vote_counts.items():
            result.append(DuplicatePair(
                index_a=index_a,
                index_b=index_b,
                votes=votes
            ))
        
        logger.info(f"Similarity voting complete: {len(result)} unique pairs identified")
        return result

    def _select_more_detailed(
        self,
        item_a: MasterListItem,
        item_b: MasterListItem
    ) -> MasterListItem:
        """
        Select the more detailed item from a pair.
        
        Requirements: 3.4 - Preserve the most detailed version of duplicate items
        
        The selection criteria (in order):
        1. Longer content is considered more detailed
        2. If equal length, prefer the one with more specific information
        
        Args:
            item_a: First item
            item_b: Second item
            
        Returns:
            The more detailed item
        """
        # Primary criterion: length (longer = more detailed)
        len_a = len(item_a.content)
        len_b = len(item_b.content)
        
        if len_a > len_b:
            return item_a
        elif len_b > len_a:
            return item_b
        
        # Tie-breaker: prefer lower index (earlier in list, likely from first model)
        if item_a.index <= item_b.index:
            return item_a
        return item_b
    
    def merge(
        self,
        master_list: MasterList,
        pairs: list[DuplicatePair]
    ) -> DeduplicatedList:
        """
        Merge duplicates, keeping most detailed version.
        
        Requirements: 3.3 - Merge pairs that meet the Consensus Threshold
        Requirements: 3.4 - Preserve the most detailed version of duplicate items
        Requirements: 3.5 - Return deduplicated list with merge history
        
        Args:
            master_list: The original master list
            pairs: List of duplicate pairs with vote counts
            
        Returns:
            DeduplicatedList with merged items and history
        """
        if not master_list.items:
            return DeduplicatedList(
                items=[],
                merge_history=[],
                original_count=0,
                bridge=master_list.bridge
            )
        
        # Filter pairs by consensus threshold
        valid_pairs = [
            p for p in pairs 
            if p.votes >= self._consensus_threshold
        ]
        
        logger.info(
            f"Merging {len(valid_pairs)} pairs that meet threshold "
            f"(threshold={self._consensus_threshold})"
        )
        
        # Build index lookup for items
        items_by_index: dict[int, MasterListItem] = {
            item.index: item for item in master_list.items
        }
        
        # Track which indices have been merged away
        merged_away: set[int] = set()
        merge_history: list[MergeRecord] = []
        
        # Build a union-find structure to handle transitive merges
        # e.g., if A=B and B=C, then A=B=C should all merge
        parent: dict[int, int] = {}
        
        def find(x: int) -> int:
            if x not in parent:
                parent[x] = x
            if parent[x] != x:
                parent[x] = find(parent[x])
            return parent[x]
        
        def union(x: int, y: int) -> None:
            px, py = find(x), find(y)
            if px != py:
                # Always make the one with more detail the parent
                item_px = items_by_index.get(px)
                item_py = items_by_index.get(py)
                if item_px and item_py:
                    more_detailed = self._select_more_detailed(item_px, item_py)
                    if more_detailed.index == py:
                        parent[px] = py
                    else:
                        parent[py] = px
                else:
                    parent[py] = px
        
        # Process all valid pairs
        for pair in valid_pairs:
            if pair.index_a in items_by_index and pair.index_b in items_by_index:
                union(pair.index_a, pair.index_b)
        
        # Group items by their root
        groups: dict[int, list[int]] = {}
        for idx in items_by_index:
            root = find(idx)
            if root not in groups:
                groups[root] = []
            groups[root].append(idx)
        
        # Build the deduplicated list
        deduplicated_items: list[MasterListItem] = []
        new_index = 0
        
        for root, group_indices in sorted(groups.items()):
            # The root is the most detailed item (by our union logic)
            kept_item = items_by_index[root]
            
            # Create new item with updated index
            new_item = MasterListItem(
                index=new_index,
                content=kept_item.content,
                source_model=kept_item.source_model,
                source_chunk=kept_item.source_chunk
            )
            deduplicated_items.append(new_item)
            new_index += 1
            
            # Record merge if there were duplicates
            merged_indices = [idx for idx in group_indices if idx != root]
            if merged_indices:
                merge_history.append(MergeRecord(
                    kept_index=root,
                    merged_indices=merged_indices,
                    reason=f"Consensus vote ({self._consensus_threshold}+ models agreed)"
                ))
                merged_away.update(merged_indices)
        
        result = DeduplicatedList(
            items=deduplicated_items,
            merge_history=merge_history,
            original_count=len(master_list.items),
            bridge=master_list.bridge
        )
        
        logger.info(
            f"Deduplication complete: {result.original_count} -> {len(result.items)} items "
            f"({result.reduction_percentage:.1f}% reduction)"
        )
        
        return result
    
    async def deduplicate(self, master_list: MasterList) -> DeduplicatedList:
        """
        Convenience method to vote and merge in one call.
        
        Args:
            master_list: The master list to deduplicate
            
        Returns:
            DeduplicatedList with merged items and history
        """
        pairs = await self.vote(master_list)
        return self.merge(master_list, pairs)


def create_similarity_vote_system(
    slm_models: list[str],
    consensus_threshold: int = 2
) -> SimilarityVoteSystem:
    """
    Factory function to create a SimilarityVoteSystem.
    
    Args:
        slm_models: List of SLM model names to use for voting
        consensus_threshold: Minimum votes required to merge a pair
        
    Returns:
        Configured SimilarityVoteSystem instance
    """
    return SimilarityVoteSystem(
        slm_models=slm_models,
        consensus_threshold=consensus_threshold
    )
