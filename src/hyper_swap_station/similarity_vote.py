"""
Similarity Vote System Module

SLM-based deduplication with consensus voting for the Ensemble Document Pipeline.
Multiple small language models vote on semantically duplicate items in the master list,
and items meeting the consensus threshold are merged while preserving the most detailed version.

Updated for Model-Centric Batch Processing:
- Fires off ALL voting requests to the global queue immediately
- Each request gets a future that resolves when that model processes it
- Job waits for all futures to complete before proceeding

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
    """A pair of items identified as semantically equivalent."""
    index_a: int
    index_b: int
    votes: int = 1
    
    def __hash__(self) -> int:
        return hash((min(self.index_a, self.index_b), max(self.index_a, self.index_b)))
    
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, DuplicatePair):
            return False
        return (
            min(self.index_a, self.index_b) == min(other.index_a, other.index_b) and
            max(self.index_a, self.index_b) == max(other.index_a, other.index_b)
        )
    
    def normalized(self) -> tuple[int, int]:
        return (min(self.index_a, self.index_b), max(self.index_a, self.index_b))


@dataclass
class MergeRecord:
    """Record of a merge operation during deduplication."""
    kept_index: int
    merged_indices: list[int]
    reason: str


@dataclass
class DeduplicatedList:
    """Result of the deduplication process."""
    items: list[MasterListItem]
    merge_history: list[MergeRecord]
    original_count: int = 0
    bridge: str = ""
    
    def __len__(self) -> int:
        return len(self.items)
    
    @property
    def reduction_count(self) -> int:
        return self.original_count - len(self.items)
    
    @property
    def reduction_percentage(self) -> float:
        if self.original_count == 0:
            return 0.0
        return (self.reduction_count / self.original_count) * 100


class SimilarityVoteSystem:
    """
    SLM-based deduplication with consensus voting.
    
    Updated for batch processing:
    - submit_vote_tasks(): Fire off all tasks to global queue, return futures
    - await_vote_results(): Wait for all futures and collect votes
    - deduplicate_batch(): Convenience method that does both
    """
    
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
        if not slm_models:
            raise ValueError("At least one SLM model must be specified")
        if consensus_threshold < 1:
            raise ValueError("Consensus threshold must be at least 1")
        
        self._slm_models = list(slm_models)
        self._consensus_threshold = consensus_threshold
        
        # Legacy callbacks
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str], Awaitable[str]]] = None
        
        # New batch queue callback
        self._submit_task_callback: Optional[Callable[[str, str, str, int, float], Awaitable[asyncio.Future]]] = None
        
        self._prompt_template = self.DEFAULT_PROMPT_TEMPLATE
    
    @property
    def slm_models(self) -> list[str]:
        return self._slm_models.copy()
    
    @property
    def consensus_threshold(self) -> int:
        return self._consensus_threshold
    
    def set_callbacks(
        self,
        swap_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        generate: Optional[Callable[[str, str], Awaitable[str]]] = None,
        submit_task: Optional[Callable[[str, str, str, int, float], Awaitable[asyncio.Future]]] = None
    ) -> None:
        if swap_model is not None:
            self._swap_model_callback = swap_model
        if generate is not None:
            self._generate_callback = generate
        if submit_task is not None:
            self._submit_task_callback = submit_task

    def _build_items_list(self, master_list: MasterList) -> str:
        lines = []
        for item in master_list.items:
            lines.append(f"[{item.index}] {item.content}")
        return "\n".join(lines)
    
    def _build_similarity_prompt(self, master_list: MasterList) -> str:
        items_list = self._build_items_list(master_list)
        return self._prompt_template.format(items_list=items_list)
    
    def _parse_duplicate_pairs(self, response: str, max_index: int) -> list[DuplicatePair]:
        if not response:
            return []
        
        if "NO DUPLICATES" in response.upper():
            return []
        
        pairs: list[DuplicatePair] = []
        pattern = r'DUPLICATE:\s*\[?(\d+)\]?\s*,\s*\[?(\d+)\]?'
        matches = re.findall(pattern, response, re.IGNORECASE)
        
        for match in matches:
            try:
                index_a = int(match[0])
                index_b = int(match[1])
                if 0 <= index_a <= max_index and 0 <= index_b <= max_index:
                    if index_a != index_b:
                        pairs.append(DuplicatePair(index_a=index_a, index_b=index_b))
            except (ValueError, IndexError):
                continue
        
        return pairs

    # =========================================================================
    # NEW: Batch Processing Methods
    # =========================================================================
    
    async def submit_vote_tasks(
        self,
        job_id: str,
        master_list: MasterList
    ) -> list[tuple[str, asyncio.Future]]:
        """
        Submit all voting tasks to the global batch queue.
        
        Args:
            job_id: The pipeline job ID
            master_list: The master list to analyze
            
        Returns:
            List of (model, future) tuples
        """
        if not self._submit_task_callback:
            raise RuntimeError("No submit_task callback configured")
        
        tasks: list[tuple[str, asyncio.Future]] = []
        prompt = self._build_similarity_prompt(master_list)
        
        logger.info(f"Submitting {len(self._slm_models)} similarity vote tasks")
        
        for model in self._slm_models:
            future = await self._submit_task_callback(
                job_id,
                model,
                prompt,
                1000,  # max_tokens (need room for multiple DUPLICATE lines)
                0.3    # temperature (lower for more consistent voting)
            )
            tasks.append((model, future))
        
        return tasks
    
    async def await_vote_results(
        self,
        tasks: list[tuple[str, asyncio.Future]],
        master_list: MasterList
    ) -> list[DuplicatePair]:
        """
        Wait for all voting futures and collect votes.
        
        Args:
            tasks: List of (model, future) from submit_vote_tasks
            master_list: The master list (for max_index)
            
        Returns:
            List of DuplicatePair with vote counts
        """
        max_index = len(master_list.items) - 1 if master_list.items else 0
        vote_counts: dict[tuple[int, int], int] = {}
        
        logger.info(f"Waiting for {len(tasks)} similarity vote tasks...")
        
        for model, future in tasks:
            try:
                response = await future
                pairs = self._parse_duplicate_pairs(response, max_index)
                
                for pair in pairs:
                    key = pair.normalized()
                    vote_counts[key] = vote_counts.get(key, 0) + 1
                
                logger.debug(f"Model '{model}' identified {len(pairs)} duplicate pairs")
                
            except Exception as e:
                logger.error(f"Similarity vote failed for model '{model}': {e}")
        
        result: list[DuplicatePair] = []
        for (index_a, index_b), votes in vote_counts.items():
            result.append(DuplicatePair(index_a=index_a, index_b=index_b, votes=votes))
        
        logger.info(f"Similarity voting complete: {len(result)} unique pairs identified")
        return result
    
    async def deduplicate_batch(self, job_id: str, master_list: MasterList) -> DeduplicatedList:
        """
        Deduplicate using batch queue (preferred method for multi-job scenarios).
        
        Args:
            job_id: The pipeline job ID
            master_list: The master list to deduplicate
            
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
        
        tasks = await self.submit_vote_tasks(job_id, master_list)
        pairs = await self.await_vote_results(tasks, master_list)
        return self.merge(master_list, pairs)

    # =========================================================================
    # LEGACY: Serial Processing Methods
    # =========================================================================
    
    async def _get_votes_from_model(self, model: str, master_list: MasterList) -> list[DuplicatePair]:
        """Legacy: Get votes from a single model using serial callback."""
        if not self._generate_callback:
            logger.warning(f"No generate callback set, skipping model '{model}'")
            return []
        
        prompt = self._build_similarity_prompt(master_list)
        max_index = len(master_list.items) - 1 if master_list.items else 0
        
        try:
            response = await self._generate_callback(model, prompt)
            pairs = self._parse_duplicate_pairs(response, max_index)
            logger.debug(f"Model '{model}' identified {len(pairs)} duplicate pairs")
            return pairs
        except Exception as e:
            logger.error(f"Similarity vote failed for model '{model}': {e}")
            return []
    
    async def vote(self, master_list: MasterList) -> list[DuplicatePair]:
        """Legacy: Run SLMs to identify duplicate pairs using serial processing."""
        if not master_list.items:
            return []
        
        logger.info(
            f"Starting similarity voting with {len(self._slm_models)} models "
            f"on {len(master_list.items)} items"
        )
        
        vote_counts: dict[tuple[int, int], int] = {}
        
        for model in self._slm_models:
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
        
        result: list[DuplicatePair] = []
        for (index_a, index_b), votes in vote_counts.items():
            result.append(DuplicatePair(index_a=index_a, index_b=index_b, votes=votes))
        
        logger.info(f"Similarity voting complete: {len(result)} unique pairs identified")
        return result

    def _select_more_detailed(self, item_a: MasterListItem, item_b: MasterListItem) -> MasterListItem:
        """Select the more detailed item from a pair."""
        len_a = len(item_a.content)
        len_b = len(item_b.content)
        
        if len_a > len_b:
            return item_a
        elif len_b > len_a:
            return item_b
        
        if item_a.index <= item_b.index:
            return item_a
        return item_b
    
    def merge(self, master_list: MasterList, pairs: list[DuplicatePair]) -> DeduplicatedList:
        """Merge duplicates, keeping most detailed version."""
        if not master_list.items:
            return DeduplicatedList(
                items=[],
                merge_history=[],
                original_count=0,
                bridge=master_list.bridge
            )
        
        valid_pairs = [p for p in pairs if p.votes >= self._consensus_threshold]
        
        logger.info(
            f"Merging {len(valid_pairs)} pairs that meet threshold "
            f"(threshold={self._consensus_threshold})"
        )
        
        items_by_index: dict[int, MasterListItem] = {
            item.index: item for item in master_list.items
        }
        
        merged_away: set[int] = set()
        merge_history: list[MergeRecord] = []
        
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
        
        for pair in valid_pairs:
            if pair.index_a in items_by_index and pair.index_b in items_by_index:
                union(pair.index_a, pair.index_b)
        
        groups: dict[int, list[int]] = {}
        for idx in items_by_index:
            root = find(idx)
            if root not in groups:
                groups[root] = []
            groups[root].append(idx)
        
        deduplicated_items: list[MasterListItem] = []
        new_index = 0
        
        for root, group_indices in sorted(groups.items()):
            kept_item = items_by_index[root]
            
            new_item = MasterListItem(
                index=new_index,
                content=kept_item.content,
                source_model=kept_item.source_model,
                source_chunk=kept_item.source_chunk
            )
            deduplicated_items.append(new_item)
            new_index += 1
            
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
        """Legacy: Vote and merge in one call using serial processing."""
        pairs = await self.vote(master_list)
        return self.merge(master_list, pairs)


def create_similarity_vote_system(
    slm_models: list[str],
    consensus_threshold: int = 2
) -> SimilarityVoteSystem:
    return SimilarityVoteSystem(
        slm_models=slm_models,
        consensus_threshold=consensus_threshold
    )
