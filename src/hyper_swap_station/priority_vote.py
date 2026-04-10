"""
Priority Vote System Module

Multi-model voting system for relevance filtering.
Each model votes on whether items are relevant to the Bridge context.
Items meeting the vote threshold are included in the final list.

Updated for Model-Centric Batch Processing:
- Fires off ALL voting requests to the global queue immediately
- Each request gets a future that resolves when that model processes it
- Job waits for all futures to complete before proceeding

Requirements: 4.1 - Present deduplicated list to configured ranking models
Requirements: 4.2 - Prompt each model to vote on item relevance
Requirements: 4.3 - Return list of items meeting vote threshold
Requirements: 4.4 - Configurable vote threshold (default 3)
Requirements: 4.5 - Return deduplicated list with error indicator on failure
"""

import asyncio
import logging
import re
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, Awaitable

from .similarity_vote import DeduplicatedList, MasterListItem
from .prompt_loader import get_priority_vote_prompt

logger = logging.getLogger(__name__)


@dataclass
class RankedItem:
    """A single item with voting information."""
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
    """Result of the priority voting process."""
    items: list[RankedItem]
    bridge: str
    requested_top_n: int = 20
    ranking_model: str = ""
    ranking_models: list[str] = field(default_factory=list)
    vote_threshold: int = 3
    ranking_time_s: float = 0.0
    error: Optional[str] = None
    
    def __len__(self) -> int:
        return len(self.items)
    
    @property
    def has_error(self) -> bool:
        return self.error is not None
    
    def get_top(self, n: int) -> list[RankedItem]:
        return self.items[:n]


class PriorityVoteSystem:
    """
    Multi-model voting system for relevance filtering.
    
    Updated for batch processing:
    - submit_vote_tasks(): Fire off all tasks to global queue, return futures
    - await_vote_results(): Wait for all futures and tally votes
    - rank_batch(): Convenience method that does both
    """

    def __init__(
        self,
        ranking_model: str = "",
        ranking_models: Optional[list[str]] = None,
        default_top_n: int = 20,
        vote_threshold: int = 3
    ):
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
        
        # Legacy callbacks
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str], Awaitable[str]]] = None
        
        # New batch queue callback
        self._submit_task_callback: Optional[Callable[[str, str, str, int, float], Awaitable[asyncio.Future]]] = None
        
        self._prompt_template = get_priority_vote_prompt()
    
    @property
    def ranking_model(self) -> str:
        return self._ranking_models[0] if self._ranking_models else ""
    
    @property
    def ranking_models(self) -> list[str]:
        return self._ranking_models.copy()
    
    @property
    def default_top_n(self) -> int:
        return self._default_top_n
    
    @property
    def vote_threshold(self) -> int:
        return self._vote_threshold
    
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

    def _build_items_list(self, items: list[MasterListItem]) -> str:
        lines = []
        for item in items:
            lines.append(f"[{item.index}] {item.content}")
        return "\n".join(lines)
    
    def _build_voting_prompt(self, items: list[MasterListItem], bridge: str) -> str:
        items_list = self._build_items_list(items)
        prompt = self._prompt_template.format(bridge=bridge, items_list=items_list)
        logger.info(f"=== PRIORITY VOTE PROMPT ===\n{prompt}\n=== END PROMPT ==="[:2000])
        return prompt
    
    def _parse_vote_response(self, response: str, max_index: int) -> list[int]:
        logger.info(f"=== RAW MODEL RESPONSE ===\n{response}\n=== END RESPONSE ===")
        if not response:
            return []
        
        voted_indices: list[int] = []
        
        # Find the LAST JSON array in response (models may echo prompt containing [0], [1], etc.)
        last_bracket_start = -1
        last_bracket_end = -1
        search_start = 0
        while True:
            bracket_start = response.find('[', search_start)
            if bracket_start == -1:
                break
            depth = 0
            found_end = False
            for i, char in enumerate(response[bracket_start:], bracket_start):
                if char == '[':
                    depth += 1
                elif char == ']':
                    depth -= 1
                    if depth == 0:
                        last_bracket_start = bracket_start
                        last_bracket_end = i
                        search_start = i + 1
                        found_end = True
                        break
            if not found_end:
                break
        
        if last_bracket_start != -1:
            try:
                json_str = response[last_bracket_start:last_bracket_end+1]
                parsed = json.loads(json_str)
                if isinstance(parsed, list):
                    for item in parsed:
                        if isinstance(item, int) and 0 <= item <= max_index:
                            if item not in voted_indices:
                                voted_indices.append(item)
            except json.JSONDecodeError:
                pass
        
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

    # =========================================================================
    # NEW: Batch Processing Methods
    # =========================================================================
    
    async def submit_vote_tasks(
        self,
        job_id: str,
        items: DeduplicatedList,
        bridge: str
    ) -> list[tuple[str, asyncio.Future]]:
        """
        Submit all ranking vote tasks to the global batch queue.
        
        Args:
            job_id: The pipeline job ID
            items: The deduplicated list to rank
            bridge: The Bridge context
            
        Returns:
            List of (model, future) tuples
        """
        if not self._submit_task_callback:
            raise RuntimeError("No submit_task callback configured")
        
        tasks: list[tuple[str, asyncio.Future]] = []
        prompt = self._build_voting_prompt(items.items, bridge)
        
        logger.info(f"Submitting {len(self._ranking_models)} priority vote tasks")
        
        for model in self._ranking_models:
            future = await self._submit_task_callback(
                job_id,
                model,
                prompt,
                500,   # max_tokens
                0.3    # temperature (lower for consistent voting)
            )
            tasks.append((model, future))
        
        return tasks
    
    async def await_vote_results(
        self,
        tasks: list[tuple[str, asyncio.Future]],
        items: DeduplicatedList,
        bridge: str,
        top_n: int
    ) -> RankedList:
        """
        Wait for all voting futures and build the ranked list.
        
        Args:
            tasks: List of (model, future) from submit_vote_tasks
            items: The deduplicated list
            bridge: The Bridge context
            top_n: Maximum items to return
            
        Returns:
            RankedList with items meeting vote threshold
        """
        start_time = datetime.now()
        max_index = max(item.index for item in items.items) if items.items else 0
        
        # Track votes per item
        vote_counts: dict[int, dict] = {
            item.index: {"count": 0, "voted_by": []}
            for item in items.items
        }
        
        logger.info(f"Waiting for {len(tasks)} priority vote tasks...")
        
        for model, future in tasks:
            try:
                response = await future
                votes = self._parse_vote_response(response, max_index)
                
                for idx in votes:
                    if idx in vote_counts:
                        vote_counts[idx]["count"] += 1
                        vote_counts[idx]["voted_by"].append(model)
                
                logger.info(f"Model '{model}' voted for {len(votes)} items")
                
            except Exception as e:
                logger.error(f"Priority vote failed for model '{model}': {e}")
        
        # Build ranked list
        items_by_index: dict[int, MasterListItem] = {
            item.index: item for item in items.items
        }
        
        ranked_items: list[RankedItem] = []
        total_models = len(self._ranking_models)
        
        for idx, vote_info in vote_counts.items():
            if vote_info["count"] >= self._vote_threshold:
                item = items_by_index[idx]
                ranked_items.append(RankedItem(
                    content=item.content,
                    rank=0,
                    relevance_score=vote_info["count"] / total_models if total_models > 0 else 0.0,
                    original_index=idx,
                    source_model=item.source_model,
                    source_chunk=item.source_chunk,
                    vote_count=vote_info["count"],
                    voted_by=vote_info["voted_by"]
                ))
        
        # Sort by vote count (descending), then by original index
        ranked_items.sort(key=lambda x: (-x.vote_count, x.original_index))
        
        # Assign ranks and limit
        for i, item in enumerate(ranked_items[:top_n]):
            item.rank = i + 1
        
        ranked_items = ranked_items[:top_n]
        ranking_time = (datetime.now() - start_time).total_seconds()
        
        logger.info(
            f"Priority voting complete: {len(ranked_items)} items met threshold "
            f"({self._vote_threshold}+ votes) in {ranking_time:.2f}s"
        )
        
        return RankedList(
            items=ranked_items,
            bridge=bridge,
            requested_top_n=top_n,
            ranking_model=self.ranking_model,
            ranking_models=self._ranking_models,
            vote_threshold=self._vote_threshold,
            ranking_time_s=ranking_time
        )
    
    async def rank_batch(
        self,
        job_id: str,
        items: DeduplicatedList,
        bridge: str,
        top_n: Optional[int] = None
    ) -> RankedList:
        """
        Rank using batch queue (preferred method for multi-job scenarios).
        
        Args:
            job_id: The pipeline job ID
            items: The deduplicated list to rank
            bridge: The Bridge context
            top_n: Maximum items to return
            
        Returns:
            RankedList with items meeting vote threshold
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
        
        tasks = await self.submit_vote_tasks(job_id, items, bridge)
        return await self.await_vote_results(tasks, items, bridge, effective_top_n)

    # =========================================================================
    # LEGACY: Serial Processing Methods
    # =========================================================================
    
    async def _get_votes_from_model(
        self,
        model: str,
        items: list[MasterListItem],
        bridge: str
    ) -> list[int]:
        """Legacy: Get votes from a single model using serial callback."""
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
        """Legacy: Rank using serial model swapping."""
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
        
        vote_counts: dict[int, dict] = {
            item.index: {"count": 0, "voted_by": []}
            for item in items.items
        }
        
        for model in self._ranking_models:
            if self._swap_model_callback:
                try:
                    await self._swap_model_callback(model)
                except Exception as e:
                    logger.warning(f"Failed to swap to model '{model}': {e}")
                    continue
            
            votes = await self._get_votes_from_model(model, items.items, bridge)
            
            for idx in votes:
                if idx in vote_counts:
                    vote_counts[idx]["count"] += 1
                    vote_counts[idx]["voted_by"].append(model)
        
        items_by_index: dict[int, MasterListItem] = {
            item.index: item for item in items.items
        }
        
        ranked_items: list[RankedItem] = []
        total_models = len(self._ranking_models)
        
        for idx, vote_info in vote_counts.items():
            if vote_info["count"] >= self._vote_threshold:
                item = items_by_index[idx]
                ranked_items.append(RankedItem(
                    content=item.content,
                    rank=0,
                    relevance_score=vote_info["count"] / total_models if total_models > 0 else 0.0,
                    original_index=idx,
                    source_model=item.source_model,
                    source_chunk=item.source_chunk,
                    vote_count=vote_info["count"],
                    voted_by=vote_info["voted_by"]
                ))
        
        ranked_items.sort(key=lambda x: (-x.vote_count, x.original_index))
        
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
    return PriorityVoteSystem(
        ranking_model=ranking_model,
        ranking_models=ranking_models,
        default_top_n=default_top_n,
        vote_threshold=vote_threshold
    )
