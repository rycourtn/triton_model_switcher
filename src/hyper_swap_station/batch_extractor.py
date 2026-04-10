"""
Batch Extractor Module

Coordinates multi-model extraction with Bridge context filtering.
Designed for model-centric batch processing - submits all tasks to
the global queue and awaits futures.
"""

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, Awaitable

from .chunker import Chunk
from .prompt_loader import get_extraction_prompt

logger = logging.getLogger(__name__)


@dataclass
class ExtractionResult:
    """Result of extracting key points from a single chunk with one model."""
    chunk_index: int
    model: str
    points: list[str]
    timestamp: datetime = field(default_factory=datetime.now)


@dataclass
class MasterListItem:
    """A single item in the master list with full provenance."""
    index: int
    content: str
    source_model: str
    source_chunk: int


@dataclass
class MasterList:
    """Combined list of all extracted points from all models."""
    items: list[MasterListItem]
    bridge: str
    models_used: list[str] = field(default_factory=list)
    total_chunks: int = 0
    extraction_time_s: float = 0.0
    
    def __len__(self) -> int:
        return len(self.items)
    
    def get_items_by_model(self, model: str) -> list[MasterListItem]:
        return [item for item in self.items if item.source_model == model]
    
    def get_items_by_chunk(self, chunk_index: int) -> list[MasterListItem]:
        return [item for item in self.items if item.source_chunk == chunk_index]


class BatchExtractor:
    """
    Batch extractor for model-centric processing.
    
    Submits ALL extraction tasks to the global queue immediately,
    then awaits all futures before returning results.
    """

    def __init__(
        self,
        models: list[str],
        bridge: str,
        prompt_template: Optional[str] = None
    ):
        if not models:
            raise ValueError("At least one model must be specified")
        if not bridge or not bridge.strip():
            raise ValueError("Bridge context must be provided")
        
        self._models = list(models)
        self._bridge = bridge.strip()
        self._prompt_template = prompt_template or get_extraction_prompt()
        
        # Callback to submit tasks to the global batch queue
        # Signature: (job_id, model, prompt, max_tokens, temperature) -> Future
        self._submit_task_callback: Optional[Callable[
            [str, str, str, int, float], Awaitable[asyncio.Future]
        ]] = None
    
    @property
    def models(self) -> list[str]:
        return self._models.copy()
    
    @property
    def bridge(self) -> str:
        return self._bridge
    
    def set_submit_callback(
        self,
        submit_task: Callable[[str, str, str, int, float], Awaitable[asyncio.Future]]
    ) -> None:
        """
        Set the callback for submitting tasks to the batch queue.
        
        Args:
            submit_task: Async function (job_id, model, prompt, max_tokens, temp) -> Future
        """
        self._submit_task_callback = submit_task
    
    def build_extraction_prompt(self, chunk: Chunk) -> str:
        """Build the extraction prompt for a chunk."""
        return self._prompt_template.format(
            bridge=self._bridge,
            chunk_content=chunk.content
        )

    def parse_extraction_response(self, response: str, prompt: str = "") -> list[str]:
        """Parse the model response into a list of strings."""
        if not response:
            return []
        
        # Strip prompt echo if present
        if prompt and response.startswith(prompt):
            response = response[len(prompt):].strip()
        
        points: list[str] = []
        seen: set[str] = set()
        
        # Find the LAST JSON array in response (models may echo prompt)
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
                        if isinstance(item, str) and len(item.strip()) >= 5:
                            point = item.strip()
                            normalized = point.lower()
                            if normalized not in seen:
                                seen.add(normalized)
                                points.append(point)
                    if points:
                        logger.info(f"Parsed {len(points)} points from JSON array")
                        return points
            except json.JSONDecodeError as e:
                logger.debug(f"JSON parse failed: {e}")
        
        # Check for "no results" responses
        lower_response = response.lower()
        if "no relevant points" in lower_response or "no points found" in lower_response:
            return []
        
        # Fallback: parse bullet points
        lines = response.split('\n')
        for line in lines:
            line = line.strip()
            if not line:
                continue
            
            point = None
            if line.startswith('-') or line.startswith('*'):
                point = line[1:].strip()
            elif len(line) > 2 and line[0].isdigit() and line[1] in '.):':
                point = line[2:].strip()
            
            if point and len(point) >= 10:
                normalized = point.lower()
                if normalized not in seen:
                    seen.add(normalized)
                    points.append(point)
        
        if points:
            logger.info(f"Parsed {len(points)} points from bullet points")
        
        return points


    async def extract(self, job_id: str, chunks: list[Chunk]) -> MasterList:
        """
        Extract key points from all chunks using all models.
        
        Submits ALL tasks to the global queue immediately, then awaits
        all futures before building the master list.
        
        Args:
            job_id: The pipeline job ID
            chunks: List of chunks to extract from
            
        Returns:
            MasterList with all extracted points and provenance
        """
        if not chunks:
            return MasterList(
                items=[],
                bridge=self._bridge,
                models_used=self._models.copy()
            )
        
        if not self._submit_task_callback:
            raise RuntimeError("No submit_task callback configured - call set_submit_callback() first")
        
        start_time = datetime.now()
        
        # Submit ALL tasks to the queue
        # Each task is (model, chunk_index, future)
        tasks: list[tuple[str, int, asyncio.Future]] = []
        
        total_tasks = len(self._models) * len(chunks)
        logger.info(
            f"Submitting {total_tasks} extraction tasks "
            f"({len(self._models)} models × {len(chunks)} chunks)"
        )
        
        for model in self._models:
            for chunk in chunks:
                prompt = self.build_extraction_prompt(chunk)
                future = await self._submit_task_callback(
                    job_id,
                    model,
                    prompt,
                    500,  # max_tokens
                    0.7   # temperature
                )
                tasks.append((model, chunk.index, future))
        
        logger.info(f"Submitted {len(tasks)} tasks, awaiting results...")
        
        # Build chunk lookup for prompt reconstruction
        chunk_by_index = {c.index: c for c in chunks}
        
        # Await all futures and collect results
        all_results: list[ExtractionResult] = []
        
        for model, chunk_index, future in tasks:
            try:
                response = await future
                prompt = self.build_extraction_prompt(chunk_by_index[chunk_index])
                points = self.parse_extraction_response(response, prompt)
                
                all_results.append(ExtractionResult(
                    chunk_index=chunk_index,
                    model=model,
                    points=points
                ))
                
            except Exception as e:
                logger.error(f"Extraction failed for model '{model}' chunk {chunk_index}: {e}")
                all_results.append(ExtractionResult(
                    chunk_index=chunk_index,
                    model=model,
                    points=[]
                ))
        
        # Build master list
        extraction_time = (datetime.now() - start_time).total_seconds()
        master_list = self._build_master_list(all_results, extraction_time)
        
        logger.info(
            f"Extraction complete: {len(master_list.items)} points "
            f"from {len(tasks)} tasks in {extraction_time:.2f}s"
        )
        
        return master_list
    
    def _build_master_list(
        self,
        all_results: list[ExtractionResult],
        extraction_time: float
    ) -> MasterList:
        """Build master list from extraction results."""
        items: list[MasterListItem] = []
        item_index = 0
        chunk_indices = set()
        
        for result in all_results:
            chunk_indices.add(result.chunk_index)
            for point in result.points:
                items.append(MasterListItem(
                    index=item_index,
                    content=point,
                    source_model=result.model,
                    source_chunk=result.chunk_index
                ))
                item_index += 1
        
        return MasterList(
            items=items,
            bridge=self._bridge,
            models_used=self._models.copy(),
            total_chunks=len(chunk_indices),
            extraction_time_s=extraction_time
        )


def create_batch_extractor(
    models: list[str],
    bridge: str,
    prompt_template: Optional[str] = None
) -> BatchExtractor:
    """Factory function to create a BatchExtractor."""
    return BatchExtractor(
        models=models,
        bridge=bridge,
        prompt_template=prompt_template
    )
