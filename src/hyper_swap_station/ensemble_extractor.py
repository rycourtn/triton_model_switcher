"""
Ensemble Extractor Module

Coordinates multi-model extraction with Bridge context filtering.
"""

import json
import logging
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional, Callable, Awaitable

from .chunker import Chunk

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


class EnsembleExtractor:
    """Coordinate multi-model extraction with Bridge context."""
    
    DEFAULT_PROMPT_TEMPLATE = """Extract descriptive tags from the text below that are relevant to the given context.
Return ONLY a JSON array of tag strings, nothing else.

Context: {bridge}

Text: {chunk_content}

Output format: ["tag 1", "tag 2", ...]

JSON array:"""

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
        self._prompt_template = prompt_template or self.DEFAULT_PROMPT_TEMPLATE
        self._swap_model_callback: Optional[Callable[[str], Awaitable[bool]]] = None
        self._generate_callback: Optional[Callable[[str, str], Awaitable[str]]] = None
        self._current_model: Optional[str] = None
        self._extraction_results: list[ExtractionResult] = []
    
    @property
    def models(self) -> list[str]:
        return self._models.copy()
    
    @property
    def bridge(self) -> str:
        return self._bridge
    
    @property
    def current_model(self) -> Optional[str]:
        return self._current_model
    
    def set_callbacks(
        self,
        swap_model: Optional[Callable[[str], Awaitable[bool]]] = None,
        generate: Optional[Callable[[str, str], Awaitable[str]]] = None
    ) -> None:
        if swap_model is not None:
            self._swap_model_callback = swap_model
        if generate is not None:
            self._generate_callback = generate
    
    def build_extraction_prompt(self, chunk: Chunk) -> str:
        return self._prompt_template.format(
            bridge=self._bridge,
            chunk_content=chunk.content
        )

    def parse_extraction_response(self, response: str, prompt: str = "") -> list[str]:
        """Parse the model response into a list of strings."""
        if not response:
            return []
        
        if prompt and response.startswith(prompt):
            response = response[len(prompt):].strip()
        
        points: list[str] = []
        seen: set[str] = set()
        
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
                        break
        
        lower_response = response.lower()
        if "no relevant points" in lower_response or "no points found" in lower_response:
            return []
        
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

    async def _swap_to_model(self, model: str) -> bool:
        if self._current_model == model:
            return True
        
        logger.info(f"Swapping from '{self._current_model}' to '{model}'")
        
        if self._swap_model_callback:
            success = await self._swap_model_callback(model)
            if not success:
                logger.error(f"Failed to swap to model '{model}'")
                return False
        
        self._current_model = model
        logger.info(f"Swapped to model '{model}'")
        return True
    
    async def _extract_from_chunk(self, chunk: Chunk, model: str) -> ExtractionResult:
        prompt = self.build_extraction_prompt(chunk)
        
        points: list[str] = []
        if self._generate_callback:
            try:
                logger.info(f"Calling generate for chunk {chunk.index} with model '{model}'")
                response = await self._generate_callback(model, prompt)
                logger.info(f"Got response from '{model}': {len(response)} chars")
                points = self.parse_extraction_response(response, prompt)
                logger.info(f"Extracted {len(points)} points from chunk {chunk.index}")
            except Exception as e:
                logger.error(f"Extraction failed for chunk {chunk.index}: {e}")
        else:
            logger.warning("No generate callback set!")
        
        return ExtractionResult(chunk_index=chunk.index, model=model, points=points)
    
    async def _extract_all_chunks_with_model(self, chunks: list[Chunk], model: str) -> list[ExtractionResult]:
        results: list[ExtractionResult] = []
        for chunk in chunks:
            result = await self._extract_from_chunk(chunk, model)
            results.append(result)
        total_points = sum(len(r.points) for r in results)
        logger.info(f"Model '{model}' extracted {total_points} points from {len(chunks)} chunks")
        return results

    def _build_master_list(self, all_results: list[ExtractionResult], extraction_time: float) -> MasterList:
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
    
    async def extract(self, chunks: list[Chunk]) -> MasterList:
        if not chunks:
            return MasterList(items=[], bridge=self._bridge, models_used=self._models.copy())
        
        start_time = datetime.now()
        all_results: list[ExtractionResult] = []
        
        logger.info(f"Starting extraction with {len(self._models)} models on {len(chunks)} chunks")
        
        for model in self._models:
            if not await self._swap_to_model(model):
                logger.warning(f"Skipping model '{model}' due to swap failure")
                continue
            results = await self._extract_all_chunks_with_model(chunks, model)
            all_results.extend(results)
        
        extraction_time = (datetime.now() - start_time).total_seconds()
        master_list = self._build_master_list(all_results, extraction_time)
        
        logger.info(f"Extraction complete: {len(master_list.items)} points in {extraction_time:.2f}s")
        return master_list
    
    def reset(self) -> None:
        self._current_model = None
        self._extraction_results.clear()


def create_ensemble_extractor(
    models: list[str],
    bridge: str,
    prompt_template: Optional[str] = None
) -> EnsembleExtractor:
    return EnsembleExtractor(models=models, bridge=bridge, prompt_template=prompt_template)
