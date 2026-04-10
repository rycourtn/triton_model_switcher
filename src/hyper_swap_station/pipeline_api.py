"""
Pipeline API Module

Job submission and status tracking for the Ensemble Document Pipeline.
Provides REST endpoints for submitting document processing jobs,
checking job status, and retrieving results.

Updated for Model-Centric Batch Processing:
- Multiple jobs can run in parallel
- All inference requests are batched by model in a global queue
- The batch scheduler loads each model once and drains all its tasks
- Jobs await their specific futures and proceed when ready

Requirements: 9.1 - Accept document content, Bridge context, and optional configuration
Requirements: 9.2 - Return a job ID for status polling
Requirements: 9.3 - Return current phase, progress percentage, and partial results
Requirements: 9.4 - Return ranked list with full provenance information
Requirements: 9.5 - Return error details and any partial results on failure
"""

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Any, Dict, List, Callable, Awaitable

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .chunker import Chunker, Chunk
from .batch_extractor import BatchExtractor, MasterList
from .ensemble_extractor import EnsembleExtractor  # For legacy PipelineJobManager
from .similarity_vote import SimilarityVoteSystem, DeduplicatedList
from .priority_vote import PriorityVoteSystem, RankedList, RankedItem
from .global_batch_queue import GlobalBatchQueue, global_batch_queue
from .database import JobRepository, init_database, DatabasePool

logger = logging.getLogger(__name__)


class JobPhase(str, Enum):
    """Phases of pipeline job execution."""
    PENDING = "pending"
    CHUNKING = "chunking"
    EXTRACTION = "extraction"
    DEDUPLICATION = "deduplication"
    RANKING = "ranking"
    COMPLETE = "complete"
    FAILED = "failed"


@dataclass
class PipelineStats:
    """Statistics about pipeline execution."""
    total_chunks: int = 0
    extraction_time_s: float = 0.0
    dedup_time_s: float = 0.0
    ranking_time_s: float = 0.0
    models_used: List[str] = field(default_factory=list)
    swaps_performed: int = 0
    tasks_submitted: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_chunks": self.total_chunks,
            "extraction_time_s": self.extraction_time_s,
            "dedup_time_s": self.dedup_time_s,
            "ranking_time_s": self.ranking_time_s,
            "models_used": self.models_used,
            "swaps_performed": self.swaps_performed,
            "tasks_submitted": self.tasks_submitted
        }


@dataclass
class JobSubmission:
    """Job submission parameters."""
    document: str
    bridge: str
    extraction_models: List[str] = field(default_factory=list)
    slm_models: List[str] = field(default_factory=list)
    ranking_models: List[str] = field(default_factory=lambda: [
        "mistral_bls", "Qwen2_5_7B_Instruct_bls", "gemma_2_9b_it_bls", "Phi_3_small_8k_instruct_bls"
    ])
    vote_threshold: int = 3
    top_n: int = 20
    chunk_size: int = 2000
    chunk_overlap: int = 200
    items: Optional[List[str]] = None  # Pre-extracted items for ranking-only mode
    callback_url: Optional[str] = None  # URL to send results when job completes


@dataclass
class JobStatus:
    """Current status of a pipeline job."""
    job_id: str
    phase: JobPhase
    progress: float
    partial_results: Optional[List[str]] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "phase": self.phase.value,
            "progress": self.progress,
            "partial_results": self.partial_results,
            "error": self.error
        }


@dataclass
class JobResult:
    """Final result of a completed pipeline job."""
    job_id: str
    ranked_items: List[RankedItem]
    stats: PipelineStats
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "job_id": self.job_id,
            "ranked_items": [
                {
                    "content": item.content,
                    "rank": item.rank,
                    "relevance_score": item.relevance_score,
                    "original_index": item.original_index,
                    "source_model": item.source_model,
                    "source_chunk": item.source_chunk,
                    "vote_count": item.vote_count,
                    "voted_by": item.voted_by
                }
                for item in self.ranked_items
            ],
            "stats": self.stats.to_dict()
        }


# Pydantic models for API request/response validation

class JobSubmissionRequest(BaseModel):
    """Request model for job submission.
    
    Two modes:
    1. Full pipeline: provide 'document' + extraction_models + slm_models + ranking_models
    2. Ranking only: provide 'items' (list of strings) + ranking_models, leave extraction_models and slm_models empty
    """
    document: Optional[str] = Field(default=None, description="Document content to process (for full pipeline)")
    items: Optional[List[str]] = Field(default=None, description="Pre-extracted items to rank (skips extraction/dedup)")
    bridge: str = Field(..., description="Bridge context for relevance filtering")
    extraction_models: List[str] = Field(
        default=[],
        description="Models to use for extraction (empty = skip extraction)"
    )
    slm_models: List[str] = Field(
        default=[],
        description="SLM models for deduplication voting (empty = skip dedup)"
    )
    ranking_models: List[str] = Field(
        default=["mistral_bls", "Qwen2_5_7B_Instruct_bls", "gemma_2_9b_it_bls", "Phi_3_small_8k_instruct_bls"],
        description="Models for priority voting (each votes on relevance)"
    )
    vote_threshold: int = Field(default=3, ge=1, le=10)
    top_n: int = Field(default=20, ge=1, le=100)
    chunk_size: int = Field(default=2000, ge=100, le=10000)
    chunk_overlap: int = Field(default=200, ge=0, le=1000)
    callback_url: Optional[str] = Field(default=None, description="URL to send results when job completes")


class JobSubmissionResponse(BaseModel):
    """Response model for job submission."""
    job_id: str = Field(..., description="Unique job identifier for status polling")
    message: str = Field(..., description="Status message")


class JobStatusResponse(BaseModel):
    """Response model for job status."""
    job_id: str
    phase: str
    progress: float = Field(..., ge=0.0, le=1.0)
    partial_results: Optional[List[str]] = None
    error: Optional[str] = None


class RankedItemResponse(BaseModel):
    """Response model for a single ranked item."""
    content: str
    rank: int
    relevance_score: float
    original_index: int
    source_model: str
    source_chunk: int
    vote_count: int = 0
    voted_by: List[str] = Field(default_factory=list)


class PipelineStatsResponse(BaseModel):
    """Response model for pipeline statistics."""
    total_chunks: int
    extraction_time_s: float
    dedup_time_s: float
    ranking_time_s: float
    models_used: List[str]
    swaps_performed: int
    tasks_submitted: int = 0


class JobResultResponse(BaseModel):
    """Response model for job results."""
    job_id: str
    ranked_items: List[RankedItemResponse]
    stats: PipelineStatsResponse


class PipelineJob:
    """Internal representation of a pipeline job with execution state."""
    
    def __init__(self, job_id: str, submission: JobSubmission):
        self.job_id = job_id
        self.submission = submission
        self.phase = JobPhase.PENDING
        self.progress = 0.0
        self.error: Optional[str] = None
        self.created_at = datetime.now()
        self.started_at: Optional[datetime] = None
        self.completed_at: Optional[datetime] = None
        
        # Intermediate results
        self.chunks: List[Chunk] = []
        self.master_list: Optional[MasterList] = None
        self.deduplicated_list: Optional[DeduplicatedList] = None
        self.ranked_list: Optional[RankedList] = None
        
        # Statistics
        self.stats = PipelineStats()
        self._swap_count = 0
    
    def get_status(self) -> JobStatus:
        partial_results = None
        if self.master_list and self.phase in (
            JobPhase.EXTRACTION, JobPhase.DEDUPLICATION, 
            JobPhase.RANKING, JobPhase.FAILED
        ):
            partial_results = [item.content for item in self.master_list.items[:10]]
        elif self.deduplicated_list and self.phase in (JobPhase.RANKING, JobPhase.FAILED):
            partial_results = [item.content for item in self.deduplicated_list.items[:10]]
        
        return JobStatus(
            job_id=self.job_id,
            phase=self.phase,
            progress=self.progress,
            partial_results=partial_results,
            error=self.error
        )
    
    def get_result(self) -> Optional[JobResult]:
        if self.phase != JobPhase.COMPLETE or not self.ranked_list:
            return None
        return JobResult(job_id=self.job_id, ranked_items=self.ranked_list.items, stats=self.stats)
    
    def set_phase(self, phase: JobPhase, progress: float = 0.0) -> None:
        self.phase = phase
        self.progress = progress
        if phase == JobPhase.CHUNKING and not self.started_at:
            self.started_at = datetime.now()
        elif phase in (JobPhase.COMPLETE, JobPhase.FAILED):
            self.completed_at = datetime.now()
    
    def set_error(self, error: str) -> None:
        self.error = error
        self.phase = JobPhase.FAILED
        self.completed_at = datetime.now()
    
    def increment_swap_count(self) -> None:
        self._swap_count += 1
        self.stats.swaps_performed = self._swap_count


class BatchPipelineJobManager:
    """
    Model-centric batch job manager.
    
    Key difference from legacy PipelineJobManager:
    - Jobs submit ALL their inference tasks to a global queue immediately
    - Tasks are grouped by model in the queue
    - A separate BatchScheduler processes tasks model-by-model
    - Jobs await their specific futures and proceed when ready
    
    This allows 100 jobs to run in parallel efficiently:
    - Load Mistral once → process ALL Mistral tasks from ALL jobs → unload
    - Load Llama once → process ALL Llama tasks from ALL jobs → unload
    """
    
    def __init__(self, batch_queue: Optional[GlobalBatchQueue] = None):
        self._jobs: Dict[str, PipelineJob] = {}
        self._lock = asyncio.Lock()
        self._batch_queue = batch_queue or global_batch_queue
        
        # Legacy callbacks (for backward compatibility)
        self._swap_model_callback = None
        self._generate_callback = None
    
    def set_callbacks(self, swap_model=None, generate=None) -> None:
        """Set callbacks for legacy serial mode."""
        if swap_model is not None:
            self._swap_model_callback = swap_model
        if generate is not None:
            self._generate_callback = generate
    
    async def _submit_task_to_queue(
        self,
        job_id: str,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> asyncio.Future:
        """Submit a task to the global batch queue and return its future."""
        task = await self._batch_queue.submit(
            job_id=job_id,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return task.future
    
    async def submit_job(self, request: JobSubmissionRequest) -> str:
        """Submit a new pipeline job."""
        if not request.document or not request.document.strip():
            raise ValueError("Document content is required")
        if not request.bridge or not request.bridge.strip():
            raise ValueError("Bridge context is required")
        if request.chunk_overlap >= request.chunk_size:
            raise ValueError("Chunk overlap must be less than chunk size")
        
        job_id = str(uuid.uuid4())
        submission = JobSubmission(
            document=request.document,
            bridge=request.bridge,
            extraction_models=request.extraction_models,
            slm_models=request.slm_models,
            ranking_models=request.ranking_models,
            vote_threshold=request.vote_threshold,
            top_n=request.top_n,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        
        job = PipelineJob(job_id, submission)
        
        async with self._lock:
            self._jobs[job_id] = job
        
        # Start job execution in background
        asyncio.create_task(self._execute_job_batch(job_id))
        
        logger.info(f"Job {job_id} submitted for batch processing")
        return job_id
    
    async def get_job_status(self, job_id: str) -> JobStatus:
        async with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job {job_id} not found")
            return self._jobs[job_id].get_status()
    
    async def get_job_result(self, job_id: str) -> JobResult:
        async with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job {job_id} not found")
            
            job = self._jobs[job_id]
            if job.phase == JobPhase.FAILED:
                raise ValueError(f"Job failed: {job.error}")
            if job.phase != JobPhase.COMPLETE:
                raise ValueError(f"Job not complete, current phase: {job.phase.value}")
            
            result = job.get_result()
            if not result:
                raise ValueError("Job result not available")
            return result

    
    async def _execute_job_batch(self, job_id: str) -> None:
        """
        Execute a pipeline job using batch processing.
        
        Each phase submits tasks to the global queue and awaits futures.
        The BatchScheduler processes tasks model-by-model for efficiency.
        """
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
        
        try:
            # Phase 1: Chunking (local, no inference)
            await self._run_chunking_phase(job)
            
            # Phase 2: Extraction (batch - submit all tasks, await futures)
            await self._run_extraction_phase_batch(job)
            
            if not job.master_list or not job.master_list.items:
                raise ValueError("Extraction produced no items")
            
            logger.info(f"Job {job_id}: Extraction complete with {len(job.master_list.items)} items")
            
            # Phase 3: Deduplication (batch)
            await self._run_deduplication_phase_batch(job)
            
            if not job.deduplicated_list or not job.deduplicated_list.items:
                raise ValueError("Deduplication produced no items")
            
            logger.info(f"Job {job_id}: Deduplication complete with {len(job.deduplicated_list.items)} items")
            
            # Phase 4: Ranking (batch)
            await self._run_ranking_phase_batch(job)
            
            job.set_phase(JobPhase.COMPLETE, 1.0)
            logger.info(f"Job {job_id} completed successfully")
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.set_error(str(e))
    
    async def _run_chunking_phase(self, job: PipelineJob) -> None:
        """Execute the chunking phase (no inference needed)."""
        job.set_phase(JobPhase.CHUNKING, 0.0)
        
        chunker = Chunker(
            chunk_size=job.submission.chunk_size,
            overlap=job.submission.chunk_overlap
        )
        
        job.chunks = chunker.chunk(job.submission.document)
        job.stats.total_chunks = len(job.chunks)
        
        job.set_phase(JobPhase.CHUNKING, 1.0)
        logger.info(f"Job {job.job_id}: Chunking complete, {len(job.chunks)} chunks")
    
    async def _run_extraction_phase_batch(self, job: PipelineJob) -> None:
        """Execute extraction using batch queue."""
        job.set_phase(JobPhase.EXTRACTION, 0.0)
        start_time = datetime.now()
        
        extractor = BatchExtractor(
            models=job.submission.extraction_models,
            bridge=job.submission.bridge
        )
        
        # Set the batch queue callback
        extractor.set_submit_callback(self._submit_task_to_queue)
        
        # Use batch extraction (submits all tasks, awaits futures)
        job.master_list = await extractor.extract(job.job_id, job.chunks)
        
        job.stats.models_used = job.submission.extraction_models.copy()
        job.stats.extraction_time_s = (datetime.now() - start_time).total_seconds()
        job.stats.tasks_submitted += len(job.submission.extraction_models) * len(job.chunks)
        
        job.set_phase(JobPhase.EXTRACTION, 1.0)
        logger.info(f"Job {job.job_id}: Extraction complete, {len(job.master_list.items)} items")

    
    async def _run_deduplication_phase_batch(self, job: PipelineJob) -> None:
        """Execute deduplication using batch queue."""
        job.set_phase(JobPhase.DEDUPLICATION, 0.0)
        start_time = datetime.now()
        
        if not job.master_list:
            raise ValueError("No master list available for deduplication")
        
        similarity_system = SimilarityVoteSystem(slm_models=job.submission.slm_models)
        similarity_system.set_callbacks(submit_task=self._submit_task_to_queue)
        
        job.deduplicated_list = await similarity_system.deduplicate_batch(job.job_id, job.master_list)
        
        job.stats.models_used.extend(job.submission.slm_models)
        job.stats.dedup_time_s = (datetime.now() - start_time).total_seconds()
        job.stats.tasks_submitted += len(job.submission.slm_models)
        
        job.set_phase(JobPhase.DEDUPLICATION, 1.0)
        logger.info(f"Job {job.job_id}: Deduplication complete, {len(job.deduplicated_list.items)} items")
    
    async def _run_ranking_phase_batch(self, job: PipelineJob) -> None:
        """Execute ranking using batch queue."""
        job.set_phase(JobPhase.RANKING, 0.0)
        start_time = datetime.now()
        
        if not job.deduplicated_list:
            raise ValueError("No deduplicated list available for ranking")
        
        priority_system = PriorityVoteSystem(
            ranking_models=job.submission.ranking_models,
            default_top_n=job.submission.top_n,
            vote_threshold=job.submission.vote_threshold
        )
        priority_system.set_callbacks(submit_task=self._submit_task_to_queue)
        
        job.ranked_list = await priority_system.rank_batch(
            job_id=job.job_id,
            items=job.deduplicated_list,
            bridge=job.submission.bridge,
            top_n=job.submission.top_n
        )
        
        for model in job.submission.ranking_models:
            if model not in job.stats.models_used:
                job.stats.models_used.append(model)
        job.stats.ranking_time_s = (datetime.now() - start_time).total_seconds()
        job.stats.tasks_submitted += len(job.submission.ranking_models)
        
        job.set_phase(JobPhase.RANKING, 1.0)
        logger.info(
            f"Job {job.job_id}: Ranking complete, "
            f"{len(job.ranked_list.items)} items met threshold"
        )


class PostgresPipelineJobManager:
    """
    Postgres-backed job manager with persistence.
    
    Jobs are stored in PostgreSQL, surviving server restarts.
    In-memory cache is used for active jobs during processing.
    """
    
    def __init__(self, batch_queue: Optional[GlobalBatchQueue] = None):
        self._active_jobs: Dict[str, PipelineJob] = {}  # In-memory cache for running jobs
        self._lock = asyncio.Lock()
        self._batch_queue = batch_queue or global_batch_queue
        self._db_initialized = False
    
    async def _ensure_db(self):
        """Initialize database on first use."""
        if not self._db_initialized:
            await init_database()
            self._db_initialized = True
    
    async def submit_job(self, request: JobSubmissionRequest) -> str:
        """Submit a new pipeline job with Postgres persistence.
        
        Supports two modes:
        1. Full pipeline: document + extraction_models + slm_models + ranking_models
        2. Ranking only: items + ranking_models (extraction_models and slm_models empty)
        """
        await self._ensure_db()
        
        # Determine mode based on what's provided
        has_items = request.items and len(request.items) > 0
        has_document = request.document and request.document.strip()
        has_extraction = request.extraction_models and len(request.extraction_models) > 0
        has_dedup = request.slm_models and len(request.slm_models) > 0
        
        # Validate input combinations
        if not request.bridge or not request.bridge.strip():
            raise ValueError("Bridge context is required")
        
        if has_items:
            # Ranking-only mode: items provided
            if has_extraction or has_dedup:
                raise ValueError("When providing 'items', extraction_models and slm_models must be empty")
            if not request.ranking_models:
                raise ValueError("ranking_models is required")
            document = ""  # No document needed for ranking-only
        elif has_document:
            # Full pipeline mode
            if not has_extraction:
                raise ValueError("extraction_models is required when providing a document")
            if request.chunk_overlap >= request.chunk_size:
                raise ValueError("Chunk overlap must be less than chunk size")
            document = request.document
        else:
            raise ValueError("Must provide either 'document' (for full pipeline) or 'items' (for ranking only)")
        
        job_id = str(uuid.uuid4())
        
        # Persist to Postgres
        await JobRepository.create_job(
            job_id=job_id,
            document=document,
            bridge=request.bridge,
            extraction_models=request.extraction_models or [],
            slm_models=request.slm_models or [],
            ranking_models=request.ranking_models,
            vote_threshold=request.vote_threshold,
            top_n=request.top_n,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            callback_url=request.callback_url,
        )
        
        # Create in-memory job for processing
        submission = JobSubmission(
            document=document,
            bridge=request.bridge,
            extraction_models=request.extraction_models or [],
            slm_models=request.slm_models or [],
            ranking_models=request.ranking_models,
            vote_threshold=request.vote_threshold,
            top_n=request.top_n,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap,
            items=request.items,  # Pass through for ranking-only mode
            callback_url=request.callback_url,  # URL to send results when complete
        )
        job = PipelineJob(job_id, submission)
        
        async with self._lock:
            self._active_jobs[job_id] = job
        
        # Start job execution in background
        asyncio.create_task(self._execute_job_batch(job_id))
        
        mode = "ranking-only" if has_items else "full-pipeline"
        logger.info(f"Job {job_id} submitted with Postgres persistence ({mode})")
        return job_id
    
    async def get_job_status(self, job_id: str) -> JobStatus:
        """Get job status from memory (if active) or database."""
        await self._ensure_db()
        
        # Check in-memory cache first for active jobs
        async with self._lock:
            if job_id in self._active_jobs:
                return self._active_jobs[job_id].get_status()
        
        # Fall back to database for completed/historical jobs
        row = await JobRepository.get_job(job_id)
        if not row:
            raise KeyError(f"Job {job_id} not found")
        
        return JobStatus(
            job_id=str(row["job_id"]),
            phase=JobPhase(row["phase"]),
            progress=row["progress"],
            partial_results=None,  # Not stored in DB for completed jobs
            error=row["error"]
        )
    
    async def get_job_result(self, job_id: str) -> JobResult:
        """Get job result from memory (if active) or database."""
        await self._ensure_db()
        
        # Check in-memory cache first
        async with self._lock:
            if job_id in self._active_jobs:
                job = self._active_jobs[job_id]
                if job.phase == JobPhase.FAILED:
                    raise ValueError(f"Job failed: {job.error}")
                if job.phase != JobPhase.COMPLETE:
                    raise ValueError(f"Job not complete, current phase: {job.phase.value}")
                result = job.get_result()
                if result:
                    return result
        
        # Fall back to database
        row = await JobRepository.get_job(job_id)
        if not row:
            raise KeyError(f"Job {job_id} not found")
        
        if row["phase"] == "failed":
            raise ValueError(f"Job failed: {row['error']}")
        if row["phase"] != "complete":
            raise ValueError(f"Job not complete, current phase: {row['phase']}")
        
        if not row["results"]:
            raise ValueError("Job result not available")
        
        # Reconstruct result from JSONB (asyncpg returns JSONB as string)
        raw_results = row["results"]
        if isinstance(raw_results, str):
            results_data = json.loads(raw_results)
        elif isinstance(raw_results, dict):
            results_data = raw_results
        else:
            results_data = {}
        ranked_items = [
            RankedItem(
                content=item["content"],
                rank=item["rank"],
                relevance_score=item["relevance_score"],
                original_index=item["original_index"],
                source_model=item["source_model"],
                source_chunk=item["source_chunk"],
                vote_count=item.get("vote_count", 0),
                voted_by=item.get("voted_by", [])
            )
            for item in results_data.get("ranked_items", [])
        ]
        
        stats_data = results_data.get("stats", {})
        stats = PipelineStats(
            total_chunks=stats_data.get("total_chunks", 0),
            extraction_time_s=stats_data.get("extraction_time_s", 0.0),
            dedup_time_s=stats_data.get("dedup_time_s", 0.0),
            ranking_time_s=stats_data.get("ranking_time_s", 0.0),
            models_used=stats_data.get("models_used", []),
            swaps_performed=stats_data.get("swaps_performed", 0),
            tasks_submitted=stats_data.get("tasks_submitted", 0)
        )
        
        return JobResult(job_id=job_id, ranked_items=ranked_items, stats=stats)
    
    async def _send_callback(self, job_id: str, callback_url: str, payload: Dict[str, Any]) -> None:
        """Send results to the callback URL."""
        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                response = await client.post(
                    callback_url,
                    json=payload,
                    headers={"Content-Type": "application/json"}
                )
                if response.status_code >= 400:
                    logger.warning(f"Job {job_id}: Callback to {callback_url} returned {response.status_code}")
                else:
                    logger.info(f"Job {job_id}: Callback sent to {callback_url}")
        except Exception as e:
            logger.error(f"Job {job_id}: Failed to send callback to {callback_url}: {e}")
    
    async def _submit_task_to_queue(
        self,
        job_id: str,
        model: str,
        prompt: str,
        max_tokens: int,
        temperature: float
    ) -> asyncio.Future:
        """Submit a task to the global batch queue."""
        task = await self._batch_queue.submit(
            job_id=job_id,
            model=model,
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature
        )
        return task.future
    
    async def _execute_job_batch(self, job_id: str) -> None:
        """Execute a pipeline job with database persistence.
        
        Supports two modes:
        1. Full pipeline: chunking → extraction → deduplication → ranking
        2. Ranking only: convert items to DeduplicatedList → ranking
        """
        async with self._lock:
            job = self._active_jobs.get(job_id)
            if not job:
                return
        
        try:
            # Check if this is ranking-only mode
            is_ranking_only = (
                job.submission.items and 
                len(job.submission.items) > 0 and
                not job.submission.extraction_models
            )
            
            if is_ranking_only:
                # Ranking-only mode: convert items directly to DeduplicatedList
                logger.info(f"Job {job_id}: Running in ranking-only mode with {len(job.submission.items)} items")
                job.set_phase(JobPhase.RANKING, 0.0)
                job.started_at = datetime.now()
                
                # Convert string items to MasterListItem format
                from .batch_extractor import MasterListItem
                master_items = [
                    MasterListItem(
                        index=i,
                        content=text,
                        source_model="user_provided",
                        source_chunk=0
                    )
                    for i, text in enumerate(job.submission.items)
                ]
                
                # Create DeduplicatedList directly (no merge history since no dedup was done)
                job.deduplicated_list = DeduplicatedList(
                    items=master_items,
                    merge_history=[],
                    original_count=len(master_items),
                    bridge=job.submission.bridge
                )
                
                await JobRepository.update_phase(job_id, "ranking", 0.0, started_at=job.started_at)
                
            else:
                # Full pipeline mode
                # Phase 1: Chunking
                await self._run_chunking_phase(job)
                await JobRepository.update_phase(
                    job_id, "chunking", 1.0, started_at=job.started_at
                )
                
                # Phase 2: Extraction
                await self._run_extraction_phase_batch(job)
                await JobRepository.update_phase(job_id, "extraction", 1.0)
                
                if not job.master_list or not job.master_list.items:
                    raise ValueError("Extraction produced no items")
                
                # Phase 3: Deduplication (skip if no slm_models)
                if job.submission.slm_models:
                    await self._run_deduplication_phase_batch(job)
                    await JobRepository.update_phase(job_id, "deduplication", 1.0)
                else:
                    # Skip dedup: convert master_list to deduplicated_list directly
                    logger.info(f"Job {job_id}: Skipping deduplication (no slm_models)")
                    job.deduplicated_list = DeduplicatedList(
                        items=job.master_list.items,
                        merge_history=[],
                        original_count=len(job.master_list.items),
                        bridge=job.submission.bridge
                    )
                
                if not job.deduplicated_list or not job.deduplicated_list.items:
                    raise ValueError("Deduplication produced no items")
            
            # Phase 4: Ranking (always runs)
            await self._run_ranking_phase_batch(job)
            
            # Store final results in database
            job.set_phase(JobPhase.COMPLETE, 1.0)
            result = job.get_result()
            if result:
                await JobRepository.set_results(job_id, result.to_dict())
            
            logger.info(f"Job {job_id} completed and persisted to database")
            
            # Send results to callback URL if provided
            if job.submission.callback_url and result:
                await self._send_callback(job_id, job.submission.callback_url, result.to_dict())
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.set_error(str(e))
            await JobRepository.set_error(job_id, str(e))
            
            # Send error to callback URL if provided
            if job.submission.callback_url:
                await self._send_callback(job_id, job.submission.callback_url, {
                    "job_id": job_id,
                    "phase": "failed",
                    "error": str(e)
                })
        
        finally:
            # Remove from active cache after completion
            async with self._lock:
                self._active_jobs.pop(job_id, None)
    
    async def _run_chunking_phase(self, job: PipelineJob) -> None:
        """Execute the chunking phase."""
        job.set_phase(JobPhase.CHUNKING, 0.0)
        chunker = Chunker(
            chunk_size=job.submission.chunk_size,
            overlap=job.submission.chunk_overlap
        )
        job.chunks = chunker.chunk(job.submission.document)
        job.stats.total_chunks = len(job.chunks)
        job.set_phase(JobPhase.CHUNKING, 1.0)
        logger.info(f"Job {job.job_id}: Chunking complete, {len(job.chunks)} chunks")
    
    async def _run_extraction_phase_batch(self, job: PipelineJob) -> None:
        """Execute extraction using batch queue."""
        job.set_phase(JobPhase.EXTRACTION, 0.0)
        start_time = datetime.now()
        
        extractor = BatchExtractor(
            models=job.submission.extraction_models,
            bridge=job.submission.bridge
        )
        extractor.set_submit_callback(self._submit_task_to_queue)
        job.master_list = await extractor.extract(job.job_id, job.chunks)
        
        job.stats.models_used = job.submission.extraction_models.copy()
        job.stats.extraction_time_s = (datetime.now() - start_time).total_seconds()
        job.stats.tasks_submitted += len(job.submission.extraction_models) * len(job.chunks)
        job.set_phase(JobPhase.EXTRACTION, 1.0)
    
    async def _run_deduplication_phase_batch(self, job: PipelineJob) -> None:
        """Execute deduplication using batch queue."""
        job.set_phase(JobPhase.DEDUPLICATION, 0.0)
        start_time = datetime.now()
        
        similarity_system = SimilarityVoteSystem(slm_models=job.submission.slm_models)
        similarity_system.set_callbacks(submit_task=self._submit_task_to_queue)
        job.deduplicated_list = await similarity_system.deduplicate_batch(job.job_id, job.master_list)
        
        job.stats.models_used.extend(job.submission.slm_models)
        job.stats.dedup_time_s = (datetime.now() - start_time).total_seconds()
        job.stats.tasks_submitted += len(job.submission.slm_models)
        job.set_phase(JobPhase.DEDUPLICATION, 1.0)
    
    async def _run_ranking_phase_batch(self, job: PipelineJob) -> None:
        """Execute ranking using batch queue."""
        job.set_phase(JobPhase.RANKING, 0.0)
        start_time = datetime.now()
        
        priority_system = PriorityVoteSystem(
            ranking_models=job.submission.ranking_models,
            default_top_n=job.submission.top_n,
            vote_threshold=job.submission.vote_threshold
        )
        priority_system.set_callbacks(submit_task=self._submit_task_to_queue)
        job.ranked_list = await priority_system.rank_batch(
            job_id=job.job_id,
            items=job.deduplicated_list,
            bridge=job.submission.bridge,
            top_n=job.submission.top_n
        )
        
        for model in job.submission.ranking_models:
            if model not in job.stats.models_used:
                job.stats.models_used.append(model)
        job.stats.ranking_time_s = (datetime.now() - start_time).total_seconds()
        job.stats.tasks_submitted += len(job.submission.ranking_models)
        job.set_phase(JobPhase.RANKING, 1.0)


# Legacy job manager for backward compatibility (serial processing)
class PipelineJobManager:
    """Legacy serial job manager - processes one model at a time per job."""
    
    def __init__(self):
        self._jobs: Dict[str, PipelineJob] = {}
        self._lock = asyncio.Lock()
        self._swap_model_callback = None
        self._generate_callback = None
    
    def set_callbacks(self, swap_model=None, generate=None) -> None:
        if swap_model is not None:
            self._swap_model_callback = swap_model
        if generate is not None:
            self._generate_callback = generate
    
    async def submit_job(self, request: JobSubmissionRequest) -> str:
        if not request.document or not request.document.strip():
            raise ValueError("Document content is required")
        if not request.bridge or not request.bridge.strip():
            raise ValueError("Bridge context is required")
        if request.chunk_overlap >= request.chunk_size:
            raise ValueError("Chunk overlap must be less than chunk size")
        
        job_id = str(uuid.uuid4())
        submission = JobSubmission(
            document=request.document,
            bridge=request.bridge,
            extraction_models=request.extraction_models,
            slm_models=request.slm_models,
            ranking_models=request.ranking_models,
            vote_threshold=request.vote_threshold,
            top_n=request.top_n,
            chunk_size=request.chunk_size,
            chunk_overlap=request.chunk_overlap
        )
        
        job = PipelineJob(job_id, submission)
        async with self._lock:
            self._jobs[job_id] = job
        
        asyncio.create_task(self._execute_job(job_id))
        logger.info(f"Job {job_id} submitted (legacy serial mode)")
        return job_id
    
    async def get_job_status(self, job_id: str) -> JobStatus:
        async with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job {job_id} not found")
            return self._jobs[job_id].get_status()
    
    async def get_job_result(self, job_id: str) -> JobResult:
        async with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job {job_id} not found")
            job = self._jobs[job_id]
            if job.phase == JobPhase.FAILED:
                raise ValueError(f"Job failed: {job.error}")
            if job.phase != JobPhase.COMPLETE:
                raise ValueError(f"Job not complete, current phase: {job.phase.value}")
            result = job.get_result()
            if not result:
                raise ValueError("Job result not available")
            return result

    
    async def _execute_job(self, job_id: str) -> None:
        """Execute job using legacy serial processing."""
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
        
        try:
            await self._run_chunking_phase(job)
            await self._run_extraction_phase(job)
            
            if not job.master_list or not job.master_list.items:
                raise ValueError("Extraction produced no items")
            
            await self._run_deduplication_phase(job)
            
            if not job.deduplicated_list or not job.deduplicated_list.items:
                raise ValueError("Deduplication produced no items")
            
            await self._run_ranking_phase(job)
            
            job.set_phase(JobPhase.COMPLETE, 1.0)
            logger.info(f"Job {job_id} completed successfully")
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.set_error(str(e))
    
    async def _run_chunking_phase(self, job: PipelineJob) -> None:
        job.set_phase(JobPhase.CHUNKING, 0.0)
        chunker = Chunker(chunk_size=job.submission.chunk_size, overlap=job.submission.chunk_overlap)
        job.chunks = chunker.chunk(job.submission.document)
        job.stats.total_chunks = len(job.chunks)
        job.set_phase(JobPhase.CHUNKING, 1.0)
    
    async def _run_extraction_phase(self, job: PipelineJob) -> None:
        job.set_phase(JobPhase.EXTRACTION, 0.0)
        start_time = datetime.now()
        extractor = EnsembleExtractor(models=job.submission.extraction_models, bridge=job.submission.bridge)
        if self._swap_model_callback or self._generate_callback:
            extractor.set_callbacks(swap_model=self._create_swap_callback(job), generate=self._generate_callback)
        job.master_list = await extractor.extract(job.chunks)
        job.stats.models_used = job.submission.extraction_models.copy()
        job.stats.extraction_time_s = (datetime.now() - start_time).total_seconds()
        job.set_phase(JobPhase.EXTRACTION, 1.0)
    
    async def _run_deduplication_phase(self, job: PipelineJob) -> None:
        job.set_phase(JobPhase.DEDUPLICATION, 0.0)
        start_time = datetime.now()
        similarity_system = SimilarityVoteSystem(slm_models=job.submission.slm_models)
        if self._swap_model_callback or self._generate_callback:
            similarity_system.set_callbacks(swap_model=self._create_swap_callback(job), generate=self._generate_callback)
        job.deduplicated_list = await similarity_system.deduplicate(job.master_list)
        job.stats.models_used.extend(job.submission.slm_models)
        job.stats.dedup_time_s = (datetime.now() - start_time).total_seconds()
        job.set_phase(JobPhase.DEDUPLICATION, 1.0)
    
    async def _run_ranking_phase(self, job: PipelineJob) -> None:
        job.set_phase(JobPhase.RANKING, 0.0)
        start_time = datetime.now()
        priority_system = PriorityVoteSystem(
            ranking_models=job.submission.ranking_models,
            default_top_n=job.submission.top_n,
            vote_threshold=job.submission.vote_threshold
        )
        if self._swap_model_callback or self._generate_callback:
            priority_system.set_callbacks(swap_model=self._create_swap_callback(job), generate=self._generate_callback)
        job.ranked_list = await priority_system.rank(
            items=job.deduplicated_list, bridge=job.submission.bridge, top_n=job.submission.top_n
        )
        for model in job.submission.ranking_models:
            if model not in job.stats.models_used:
                job.stats.models_used.append(model)
        job.stats.ranking_time_s = (datetime.now() - start_time).total_seconds()
        job.set_phase(JobPhase.RANKING, 1.0)
    
    def _create_swap_callback(self, job: PipelineJob):
        async def swap_with_tracking(model: str) -> bool:
            job.increment_swap_count()
            if self._swap_model_callback:
                return await self._swap_model_callback(model)
            return True
        return swap_with_tracking


# Global job manager instances
# Use postgres_job_manager for persistent storage (recommended for production)
# Use batch_job_manager for model-centric batch processing (in-memory)
# Use job_manager for legacy serial processing
postgres_job_manager = PostgresPipelineJobManager()
batch_job_manager = BatchPipelineJobManager()
job_manager = PipelineJobManager()

# Default to postgres mode for persistence
_use_batch_mode = True
_use_postgres_mode = True


def set_batch_mode(enabled: bool) -> None:
    """Enable or disable batch processing mode (in-memory)."""
    global _use_batch_mode
    _use_batch_mode = enabled
    logger.info(f"Pipeline batch mode: {'enabled' if enabled else 'disabled'}")


def set_postgres_mode(enabled: bool) -> None:
    """Enable or disable Postgres persistence mode."""
    global _use_postgres_mode
    _use_postgres_mode = enabled
    logger.info(f"Pipeline Postgres mode: {'enabled' if enabled else 'disabled'}")


def get_active_job_manager():
    """Get the currently active job manager based on mode."""
    if _use_postgres_mode:
        return postgres_job_manager
    return batch_job_manager if _use_batch_mode else job_manager


# Create FastAPI router for pipeline endpoints
pipeline_router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@pipeline_router.post("/jobs", response_model=JobSubmissionResponse)
async def submit_job(request: JobSubmissionRequest) -> JobSubmissionResponse:
    """Submit a new document processing job."""
    try:
        manager = get_active_job_manager()
        job_id = await manager.submit_job(request)
        mode = "batch" if _use_batch_mode else "serial"
        return JobSubmissionResponse(job_id=job_id, message=f"Job submitted successfully ({mode} mode)")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error submitting job: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to submit job: {str(e)}")


@pipeline_router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str) -> JobStatusResponse:
    """Get current status of a pipeline job."""
    try:
        # Try postgres manager first, then batch, then legacy
        for manager in [postgres_job_manager, batch_job_manager, job_manager]:
            try:
                status = await manager.get_job_status(job_id)
                return JobStatusResponse(
                    job_id=status.job_id,
                    phase=status.phase.value,
                    progress=status.progress,
                    partial_results=status.partial_results,
                    error=status.error
                )
            except KeyError:
                continue
        
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job status: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@pipeline_router.get("/jobs/{job_id}/results", response_model=JobResultResponse)
async def get_job_results(job_id: str) -> JSONResponse:
    """Get final results of a completed pipeline job."""
    try:
        # Try postgres manager first, then batch, then legacy
        result = None
        last_error = None
        
        for manager in [postgres_job_manager, batch_job_manager, job_manager]:
            try:
                result = await manager.get_job_result(job_id)
                break
            except KeyError:
                continue
            except ValueError as e:
                last_error = e
                break
        
        if result:
            return JSONResponse(status_code=200, content=result.to_dict())
        
        if last_error:
            # Job exists but not complete or failed
            for manager in [postgres_job_manager, batch_job_manager, job_manager]:
                try:
                    status = await manager.get_job_status(job_id)
                    return JSONResponse(
                        status_code=400,
                        content={
                            "job_id": job_id,
                            "error": str(last_error),
                            "phase": status.phase.value,
                            "partial_results": status.partial_results
                        }
                    )
                except KeyError:
                    continue
            raise HTTPException(status_code=400, detail=str(last_error))
        
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting job results: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@pipeline_router.get("/queue/stats")
async def get_queue_stats() -> JSONResponse:
    """Get global batch queue statistics."""
    return JSONResponse(
        status_code=200,
        content={
            "queue_depth": global_batch_queue.get_queue_depth(),
            "queue_by_model": global_batch_queue.get_queue_depth_by_model(),
            "models_with_tasks": global_batch_queue.get_models_with_tasks(),
            "batch_mode_enabled": _use_batch_mode,
            "postgres_mode_enabled": _use_postgres_mode
        }
    )


@pipeline_router.get("/jobs")
async def list_jobs(phase: Optional[str] = None, limit: int = 100) -> JSONResponse:
    """List jobs from the database."""
    try:
        await postgres_job_manager._ensure_db()
        jobs = await JobRepository.list_jobs(phase=phase, limit=limit)
        return JSONResponse(
            status_code=200,
            content={
                "jobs": [
                    {
                        "job_id": str(j["job_id"]),
                        "phase": j["phase"],
                        "progress": j["progress"],
                        "error": j["error"],
                        "created_at": j["created_at"].isoformat() if j["created_at"] else None,
                        "completed_at": j["completed_at"].isoformat() if j["completed_at"] else None,
                    }
                    for j in jobs
                ],
                "count": len(jobs)
            }
        )
    except Exception as e:
        logger.error(f"Error listing jobs: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def get_pipeline_router() -> APIRouter:
    """Get the pipeline API router for integration with main app."""
    return pipeline_router


def configure_job_manager(swap_model=None, generate=None) -> None:
    """Configure both job managers with model operation callbacks."""
    job_manager.set_callbacks(swap_model=swap_model, generate=generate)
    batch_job_manager.set_callbacks(swap_model=swap_model, generate=generate)
