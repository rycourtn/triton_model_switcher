"""
Pipeline API Module

Job submission and status tracking for the Ensemble Document Pipeline.
Provides REST endpoints for submitting document processing jobs,
checking job status, and retrieving results.

Requirements: 9.1 - Accept document content, Bridge context, and optional configuration
Requirements: 9.2 - Return a job ID for status polling
Requirements: 9.3 - Return current phase, progress percentage, and partial results
Requirements: 9.4 - Return ranked list with full provenance information
Requirements: 9.5 - Return error details and any partial results on failure
"""

import asyncio
import logging
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional, Any, Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .chunker import Chunker, Chunk
from .ensemble_extractor import EnsembleExtractor, MasterList
from .similarity_vote import SimilarityVoteSystem, DeduplicatedList
from .priority_vote import PriorityVoteSystem, RankedList, RankedItem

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
    """
    Statistics about pipeline execution.
    
    Attributes:
        total_chunks: Number of chunks processed
        extraction_time_s: Time spent on extraction in seconds
        dedup_time_s: Time spent on deduplication in seconds
        ranking_time_s: Time spent on ranking in seconds
        models_used: List of models used during processing
        swaps_performed: Number of model swaps performed
    """
    total_chunks: int = 0
    extraction_time_s: float = 0.0
    dedup_time_s: float = 0.0
    ranking_time_s: float = 0.0
    models_used: List[str] = field(default_factory=list)
    swaps_performed: int = 0
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "total_chunks": self.total_chunks,
            "extraction_time_s": self.extraction_time_s,
            "dedup_time_s": self.dedup_time_s,
            "ranking_time_s": self.ranking_time_s,
            "models_used": self.models_used,
            "swaps_performed": self.swaps_performed
        }


@dataclass
class JobSubmission:
    """
    Job submission parameters.
    
    Requirements: 9.1 - Accept document content, Bridge context, and optional configuration
    
    Attributes:
        document: The document content to process
        bridge: The Bridge context for relevance filtering
        extraction_models: Models to use for extraction
        slm_models: SLM models for deduplication voting
        ranking_models: Models for priority voting
        vote_threshold: Minimum votes required for final list
        top_n: Number of top items to return
        chunk_size: Size of document chunks
        chunk_overlap: Overlap between chunks
    """
    document: str
    bridge: str
    extraction_models: List[str] = field(default_factory=lambda: ["mistral_bls"])
    slm_models: List[str] = field(default_factory=lambda: ["mistral_bls"])
    ranking_models: List[str] = field(default_factory=lambda: ["mistral_bls", "llama_bls", "Qwen2_5_7B_Instruct_bls", "gemma_2_9b_it_bls"])
    vote_threshold: int = 3
    top_n: int = 20
    chunk_size: int = 2000
    chunk_overlap: int = 200


@dataclass
class JobStatus:
    """
    Current status of a pipeline job.
    
    Requirements: 9.3 - Return current phase, progress percentage, and partial results
    
    Attributes:
        job_id: Unique job identifier
        phase: Current processing phase
        progress: Progress percentage (0.0 to 1.0)
        partial_results: Partial results if available
        error: Error message if job failed
    """
    job_id: str
    phase: JobPhase
    progress: float
    partial_results: Optional[List[str]] = None
    error: Optional[str] = None
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "job_id": self.job_id,
            "phase": self.phase.value,
            "progress": self.progress,
            "partial_results": self.partial_results,
            "error": self.error
        }


@dataclass
class JobResult:
    """
    Final result of a completed pipeline job.
    
    Requirements: 9.4 - Return ranked list with full provenance information
    
    Attributes:
        job_id: Unique job identifier
        ranked_items: List of ranked items with provenance
        stats: Pipeline execution statistics
    """
    job_id: str
    ranked_items: List[RankedItem]
    stats: PipelineStats
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary for JSON serialization."""
        return {
            "job_id": self.job_id,
            "ranked_items": [
                {
                    "content": item.content,
                    "rank": item.rank,
                    "relevance_score": item.relevance_score,
                    "original_index": item.original_index,
                    "source_model": item.source_model,
                    "source_chunk": item.source_chunk
                }
                for item in self.ranked_items
            ],
            "stats": self.stats.to_dict()
        }


# Pydantic models for API request/response validation

class JobSubmissionRequest(BaseModel):
    """
    Request model for job submission.
    
    Requirements: 9.1 - Accept document content, Bridge context, and optional configuration
    """
    document: str = Field(..., description="Document content to process")
    bridge: str = Field(..., description="Bridge context for relevance filtering")
    extraction_models: List[str] = Field(
        default=["mistral_bls"],
        description="Models to use for extraction"
    )
    slm_models: List[str] = Field(
        default=["mistral_bls"],
        description="SLM models for deduplication voting"
    )
    ranking_models: List[str] = Field(
        default=["mistral_bls", "llama_bls", "Qwen2_5_7B_Instruct_bls", "gemma_2_9b_it_bls"],
        description="Models for priority voting (each votes on relevance)"
    )
    vote_threshold: int = Field(
        default=3,
        ge=1,
        le=10,
        description="Minimum votes required for item to be included in final list"
    )
    top_n: int = Field(
        default=20,
        ge=1,
        le=100,
        description="Maximum number of items to return"
    )
    chunk_size: int = Field(
        default=2000,
        ge=100,
        le=10000,
        description="Size of document chunks in characters"
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        le=1000,
        description="Overlap between chunks in characters"
    )


class JobSubmissionResponse(BaseModel):
    """
    Response model for job submission.
    
    Requirements: 9.2 - Return a job ID for status polling
    """
    job_id: str = Field(..., description="Unique job identifier for status polling")
    message: str = Field(..., description="Status message")


class JobStatusResponse(BaseModel):
    """
    Response model for job status.
    
    Requirements: 9.3 - Return current phase, progress percentage, and partial results
    """
    job_id: str = Field(..., description="Unique job identifier")
    phase: str = Field(..., description="Current processing phase")
    progress: float = Field(..., ge=0.0, le=1.0, description="Progress percentage")
    partial_results: Optional[List[str]] = Field(
        default=None,
        description="Partial results if available"
    )
    error: Optional[str] = Field(default=None, description="Error message if failed")


class RankedItemResponse(BaseModel):
    """Response model for a single ranked item with provenance."""
    content: str = Field(..., description="Item content")
    rank: int = Field(..., description="Rank position (1-based)")
    relevance_score: float = Field(..., description="Relevance score (0.0-1.0)")
    original_index: int = Field(..., description="Original index in deduplicated list")
    source_model: str = Field(..., description="Model that extracted this item")
    source_chunk: int = Field(..., description="Chunk index this was extracted from")


class PipelineStatsResponse(BaseModel):
    """Response model for pipeline statistics."""
    total_chunks: int = Field(..., description="Number of chunks processed")
    extraction_time_s: float = Field(..., description="Extraction time in seconds")
    dedup_time_s: float = Field(..., description="Deduplication time in seconds")
    ranking_time_s: float = Field(..., description="Ranking time in seconds")
    models_used: List[str] = Field(..., description="Models used during processing")
    swaps_performed: int = Field(..., description="Number of model swaps")


class JobResultResponse(BaseModel):
    """
    Response model for job results.
    
    Requirements: 9.4 - Return ranked list with full provenance information
    """
    job_id: str = Field(..., description="Unique job identifier")
    ranked_items: List[RankedItemResponse] = Field(
        ...,
        description="Ranked items with provenance"
    )
    stats: PipelineStatsResponse = Field(..., description="Pipeline statistics")


class JobErrorResponse(BaseModel):
    """
    Response model for job errors.
    
    Requirements: 9.5 - Return error details and any partial results on failure
    """
    job_id: str = Field(..., description="Unique job identifier")
    error: str = Field(..., description="Error message")
    phase: str = Field(..., description="Phase where error occurred")
    partial_results: Optional[List[str]] = Field(
        default=None,
        description="Partial results extracted before failure"
    )


class PipelineJob:
    """
    Internal representation of a pipeline job with execution state.
    
    Manages the lifecycle of a document processing job through all phases.
    """
    
    def __init__(self, job_id: str, submission: JobSubmission):
        """
        Initialize a pipeline job.
        
        Args:
            job_id: Unique job identifier
            submission: Job submission parameters
        """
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
        """
        Get current job status.
        
        Requirements: 9.3 - Return current phase, progress percentage, and partial results
        
        Returns:
            JobStatus with current state
        """
        partial_results = None
        
        # Include partial results based on phase
        if self.master_list and self.phase in (
            JobPhase.EXTRACTION, JobPhase.DEDUPLICATION, 
            JobPhase.RANKING, JobPhase.FAILED
        ):
            partial_results = [item.content for item in self.master_list.items[:10]]
        elif self.deduplicated_list and self.phase in (
            JobPhase.RANKING, JobPhase.FAILED
        ):
            partial_results = [item.content for item in self.deduplicated_list.items[:10]]
        
        return JobStatus(
            job_id=self.job_id,
            phase=self.phase,
            progress=self.progress,
            partial_results=partial_results,
            error=self.error
        )
    
    def get_result(self) -> Optional[JobResult]:
        """
        Get final job result if complete.
        
        Requirements: 9.4 - Return ranked list with full provenance information
        
        Returns:
            JobResult if job is complete, None otherwise
        """
        if self.phase != JobPhase.COMPLETE or not self.ranked_list:
            return None
        
        return JobResult(
            job_id=self.job_id,
            ranked_items=self.ranked_list.items,
            stats=self.stats
        )
    
    def set_phase(self, phase: JobPhase, progress: float = 0.0) -> None:
        """Update job phase and progress."""
        self.phase = phase
        self.progress = progress
        
        if phase == JobPhase.CHUNKING and not self.started_at:
            self.started_at = datetime.now()
        elif phase in (JobPhase.COMPLETE, JobPhase.FAILED):
            self.completed_at = datetime.now()
    
    def set_error(self, error: str) -> None:
        """
        Set job error and mark as failed.
        
        Requirements: 9.5 - Return error details and any partial results on failure
        """
        self.error = error
        self.phase = JobPhase.FAILED
        self.completed_at = datetime.now()
    
    def increment_swap_count(self) -> None:
        """Increment the model swap counter."""
        self._swap_count += 1
        self.stats.swaps_performed = self._swap_count


class PipelineJobManager:
    """
    Manages pipeline jobs and their execution.
    
    Provides job submission, status tracking, and result retrieval.
    Handles the orchestration of document processing through all phases.
    """
    
    def __init__(self):
        """Initialize the job manager."""
        self._jobs: Dict[str, PipelineJob] = {}
        self._lock = asyncio.Lock()
        
        # Callbacks for model operations (to be set by router integration)
        self._swap_model_callback = None
        self._generate_callback = None
    
    def set_callbacks(
        self,
        swap_model=None,
        generate=None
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
    
    async def submit_job(self, request: JobSubmissionRequest) -> str:
        """
        Submit a new pipeline job.
        
        Requirements: 9.1 - Accept document content, Bridge context, and optional configuration
        Requirements: 9.2 - Return a job ID for status polling
        
        Args:
            request: Job submission request
            
        Returns:
            Job ID for status polling
        """
        # Validate request
        if not request.document or not request.document.strip():
            raise ValueError("Document content is required")
        if not request.bridge or not request.bridge.strip():
            raise ValueError("Bridge context is required")
        if request.chunk_overlap >= request.chunk_size:
            raise ValueError("Chunk overlap must be less than chunk size")
        
        # Create job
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
        asyncio.create_task(self._execute_job(job_id))
        
        logger.info(f"Job {job_id} submitted for document processing")
        return job_id
    
    async def get_job_status(self, job_id: str) -> JobStatus:
        """
        Get current status of a job.
        
        Requirements: 9.3 - Return current phase, progress percentage, and partial results
        
        Args:
            job_id: Job identifier
            
        Returns:
            Current job status
            
        Raises:
            KeyError: If job not found
        """
        async with self._lock:
            if job_id not in self._jobs:
                raise KeyError(f"Job {job_id} not found")
            return self._jobs[job_id].get_status()
    
    async def get_job_result(self, job_id: str) -> JobResult:
        """
        Get final result of a completed job.
        
        Requirements: 9.4 - Return ranked list with full provenance information
        Requirements: 9.5 - Return error details and any partial results on failure
        
        Args:
            job_id: Job identifier
            
        Returns:
            Job result with ranked items and stats
            
        Raises:
            KeyError: If job not found
            ValueError: If job not complete or failed
        """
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
        """
        Execute a pipeline job through all phases serially.
        
        Enforces blocking synchronization: each phase must complete successfully
        before the next phase begins. Does not use asyncio.create_task() for
        individual phases to prevent race conditions.
        
        Args:
            job_id: Job identifier
        """
        async with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return
        
        try:
            # Phase 1: Chunking (serial, blocking)
            await self._run_chunking_phase(job)
            
            # Phase 2: Extraction (serial, blocking)
            # Must complete and return non-empty results before proceeding
            await self._run_extraction_phase(job)
            
            # Validate extraction produced results before proceeding
            if not job.master_list or not job.master_list.items:
                raise ValueError(
                    "Extraction phase completed but produced no items. "
                    "Cannot proceed to deduplication."
                )
            
            logger.info(
                f"Job {job_id}: Extraction validated with {len(job.master_list.items)} items, "
                "proceeding to deduplication"
            )
            
            # Phase 3: Deduplication (serial, blocking)
            await self._run_deduplication_phase(job)
            
            # Validate deduplication produced results before proceeding
            if not job.deduplicated_list or not job.deduplicated_list.items:
                raise ValueError(
                    "Deduplication phase completed but produced no items. "
                    "Cannot proceed to ranking."
                )
            
            logger.info(
                f"Job {job_id}: Deduplication validated with {len(job.deduplicated_list.items)} items, "
                "proceeding to ranking"
            )
            
            # Phase 4: Ranking (serial, blocking)
            await self._run_ranking_phase(job)
            
            job.set_phase(JobPhase.COMPLETE, 1.0)
            logger.info(f"Job {job_id} completed successfully")
            
        except Exception as e:
            logger.error(f"Job {job_id} failed: {e}")
            job.set_error(str(e))
    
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
    
    async def _run_extraction_phase(self, job: PipelineJob) -> None:
        """Execute the extraction phase."""
        job.set_phase(JobPhase.EXTRACTION, 0.0)
        start_time = datetime.now()
        
        extractor = EnsembleExtractor(
            models=job.submission.extraction_models,
            bridge=job.submission.bridge
        )
        
        # Set callbacks if available
        if self._swap_model_callback or self._generate_callback:
            extractor.set_callbacks(
                swap_model=self._create_swap_callback(job),
                generate=self._generate_callback
            )
        
        job.master_list = await extractor.extract(job.chunks)
        job.stats.models_used = job.submission.extraction_models.copy()
        job.stats.extraction_time_s = (datetime.now() - start_time).total_seconds()
        
        job.set_phase(JobPhase.EXTRACTION, 1.0)
        logger.info(
            f"Job {job.job_id}: Extraction complete, "
            f"{len(job.master_list.items)} items extracted"
        )
    
    async def _run_deduplication_phase(self, job: PipelineJob) -> None:
        """Execute the deduplication phase."""
        job.set_phase(JobPhase.DEDUPLICATION, 0.0)
        start_time = datetime.now()
        
        if not job.master_list:
            raise ValueError("No master list available for deduplication")
        
        similarity_system = SimilarityVoteSystem(
            slm_models=job.submission.slm_models
        )
        
        # Set callbacks if available
        if self._swap_model_callback or self._generate_callback:
            similarity_system.set_callbacks(
                swap_model=self._create_swap_callback(job),
                generate=self._generate_callback
            )
        
        job.deduplicated_list = await similarity_system.deduplicate(job.master_list)
        job.stats.models_used.extend(job.submission.slm_models)
        job.stats.dedup_time_s = (datetime.now() - start_time).total_seconds()
        
        job.set_phase(JobPhase.DEDUPLICATION, 1.0)
        logger.info(
            f"Job {job.job_id}: Deduplication complete, "
            f"{len(job.deduplicated_list.items)} items remaining"
        )
    
    async def _run_ranking_phase(self, job: PipelineJob) -> None:
        """Execute the ranking phase with multi-model voting."""
        job.set_phase(JobPhase.RANKING, 0.0)
        start_time = datetime.now()
        
        if not job.deduplicated_list:
            raise ValueError("No deduplicated list available for ranking")
        
        priority_system = PriorityVoteSystem(
            ranking_models=job.submission.ranking_models,
            default_top_n=job.submission.top_n,
            vote_threshold=job.submission.vote_threshold
        )
        
        # Set callbacks if available
        if self._swap_model_callback or self._generate_callback:
            priority_system.set_callbacks(
                swap_model=self._create_swap_callback(job),
                generate=self._generate_callback
            )
        
        job.ranked_list = await priority_system.rank(
            items=job.deduplicated_list,
            bridge=job.submission.bridge,
            top_n=job.submission.top_n
        )
        
        # Add all ranking models to stats
        for model in job.submission.ranking_models:
            if model not in job.stats.models_used:
                job.stats.models_used.append(model)
        job.stats.ranking_time_s = (datetime.now() - start_time).total_seconds()
        
        job.set_phase(JobPhase.RANKING, 1.0)
        logger.info(
            f"Job {job.job_id}: Voting complete, "
            f"{len(job.ranked_list.items)} items met threshold ({job.submission.vote_threshold}+ votes)"
        )
    
    def _create_swap_callback(self, job: PipelineJob):
        """Create a swap callback that tracks swap count."""
        async def swap_with_tracking(model: str) -> bool:
            job.increment_swap_count()
            if self._swap_model_callback:
                return await self._swap_model_callback(model)
            return True
        return swap_with_tracking


# Global job manager instance
job_manager = PipelineJobManager()


# Create FastAPI router for pipeline endpoints
pipeline_router = APIRouter(prefix="/pipeline", tags=["pipeline"])


@pipeline_router.post(
    "/jobs",
    response_model=JobSubmissionResponse,
    responses={
        400: {"description": "Invalid request parameters"},
        500: {"description": "Internal server error"}
    }
)
async def submit_job(request: JobSubmissionRequest) -> JobSubmissionResponse:
    """
    Submit a new document processing job.
    
    Requirements: 9.1 - Accept document content, Bridge context, and optional configuration
    Requirements: 9.2 - Return a job ID for status polling
    
    Args:
        request: Job submission parameters
        
    Returns:
        Job ID for status polling
    """
    try:
        job_id = await job_manager.submit_job(request)
        return JobSubmissionResponse(
            job_id=job_id,
            message="Job submitted successfully"
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error submitting job: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to submit job: {str(e)}")


@pipeline_router.get(
    "/jobs/{job_id}",
    response_model=JobStatusResponse,
    responses={
        404: {"description": "Job not found"},
        500: {"description": "Internal server error"}
    }
)
async def get_job_status(job_id: str) -> JobStatusResponse:
    """
    Get current status of a pipeline job.
    
    Requirements: 9.3 - Return current phase, progress percentage, and partial results
    
    Args:
        job_id: Unique job identifier
        
    Returns:
        Current job status with phase, progress, and partial results
    """
    try:
        status = await job_manager.get_job_status(job_id)
        return JobStatusResponse(
            job_id=status.job_id,
            phase=status.phase.value,
            progress=status.progress,
            partial_results=status.partial_results,
            error=status.error
        )
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    except Exception as e:
        logger.error(f"Error getting job status: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get job status: {str(e)}")


@pipeline_router.get(
    "/jobs/{job_id}/results",
    response_model=JobResultResponse,
    responses={
        404: {"description": "Job not found"},
        400: {"description": "Job not complete or failed"},
        500: {"description": "Internal server error"}
    }
)
async def get_job_results(job_id: str) -> JSONResponse:
    """
    Get final results of a completed pipeline job.
    
    Requirements: 9.4 - Return ranked list with full provenance information
    Requirements: 9.5 - Return error details and any partial results on failure
    
    Args:
        job_id: Unique job identifier
        
    Returns:
        Job results with ranked items and statistics
    """
    try:
        result = await job_manager.get_job_result(job_id)
        
        # Build response with full provenance
        ranked_items = [
            {
                "content": item.content,
                "rank": item.rank,
                "relevance_score": item.relevance_score,
                "original_index": item.original_index,
                "source_model": item.source_model,
                "source_chunk": item.source_chunk
            }
            for item in result.ranked_items
        ]
        
        return JSONResponse(
            status_code=200,
            content={
                "job_id": result.job_id,
                "ranked_items": ranked_items,
                "stats": result.stats.to_dict()
            }
        )
        
    except KeyError:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found")
    except ValueError as e:
        # Job failed or not complete - return error with partial results
        try:
            status = await job_manager.get_job_status(job_id)
            return JSONResponse(
                status_code=400,
                content={
                    "job_id": job_id,
                    "error": str(e),
                    "phase": status.phase.value,
                    "partial_results": status.partial_results
                }
            )
        except Exception:
            raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Error getting job results: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to get job results: {str(e)}")


def get_pipeline_router() -> APIRouter:
    """Get the pipeline API router for integration with main app."""
    return pipeline_router


def configure_job_manager(swap_model=None, generate=None) -> None:
    """
    Configure the global job manager with model operation callbacks.
    
    Args:
        swap_model: Async callback to swap to a different model
        generate: Async callback to generate text from a model
    """
    job_manager.set_callbacks(swap_model=swap_model, generate=generate)
