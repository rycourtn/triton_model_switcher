"""
Database Module for Pipeline Job Persistence

Provides PostgreSQL storage for pipeline jobs, replacing in-memory dicts.
Uses asyncpg for async database operations.
"""

import asyncio
import json
import logging
import os
from datetime import datetime
from typing import Optional, Dict, Any, List
from contextlib import asynccontextmanager

import asyncpg

logger = logging.getLogger(__name__)

# Database configuration from environment or defaults
DB_CONFIG = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5433")),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "changeme"),
    "database": os.getenv("POSTGRES_DB", "hyper_swap"),
}

# SQL for creating the pipeline_jobs table
CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS pipeline_jobs (
    job_id UUID PRIMARY KEY,
    phase VARCHAR(20) NOT NULL DEFAULT 'pending',
    progress FLOAT NOT NULL DEFAULT 0.0,
    error TEXT,
    created_at TIMESTAMP NOT NULL DEFAULT NOW(),
    started_at TIMESTAMP,
    completed_at TIMESTAMP,
    document TEXT NOT NULL,
    bridge TEXT NOT NULL,
    extraction_models TEXT[] NOT NULL,
    slm_models TEXT[] NOT NULL,
    ranking_models TEXT[] NOT NULL,
    vote_threshold INT NOT NULL DEFAULT 3,
    top_n INT NOT NULL DEFAULT 20,
    chunk_size INT NOT NULL DEFAULT 2000,
    chunk_overlap INT NOT NULL DEFAULT 200,
    results JSONB,
    callback_url TEXT
);

CREATE INDEX IF NOT EXISTS idx_pipeline_jobs_phase ON pipeline_jobs(phase);
CREATE INDEX IF NOT EXISTS idx_pipeline_jobs_created_at ON pipeline_jobs(created_at);
"""


class DatabasePool:
    """Manages the asyncpg connection pool."""
    
    _pool: Optional[asyncpg.Pool] = None
    _lock = asyncio.Lock()
    
    @classmethod
    async def get_pool(cls) -> asyncpg.Pool:
        """Get or create the connection pool."""
        if cls._pool is None:
            async with cls._lock:
                if cls._pool is None:
                    cls._pool = await asyncpg.create_pool(
                        host=DB_CONFIG["host"],
                        port=DB_CONFIG["port"],
                        user=DB_CONFIG["user"],
                        password=DB_CONFIG["password"],
                        database=DB_CONFIG["database"],
                        min_size=2,
                        max_size=10,
                    )
                    logger.info(f"Database pool created: {DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['database']}")
        return cls._pool
    
    @classmethod
    async def close(cls):
        """Close the connection pool."""
        if cls._pool:
            await cls._pool.close()
            cls._pool = None
            logger.info("Database pool closed")


async def init_database():
    """Initialize the database schema."""
    pool = await DatabasePool.get_pool()
    async with pool.acquire() as conn:
        await conn.execute(CREATE_TABLE_SQL)
        logger.info("Database schema initialized")


class JobRepository:
    """Repository for pipeline job CRUD operations."""
    
    @staticmethod
    async def create_job(
        job_id: str,
        document: str,
        bridge: str,
        extraction_models: List[str],
        slm_models: List[str],
        ranking_models: List[str],
        vote_threshold: int = 3,
        top_n: int = 20,
        chunk_size: int = 2000,
        chunk_overlap: int = 200,
        callback_url: Optional[str] = None,
    ) -> None:
        """Insert a new job into the database."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO pipeline_jobs (
                    job_id, document, bridge, extraction_models, slm_models,
                    ranking_models, vote_threshold, top_n, chunk_size, chunk_overlap, callback_url
                ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                """,
                job_id, document, bridge, extraction_models, slm_models,
                ranking_models, vote_threshold, top_n, chunk_size, chunk_overlap, callback_url
            )
            logger.debug(f"Job {job_id} created in database")
    
    @staticmethod
    async def get_job(job_id: str) -> Optional[Dict[str, Any]]:
        """Fetch a job by ID."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT * FROM pipeline_jobs WHERE job_id = $1",
                job_id
            )
            if row:
                return dict(row)
            return None
    
    @staticmethod
    async def update_phase(
        job_id: str,
        phase: str,
        progress: float = 0.0,
        started_at: Optional[datetime] = None,
        completed_at: Optional[datetime] = None,
    ) -> None:
        """Update job phase and progress."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            if started_at and completed_at:
                await conn.execute(
                    """
                    UPDATE pipeline_jobs 
                    SET phase = $2, progress = $3, started_at = $4, completed_at = $5
                    WHERE job_id = $1
                    """,
                    job_id, phase, progress, started_at, completed_at
                )
            elif started_at:
                await conn.execute(
                    """
                    UPDATE pipeline_jobs 
                    SET phase = $2, progress = $3, started_at = $4
                    WHERE job_id = $1
                    """,
                    job_id, phase, progress, started_at
                )
            elif completed_at:
                await conn.execute(
                    """
                    UPDATE pipeline_jobs 
                    SET phase = $2, progress = $3, completed_at = $4
                    WHERE job_id = $1
                    """,
                    job_id, phase, progress, completed_at
                )
            else:
                await conn.execute(
                    """
                    UPDATE pipeline_jobs 
                    SET phase = $2, progress = $3
                    WHERE job_id = $1
                    """,
                    job_id, phase, progress
                )
    
    @staticmethod
    async def set_error(job_id: str, error: str) -> None:
        """Set job error and mark as failed."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE pipeline_jobs 
                SET phase = 'failed', error = $2, completed_at = NOW()
                WHERE job_id = $1
                """,
                job_id, error
            )
    
    @staticmethod
    async def set_results(job_id: str, results: Dict[str, Any]) -> None:
        """Store job results as JSONB."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE pipeline_jobs 
                SET results = $2, phase = 'complete', progress = 1.0, completed_at = NOW()
                WHERE job_id = $1
                """,
                job_id, json.dumps(results)
            )
    
    @staticmethod
    async def list_jobs(
        phase: Optional[str] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> List[Dict[str, Any]]:
        """List jobs with optional phase filter."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            if phase:
                rows = await conn.fetch(
                    """
                    SELECT job_id, phase, progress, error, created_at, started_at, completed_at
                    FROM pipeline_jobs 
                    WHERE phase = $1
                    ORDER BY created_at DESC
                    LIMIT $2 OFFSET $3
                    """,
                    phase, limit, offset
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT job_id, phase, progress, error, created_at, started_at, completed_at
                    FROM pipeline_jobs 
                    ORDER BY created_at DESC
                    LIMIT $1 OFFSET $2
                    """,
                    limit, offset
                )
            return [dict(row) for row in rows]
    
    @staticmethod
    async def delete_job(job_id: str) -> bool:
        """Delete a job by ID."""
        pool = await DatabasePool.get_pool()
        async with pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM pipeline_jobs WHERE job_id = $1",
                job_id
            )
            return result == "DELETE 1"
