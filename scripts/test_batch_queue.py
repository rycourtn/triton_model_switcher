#!/usr/bin/env python3
"""
Test script to verify the batch queue processes all tasks for one model
before switching to the next model.

Simulates 100 "jobs" where each job needs ALL 5 models.
Total: 500 inference tasks (100 jobs × 5 models)
Expected: 5 model loads, each processing 100 tasks before switching.
"""

import asyncio
import logging
from datetime import datetime
from collections import defaultdict

# Set up logging to file
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("batch_queue_test.log", mode="w"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger("batch_queue_test")

import sys
sys.path.insert(0, ".")

from src.hyper_swap_station.global_batch_queue import GlobalBatchQueue
from src.hyper_swap_station.batch_scheduler import BatchScheduler, BatchSchedulerConfig


class MockModelProcessor:
    """Mock processor that tracks model load/unload and task processing order."""
    
    def __init__(self):
        self.current_model = None
        self.load_order: list[str] = []
        self.tasks_processed_per_load: list[tuple[str, int]] = []  # (model, count)
        self._current_batch_count = 0
    
    async def load_model(self, model: str) -> bool:
        # Record previous batch if any
        if self.current_model and self._current_batch_count > 0:
            self.tasks_processed_per_load.append((self.current_model, self._current_batch_count))
        
        self.current_model = model
        self.load_order.append(model)
        self._current_batch_count = 0
        logger.info(f"LOADED model '{model}'")
        return True
    
    async def unload_model(self) -> bool:
        if self.current_model:
            # Record this batch
            if self._current_batch_count > 0:
                self.tasks_processed_per_load.append((self.current_model, self._current_batch_count))
            logger.info(f"UNLOADED model '{self.current_model}' after {self._current_batch_count} tasks")
            self.current_model = None
            self._current_batch_count = 0
        return True
    
    async def generate(self, model: str, prompt: str, max_tokens: int, temperature: float) -> str:
        self._current_batch_count += 1
        # No sleep - we're just testing the scheduler logic
        return f"mock_response"


async def run_test():
    """Run the batch queue test simulating 100 jobs × 5 models = 500 tasks."""
    
    logger.info("=" * 70)
    logger.info("BATCH QUEUE TEST - 100 JOBS × 5 MODELS = 500 TASKS")
    logger.info("Expected: 5 model loads, each processing 100 tasks")
    logger.info("=" * 70)
    
    # Create fresh instances
    queue = GlobalBatchQueue()
    scheduler = BatchScheduler(queue=queue, config=BatchSchedulerConfig(
        poll_interval_seconds=0.001,  # Fast polling for test
        sequential_processing=True
    ))
    
    processor = MockModelProcessor()
    
    scheduler.set_callbacks(
        load_model=processor.load_model,
        unload_model=processor.unload_model,
        generate=processor.generate
    )
    
    # 5 models (like the real pipeline)
    models = ["mistral_bls", "llama_bls", "qwen_bls", "gemma_bls", "phi_bls"]
    num_jobs = 100
    
    # Submit tasks: each job needs all 5 models
    # This simulates 100 pipeline jobs running concurrently
    logger.info(f"\n--- SUBMITTING {num_jobs * len(models)} TASKS ---")
    logger.info(f"    ({num_jobs} jobs × {len(models)} models)")
    
    all_tasks = []
    for job_num in range(num_jobs):
        job_id = f"job_{job_num}"
        for model in models:
            task = await queue.submit(
                job_id=job_id,
                model=model,
                prompt=f"Job {job_num} prompt for {model}",
                max_tokens=100,
                temperature=0.7
            )
            all_tasks.append(task)
    
    logger.info(f"\nQueue state after submission:")
    logger.info(f"  Total tasks: {queue.get_queue_depth()}")
    for model, count in queue.get_queue_depth_by_model().items():
        logger.info(f"  {model}: {count} tasks")
    
    # Start scheduler
    logger.info("\n--- STARTING BATCH SCHEDULER ---")
    scheduler.start()
    
    # Wait for all tasks
    logger.info("\n--- PROCESSING (no actual inference, just scheduler logic) ---")
    
    completed = 0
    for task in all_tasks:
        try:
            await asyncio.wait_for(task.future, timeout=10.0)
            completed += 1
        except asyncio.TimeoutError:
            logger.error(f"Task timed out!")
    
    scheduler.stop()
    await asyncio.sleep(0.1)
    
    # Results
    logger.info("\n" + "=" * 70)
    logger.info("TEST RESULTS")
    logger.info("=" * 70)
    
    logger.info(f"\n1. TASKS COMPLETED: {completed}/{len(all_tasks)}")
    
    logger.info(f"\n2. MODEL LOAD ORDER: {processor.load_order}")
    logger.info(f"   Total model loads: {len(processor.load_order)}")
    
    logger.info(f"\n3. TASKS PROCESSED PER MODEL BATCH:")
    for model, count in processor.tasks_processed_per_load:
        status = "✓" if count == num_jobs else "✗"
        logger.info(f"   {status} {model}: {count} tasks (expected {num_jobs})")
    
    # Verify
    all_correct = (
        completed == len(all_tasks) and
        len(processor.load_order) == len(models) and
        all(count == num_jobs for _, count in processor.tasks_processed_per_load)
    )
    
    logger.info("\n" + "=" * 70)
    if all_correct:
        logger.info("✅ TEST PASSED!")
        logger.info(f"   - All {len(all_tasks)} tasks completed")
        logger.info(f"   - Only {len(models)} model loads (one per model)")
        logger.info(f"   - Each model processed exactly {num_jobs} tasks before switching")
    else:
        logger.error("❌ TEST FAILED")
        if completed != len(all_tasks):
            logger.error(f"   - Only {completed}/{len(all_tasks)} tasks completed")
        if len(processor.load_order) != len(models):
            logger.error(f"   - Expected {len(models)} model loads, got {len(processor.load_order)}")
    logger.info("=" * 70)
    
    return all_correct


if __name__ == "__main__":
    success = asyncio.run(run_test())
    exit(0 if success else 1)
