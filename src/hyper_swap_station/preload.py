"""
Pre-Load System Module

Manages RAM pre-loading of model files using vmtouch for fast GPU swaps.
Verifies model files are locked in RAM before GPU loading and provides
graceful degradation on failure.

Requirements: 6.1, 6.2, 6.3, 6.4, 6.5
"""

import asyncio
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


@dataclass
class PreLoadResult:
    """Result of a pre-load operation."""
    model: str
    success: bool
    files_locked: int = 0
    bytes_locked: int = 0
    error: Optional[str] = None


@dataclass
class ModelFiles:
    """Tracked files for a model."""
    model: str
    path: Path
    files: list[Path] = field(default_factory=list)
    total_bytes: int = 0


class PreLoadSystem:
    """
    Pre-load system for managing model files in RAM via vmtouch.
    
    Provides:
    - Verification of model files locked in RAM
    - Async pre-loading with vmtouch
    - Startup pre-load of all configured models
    - Graceful degradation on failure
    
    Requirements: 6.1 - Verify target model files are locked in RAM via vmtouch
    Requirements: 6.2 - Trigger vmtouch locking before proceeding with GPU load
    Requirements: 6.3 - Signal readiness to the Scheduler
    Requirements: 6.4 - Report failure and attempt GPU load with degraded warning
    Requirements: 6.5 - Pre-load all configured models at startup
    """
    
    # File patterns to pre-load (model weights and config)
    MODEL_FILE_PATTERNS = [
        "*.safetensors",
        "*.bin",
        "*.pt",
        "*.pth",
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
    ]
    
    def __init__(self, model_paths: dict[str, Path]):
        """
        Initialize the pre-load system.
        
        Args:
            model_paths: Dictionary mapping model names to their file paths
        """
        self._model_paths = model_paths
        self._model_files: dict[str, ModelFiles] = {}
        self._preload_status: dict[str, PreLoadResult] = {}
        self._lock = asyncio.Lock()
        self._vmtouch_available: Optional[bool] = None
        
        # Discover files for each model
        for model, path in model_paths.items():
            self._model_files[model] = self._discover_model_files(model, path)
    
    def _discover_model_files(self, model: str, path: Path) -> ModelFiles:
        """
        Discover model files to pre-load.
        
        Args:
            model: Model name
            path: Path to model directory
            
        Returns:
            ModelFiles with discovered files
        """
        model_files = ModelFiles(model=model, path=path)
        
        if not path.exists():
            logger.warning(f"Model path does not exist: {path}")
            return model_files
        
        for pattern in self.MODEL_FILE_PATTERNS:
            for file_path in path.glob(pattern):
                if file_path.is_file():
                    model_files.files.append(file_path)
                    model_files.total_bytes += file_path.stat().st_size
        
        logger.debug(
            f"Discovered {len(model_files.files)} files for {model} "
            f"({model_files.total_bytes / (1024**3):.2f} GB)"
        )
        return model_files
    
    async def _check_vmtouch_available(self) -> bool:
        """
        Check if vmtouch is available on the system.
        
        Returns:
            True if vmtouch is available
        """
        if self._vmtouch_available is not None:
            return self._vmtouch_available
        
        self._vmtouch_available = shutil.which("vmtouch") is not None
        if not self._vmtouch_available:
            logger.warning(
                "vmtouch not found in PATH. Pre-loading will be disabled. "
                "Install vmtouch for optimal swap performance."
            )
        return self._vmtouch_available

    async def verify_in_ram(self, model: str) -> bool:
        """
        Check if model files are locked in RAM via vmtouch.
        
        Requirements: 6.1 - Verify target model files are locked in RAM
        
        Args:
            model: Model name to check
            
        Returns:
            True if files are locked in RAM, False otherwise
        """
        if not await self._check_vmtouch_available():
            return False
        
        if model not in self._model_files:
            logger.warning(f"Unknown model: {model}")
            return False
        
        model_info = self._model_files[model]
        if not model_info.files:
            logger.warning(f"No files found for model: {model}")
            return False
        
        try:
            # Use vmtouch -v to check resident pages
            # vmtouch outputs lines like: "file.safetensors [100%] 1234/1234"
            file_paths = [str(f) for f in model_info.files]
            proc = await asyncio.create_subprocess_exec(
                "vmtouch", "-v", *file_paths,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE
            )
            stdout, stderr = await proc.communicate()
            
            if proc.returncode != 0:
                logger.warning(f"vmtouch check failed: {stderr.decode()}")
                return False
            
            # Parse output to check if files are fully resident
            output = stdout.decode()
            total_resident = 0
            total_pages = 0
            
            for line in output.strip().split('\n'):
                # Look for lines with percentage like "[100%]" or "123/456"
                if '/' in line:
                    # Extract resident/total from format like "123/456"
                    parts = line.split()
                    for part in parts:
                        if '/' in part and part[0].isdigit():
                            try:
                                resident, total = part.split('/')
                                total_resident += int(resident)
                                total_pages += int(total)
                            except (ValueError, IndexError):
                                continue
            
            if total_pages == 0:
                return False
            
            # Consider "in RAM" if at least 90% of pages are resident
            resident_ratio = total_resident / total_pages
            is_in_ram = resident_ratio >= 0.9
            
            logger.debug(
                f"Model {model} RAM status: {resident_ratio:.1%} resident "
                f"({total_resident}/{total_pages} pages)"
            )
            return is_in_ram
            
        except Exception as e:
            logger.error(f"Error checking RAM status for {model}: {e}")
            return False
    
    async def preload(self, model: str) -> PreLoadResult:
        """
        Trigger vmtouch locking for model files.
        
        Requirements: 6.2 - Trigger vmtouch locking before GPU load
        Requirements: 6.3 - Signal readiness to the Scheduler
        Requirements: 6.4 - Report failure and attempt with degraded warning
        
        Args:
            model: Model name to pre-load
            
        Returns:
            PreLoadResult with status and details
        """
        async with self._lock:
            if model not in self._model_files:
                result = PreLoadResult(
                    model=model,
                    success=False,
                    error=f"Unknown model: {model}"
                )
                self._preload_status[model] = result
                return result
            
            model_info = self._model_files[model]
            
            if not model_info.files:
                result = PreLoadResult(
                    model=model,
                    success=False,
                    error=f"No files found for model: {model}"
                )
                self._preload_status[model] = result
                return result
            
            if not await self._check_vmtouch_available():
                # Graceful degradation - report but don't fail
                result = PreLoadResult(
                    model=model,
                    success=False,
                    files_locked=0,
                    bytes_locked=0,
                    error="vmtouch not available - proceeding with degraded performance"
                )
                self._preload_status[model] = result
                logger.warning(
                    f"Pre-load skipped for {model}: vmtouch not available. "
                    "GPU load will proceed but may be slower."
                )
                return result
            
            try:
                # Use vmtouch -t to touch (load into RAM) and -l to lock
                file_paths = [str(f) for f in model_info.files]
                proc = await asyncio.create_subprocess_exec(
                    "vmtouch", "-t", "-l", *file_paths,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE
                )
                stdout, stderr = await proc.communicate()
                
                if proc.returncode != 0:
                    error_msg = stderr.decode().strip() or "vmtouch failed"
                    # Graceful degradation
                    result = PreLoadResult(
                        model=model,
                        success=False,
                        error=f"Pre-load failed: {error_msg}"
                    )
                    self._preload_status[model] = result
                    logger.warning(
                        f"Pre-load failed for {model}: {error_msg}. "
                        "GPU load will proceed with degraded performance."
                    )
                    return result
                
                # Success
                result = PreLoadResult(
                    model=model,
                    success=True,
                    files_locked=len(model_info.files),
                    bytes_locked=model_info.total_bytes
                )
                self._preload_status[model] = result
                logger.info(
                    f"Pre-loaded {model}: {result.files_locked} files, "
                    f"{result.bytes_locked / (1024**3):.2f} GB locked in RAM"
                )
                return result
                
            except Exception as e:
                # Graceful degradation on any error
                result = PreLoadResult(
                    model=model,
                    success=False,
                    error=str(e)
                )
                self._preload_status[model] = result
                logger.warning(
                    f"Pre-load error for {model}: {e}. "
                    "GPU load will proceed with degraded performance."
                )
                return result

    async def preload_all(self) -> dict[str, PreLoadResult]:
        """
        Pre-load all configured models into RAM at startup.
        
        Requirements: 6.5 - Pre-load all configured models at startup
        
        Returns:
            Dictionary mapping model names to their PreLoadResult
        """
        results: dict[str, PreLoadResult] = {}
        
        if not self._model_paths:
            logger.info("No models configured for pre-loading")
            return results
        
        logger.info(f"Pre-loading {len(self._model_paths)} models into RAM...")
        
        # Pre-load models concurrently
        tasks = [
            self.preload(model)
            for model in self._model_paths.keys()
        ]
        
        preload_results = await asyncio.gather(*tasks, return_exceptions=True)
        
        for model, result in zip(self._model_paths.keys(), preload_results):
            if isinstance(result, Exception):
                results[model] = PreLoadResult(
                    model=model,
                    success=False,
                    error=str(result)
                )
                logger.error(f"Pre-load exception for {model}: {result}")
            else:
                results[model] = result
        
        # Log summary
        successful = sum(1 for r in results.values() if r.success)
        total_bytes = sum(r.bytes_locked for r in results.values() if r.success)
        logger.info(
            f"Pre-load complete: {successful}/{len(results)} models, "
            f"{total_bytes / (1024**3):.2f} GB total"
        )
        
        return results
    
    def get_status(self, model: str) -> Optional[PreLoadResult]:
        """
        Get the pre-load status for a model.
        
        Args:
            model: Model name
            
        Returns:
            PreLoadResult if available, None otherwise
        """
        return self._preload_status.get(model)
    
    def get_all_status(self) -> dict[str, PreLoadResult]:
        """
        Get pre-load status for all models.
        
        Returns:
            Dictionary of model names to PreLoadResult
        """
        return self._preload_status.copy()
    
    def add_model(self, model: str, path: Path) -> None:
        """
        Add a new model to the pre-load system.
        
        Args:
            model: Model name
            path: Path to model directory
        """
        self._model_paths[model] = path
        self._model_files[model] = self._discover_model_files(model, path)
        logger.info(f"Added model {model} to pre-load system")
    
    def remove_model(self, model: str) -> bool:
        """
        Remove a model from the pre-load system.
        
        Args:
            model: Model name to remove
            
        Returns:
            True if model was removed, False if not found
        """
        if model not in self._model_paths:
            return False
        
        del self._model_paths[model]
        self._model_files.pop(model, None)
        self._preload_status.pop(model, None)
        logger.info(f"Removed model {model} from pre-load system")
        return True
    
    @property
    def models(self) -> list[str]:
        """Get list of configured model names."""
        return list(self._model_paths.keys())
    
    @property
    def vmtouch_available(self) -> Optional[bool]:
        """
        Check if vmtouch availability has been determined.
        
        Returns:
            True/False if checked, None if not yet checked
        """
        return self._vmtouch_available


# Module-level factory function for creating pre-load system
def create_preload_system(model_paths: dict[str, Path]) -> PreLoadSystem:
    """
    Create a PreLoadSystem instance.
    
    Args:
        model_paths: Dictionary mapping model names to their file paths
        
    Returns:
        Configured PreLoadSystem instance
    """
    return PreLoadSystem(model_paths)
