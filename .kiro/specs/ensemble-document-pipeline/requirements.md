# Requirements Document

## Introduction

The Ensemble Document Pipeline is a multi-model document processing system that builds on top of the existing Hyper-Swap Inference Station infrastructure. The system processes large documents through multiple LLMs to extract, deduplicate, and rank key points relevant to a user-defined "Bridge" context (e.g., "Military Logistics"). The pipeline leverages the existing fast model swapping capability (~4-6s) to orchestrate ensemble extraction across multiple models, SLM-based deduplication voting, and priority ranking.

## Glossary

- **Bridge**: User-defined context or topic that guides relevance filtering (e.g., "Military Logistics", "Healthcare Policy")
- **Chunk**: A segment of a document split for processing, typically a few paragraphs
- **Ensemble_Extractor**: System that runs multiple models over the same chunks to maximize extraction coverage
- **Master_List**: Combined list of all extracted points from all models before deduplication
- **SLM**: Small Language Model used for lightweight voting tasks (e.g., Phi-3)
- **Similarity_Vote**: Process where models identify semantically duplicate items in a list
- **Priority_Vote**: Process where models rank items by relevance to the Bridge context
- **Consensus_Threshold**: Configurable number of models that must agree for a deduplication merge
- **Pre_Load**: Process of loading model files into system RAM before GPU loading
- **Look_Ahead**: Background pre-loading of the next predicted model while current model processes
- **System_Prompt_Cache**: Cached tokenized system prompts to avoid re-tokenization overhead

## Requirements

### Requirement 1

**User Story:** As a researcher, I want to upload a large document and have it automatically chunked, so that the system can process it piece by piece.

#### Acceptance Criteria

1. WHEN a document is submitted to the Document_Ingestion_System, THE Chunker SHALL split the document into segments of configurable size (default 2000 characters)
2. WHEN chunking occurs, THE Chunker SHALL preserve paragraph boundaries where possible to maintain context
3. WHEN chunks are created, THE Chunker SHALL include configurable overlap between adjacent chunks (default 200 characters)
4. WHEN chunking completes, THE Document_Ingestion_System SHALL return a list of chunk objects with index and content fields
5. WHEN a document is smaller than the chunk size, THE Chunker SHALL return the entire document as a single chunk

### Requirement 2

**User Story:** As a researcher, I want multiple models to extract key points from my document, so that I get maximum coverage of important information.

#### Acceptance Criteria

1. WHEN extraction begins, THE Ensemble_Extractor SHALL process all chunks through the first configured model before swapping
2. WHEN a model completes all chunks, THE Scheduler SHALL trigger a model swap to the next configured model
3. WHEN extraction runs, THE Ensemble_Extractor SHALL use the Bridge context in the extraction prompt to filter for relevance
4. WHEN a model extracts points, THE Extraction_System SHALL return a structured list of bullet points per chunk
5. WHEN all models complete extraction, THE Ensemble_Extractor SHALL combine results into a Master_List with source attribution

### Requirement 3

**User Story:** As a researcher, I want duplicate points from different models to be merged, so that I get a clean consolidated list.

#### Acceptance Criteria

1. WHEN deduplication begins, THE Similarity_Vote_System SHALL present the Master_List to configured SLM models
2. WHEN an SLM processes the list, THE Similarity_Vote_System SHALL prompt for pairs of semantically equivalent items
3. WHEN SLMs return duplicate pairs, THE Consensus_System SHALL merge pairs that meet the Consensus_Threshold
4. WHEN merging occurs, THE Deduplication_System SHALL preserve the most detailed version of duplicate items
5. WHEN deduplication completes, THE Similarity_Vote_System SHALL return a deduplicated list with merge history

### Requirement 4

**User Story:** As a researcher, I want the final list ranked by relevance to my Bridge topic, so that I can focus on the most important points.

#### Acceptance Criteria

1. WHEN ranking begins, THE Priority_Vote_System SHALL present the deduplicated list to the configured ranking model
2. WHEN the ranking model processes the list, THE Priority_Vote_System SHALL prompt for the top N items relevant to the Bridge
3. WHEN ranking completes, THE Priority_Vote_System SHALL return an ordered list with relevance scores
4. WHEN the user specifies a different N value, THE Priority_Vote_System SHALL adjust the output count accordingly
5. WHEN ranking fails, THE Priority_Vote_System SHALL return the deduplicated list with an error indicator

### Requirement 5

**User Story:** As a system operator, I want the scheduler to use per-model queues, so that requests are batched efficiently before swapping.

#### Acceptance Criteria

1. WHEN requests arrive, THE Queue_System SHALL route them to model-specific queues based on target model
2. WHEN the Scheduler evaluates queues, THE Scheduler SHALL select the model with the longest queue as the winner
3. WHEN a winner is selected, THE Scheduler SHALL process a configurable batch size (default 8) of requests before re-evaluating
4. WHEN the current model queue empties, THE Scheduler SHALL immediately evaluate other queues for the next winner
5. WHEN all queues are empty, THE Scheduler SHALL maintain the current model loaded until idle timeout

### Requirement 6

**User Story:** As a performance engineer, I want models pre-loaded into RAM before GPU loading, so that swap times remain fast.

#### Acceptance Criteria

1. WHEN a model swap is decided, THE Pre_Load_System SHALL verify the target model files are locked in RAM via vmtouch
2. WHEN files are not in RAM, THE Pre_Load_System SHALL trigger vmtouch locking before proceeding with GPU load
3. WHEN pre-loading completes, THE Pre_Load_System SHALL signal readiness to the Scheduler
4. WHEN pre-loading fails, THE Pre_Load_System SHALL report the failure and attempt GPU load anyway with degraded performance warning
5. WHEN the system starts, THE Pre_Load_System SHALL pre-load all configured models into RAM

### Requirement 7

**User Story:** As a performance engineer, I want look-ahead pre-loading, so that the next model is ready in RAM while the current model processes.

#### Acceptance Criteria

1. WHILE the current model processes a batch, THE Look_Ahead_System SHALL analyze queue depths to predict the next model
2. WHEN a next model is predicted, THE Look_Ahead_System SHALL begin background RAM pre-loading for that model
3. WHEN the current batch completes AND a swap is needed, THE Look_Ahead_System SHALL have the target model ready in RAM
4. WHEN prediction is wrong, THE Look_Ahead_System SHALL abort the unnecessary pre-load and start the correct one
5. WHEN look-ahead is disabled, THE Scheduler SHALL fall back to synchronous pre-loading

### Requirement 8

**User Story:** As a performance engineer, I want system prompts cached, so that repeated prompts do not incur tokenization overhead.

#### Acceptance Criteria

1. WHEN a system prompt is first used, THE System_Prompt_Cache SHALL tokenize and store the result keyed by prompt hash
2. WHEN a cached prompt is requested, THE System_Prompt_Cache SHALL return the pre-tokenized version
3. WHEN the cache exceeds configurable size limit, THE System_Prompt_Cache SHALL evict least-recently-used entries
4. WHEN a model changes, THE System_Prompt_Cache SHALL invalidate entries for that model's tokenizer
5. WHEN cache statistics are requested, THE System_Prompt_Cache SHALL report hit rate and memory usage

### Requirement 9

**User Story:** As an API consumer, I want to submit a document processing job and receive results, so that I can integrate this into my workflow.

#### Acceptance Criteria

1. WHEN a job is submitted, THE Pipeline_API SHALL accept document content, Bridge context, and optional configuration
2. WHEN a job starts, THE Pipeline_API SHALL return a job ID for status polling
3. WHEN job status is requested, THE Pipeline_API SHALL return current phase, progress percentage, and partial results if available
4. WHEN a job completes, THE Pipeline_API SHALL return the ranked list with full provenance information
5. WHEN a job fails, THE Pipeline_API SHALL return error details and any partial results extracted before failure
</content>
</invoke>