"""
Document Chunker Module

Splits large documents into processable segments with configurable overlap
and paragraph boundary preservation.
"""

from dataclasses import dataclass
import re


@dataclass
class Chunk:
    """A segment of a document with position tracking."""
    index: int
    content: str
    start_char: int
    end_char: int


class Chunker:
    """
    Split documents into chunks with configurable size and overlap.
    
    Preserves paragraph boundaries where possible to maintain context.
    """
    
    # Pattern to detect paragraph boundaries (double newline or more)
    PARAGRAPH_PATTERN = re.compile(r'\n\s*\n')
    
    def __init__(self, chunk_size: int = 2000, overlap: int = 200):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Maximum size of each chunk in characters (default 2000)
            overlap: Number of overlapping characters between adjacent chunks (default 200)
        """
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if overlap < 0:
            raise ValueError("overlap must be non-negative")
        if overlap >= chunk_size:
            raise ValueError("overlap must be less than chunk_size")
        
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk(self, document: str) -> list[Chunk]:
        """
        Split document into chunks preserving paragraph boundaries.
        
        Args:
            document: The document text to chunk
            
        Returns:
            List of Chunk objects with index and content fields
        """
        if not document:
            return []
        
        # If document is smaller than chunk size, return as single chunk
        if len(document) <= self.chunk_size:
            return [Chunk(
                index=0,
                content=document,
                start_char=0,
                end_char=len(document)
            )]
        
        chunks: list[Chunk] = []
        start = 0
        chunk_index = 0
        
        while start < len(document):
            # Calculate the end position for this chunk
            end = min(start + self.chunk_size, len(document))
            
            # If we're not at the end of the document, try to find a paragraph boundary
            if end < len(document):
                end = self._find_break_point(document, start, end)
            
            # Extract the chunk content
            content = document[start:end]
            
            chunks.append(Chunk(
                index=chunk_index,
                content=content,
                start_char=start,
                end_char=end
            ))
            
            chunk_index += 1
            
            # Move start position, accounting for overlap
            # The next chunk starts (chunk_length - overlap) characters after current start
            chunk_length = end - start
            if chunk_length <= self.overlap:
                # Chunk is smaller than overlap, just move past it
                start = end
            else:
                start = end - self.overlap
            
            # Ensure we make progress
            if start >= len(document):
                break
        
        return chunks
    
    def _find_break_point(self, document: str, start: int, end: int) -> int:
        """
        Find the best break point near the end position.
        
        Prefers paragraph boundaries, falls back to the original end position.
        
        Args:
            document: The full document text
            start: Start position of current chunk
            end: Proposed end position
            
        Returns:
            Adjusted end position at a paragraph boundary if found
        """
        # Look for paragraph boundaries in the last portion of the chunk
        # Search in the last 20% of the chunk for a good break point
        search_start = start + int((end - start) * 0.8)
        search_region = document[search_start:end]
        
        # Find all paragraph boundaries in the search region
        matches = list(self.PARAGRAPH_PATTERN.finditer(search_region))
        
        if matches:
            # Use the last paragraph boundary found
            last_match = matches[-1]
            # Return position after the paragraph break
            return search_start + last_match.end()
        
        return end
