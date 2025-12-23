Changing DEFAULT_PROMPT_TEMPLATE in src/hyper_swap_station/ensemble_extractor.py flips the
  instruction, but two more things usually need attention:

  - parse_extraction_response() (same file) enforces the current format. If you keep a JSON array
    output, it’ll keep working; if you want a different structure (e.g., “#tag” lines), tweak the
    parsing logic accordingly.
  - Downstream prompt templates (SimilarityVoteSystem.DEFAULT_PROMPT_TEMPLATE and
    PriorityVoteSystem.DEFAULT_PROMPT_TEMPLATE) still talk about “extracted points.” They’ll
    technically work with tags, but you’ll likely want to update the wording so the SLM steps
    interpret the strings as tags rather than prose bullet points.

  So yes, start with the extractor template, but confirm you don’t need parser or downstream prompt
  tweaks to match the new tag style.

  And then maybe someday have diro generate all the prompts in here and then have gemini go back through them with a fine tooth comb 