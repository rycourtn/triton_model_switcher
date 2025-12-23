ryan-courtney@ryan-courtney-MS-7D75:~/Desktop/router$ curl -s http://localhost:8080/pipeline/jobs/17e0ffe1-4c91-41c7-98d9-d3a2f9f68d14/results -H "X-API-KEY: my-secret-key" | python3 -m json.tool
{
    "job_id": "17e0ffe1-4c91-41c7-98d9-d3a2f9f68d14",
    "ranked_items": [
        {
            "content": "Picketts Charge on the third day was a devastating failure for the Confederates.",
            "rank": 1,
            "relevance_score": 0.95,
            "original_index": 5,
            "source_model": "mistral_bls",
            "source_chunk": 0
        },
        {
            "content": "The battle marked a turning point in the war.",
            "rank": 2,
            "relevance_score": 0.98,
            "original_index": 4,
            "source_model": "mistral_bls",
            "source_chunk": 0
        },
        {
            "content": "The Union victory ended Lees invasion of the North.",
            "rank": 3,
            "relevance_score": 0.88,
            "original_index": 12,
            "source_model": "llama_bls",
            "source_chunk": 0
        },
        {
            "content": "It was the bloodiest battle of the Civil War with over 50,000 casualties.",
            "rank": 4,
            "relevance_score": 0.95,
            "original_index": 1,
            "source_model": "mistral_bls",
            "source_chunk": 0
        },
        {
            "content": "General George Meade commanded the Union Army.",
            "rank": 5,
            "relevance_score": 0.82,
            "original_index": 3,
            "source_model": "mistral_bls",
            "source_chunk": 0
        }
    ],
    "stats": {
        "total_chunks": 1,
        "extraction_time_s": 48.998505,
        "dedup_time_s": 24.396124,
        "ranking_time_s": 31.361633,
        "models_used": [
            "mistral_bls",
            "llama_bls",
            "Qwen2_5_7B_Instruct_bls",
            "gemma_2_9b_it_bls"
        ],
        "swaps_performed": 4
    }
}
ryan-courtney@ryan-courtney-MS-7D75:~/Desktop/router$