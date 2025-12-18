# How To Run - TensorRT-LLM Model Swapping

## Quick Start (3 terminals)

### Terminal 1: Triton Server
```bash
./scripts/start_triton_trtllm.sh stop && ./scripts/start_triton_trtllm.sh
```

### Terminal 2: FastAPI Router
```bash
uv run uvicorn hyper_swap_station.router:app --host 0.0.0.0 --port 8080
```

### Terminal 3: Test Model Swapping
```bash
ROUTER_URL=http://localhost:8080 MODEL_1=Llama_3_1_8B_Instruct_trt MODEL_2=Mistral_7B_Instruct_v0_3_trt ./scripts/test_swap.sh
```

## Useful Commands

### Check Triton logs
```bash
docker logs -f triton-trtllm
```

### Check GPU memory
```bash
nvidia-smi
```

### Manual inference test
```bash
curl -X POST http://localhost:8080/v1/inference \
  -H "X-API-KEY: my-secret-key" \
  -H "Content-Type: application/json" \
  -d '{"model": "Llama_3_1_8B_Instruct_trt", "prompt": "Hello!", "max_tokens": 50}'
```

### Check router stats
```bash
curl -H "X-API-KEY: my-secret-key" http://localhost:8080/stats
```

## Re-convert Models (if needed)
```bash
./scripts/convert_in_container.sh
```
