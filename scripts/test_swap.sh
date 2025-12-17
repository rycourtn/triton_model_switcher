#!/bin/bash
# Model Swap Test Script for Hyper-Swap Inference Station
# Tests rapid model switching between two models with RAM caching
#
# Prerequisites:
# 1. Models downloaded: ./scripts/download_models.sh
# 2. Triton configs created: uv run python3 scripts/create_configs.py
# 3. Models warmed up in RAM: ./scripts/warmup.sh
# 4. Triton server running: ./scripts/start_triton.sh
# 5. FastAPI router running: uv run uvicorn hyper_swap_station.router:app --host 0.0.0.0 --port 8080

set -euo pipefail

# Configuration
ROUTER_URL="${ROUTER_URL:-http://localhost:9000}"
API_KEY="${API_KEY:-my-secret-key}"
MODEL_1="${MODEL_1:-Llama_3_1_8B_Instruct}"
MODEL_2="${MODEL_2:-Mistral_7B_Instruct_v0_3}"
WARMUP_REQUESTS=3
SWAP_ITERATIONS=5

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
NC='\033[0m'

log_info() { echo -e "${GREEN}[INFO]${NC} $1"; }
log_warn() { echo -e "${YELLOW}[WARN]${NC} $1"; }
log_error() { echo -e "${RED}[ERROR]${NC} $1"; }
log_step() { echo -e "${BLUE}[STEP]${NC} $1"; }
log_time() { echo -e "${CYAN}[TIME]${NC} $1"; }

# Check if router is running
check_router() {
    log_step "Checking if router is accessible..."
    if curl -s -o /dev/null -w "%{http_code}" "${ROUTER_URL}/" | grep -q "200"; then
        log_info "Router is running at ${ROUTER_URL}"
        return 0
    else
        log_error "Router not accessible at ${ROUTER_URL}"
        log_error "Start it with: uv run uvicorn hyper_swap_station.router:app --host 0.0.0.0 --port 8080"
        return 1
    fi
}

# Get current stats
get_stats() {
    curl -s -H "X-API-KEY: ${API_KEY}" "${ROUTER_URL}/stats" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    model = data.get('current_model', 'none')
    queue = data.get('queue_depth', 0)
    gpu = data.get('gpu_memory', 'unknown')
    print(f'Model: {model} | Queue: {queue} | GPU: {gpu}')
except:
    print('Error parsing stats')
"
}

# Get current model name only
get_current_model() {
    curl -s -H "X-API-KEY: ${API_KEY}" "${ROUTER_URL}/stats" | python3 -c "
import sys, json
try:
    data = json.load(sys.stdin)
    model = data.get('current_model')
    print(model if model else 'None')
except:
    print('None')
"
}

# Send inference request and measure time
send_request() {
    local model="$1"
    local prompt="$2"
    local start_time end_time duration
    
    start_time=$(date +%s.%N)
    
    response=$(curl -s -X POST "${ROUTER_URL}/v1/inference" \
        -H "X-API-KEY: ${API_KEY}" \
        -H "Content-Type: application/json" \
        -d "{
            \"model\": \"${model}\",
            \"prompt\": \"${prompt}\",
            \"max_tokens\": 50,
            \"temperature\": 0.7
        }")
    
    end_time=$(date +%s.%N)
    duration=$(echo "$end_time - $start_time" | bc)
    
    echo "${duration}"
}

# Warmup a model with multiple requests
warmup_model() {
    local model="$1"
    log_step "Warming up ${model} with ${WARMUP_REQUESTS} requests..."
    
    for i in $(seq 1 ${WARMUP_REQUESTS}); do
        local duration
        duration=$(send_request "${model}" "Hello, this is warmup request ${i}. Please respond briefly.")
        log_info "  Request ${i}: ${duration}s"
        sleep 0.5
    done
    
    log_info "${model} warmed up and loaded in VRAM"
}

# Test model swap timing
test_swap() {
    local from_model="$1"
    local to_model="$2"
    
    log_step "Testing swap: ${from_model} -> ${to_model}" >&2
    
    # Send request to trigger swap
    local start_time end_time swap_duration
    start_time=$(date +%s.%N)
    
    local duration
    duration=$(send_request "${to_model}" "Hello! Please respond with a brief greeting.")
    
    end_time=$(date +%s.%N)
    swap_duration=$(echo "$end_time - $start_time" | bc)
    
    log_time "Swap + inference time: ${swap_duration}s (inference: ${duration}s)" >&2
    
    echo "${swap_duration}"
}

# Unload a specific model via admin endpoint
unload_model() {
    log_step "Unloading model via admin endpoint..."
    
    local response
    response=$(curl -s -X POST "${ROUTER_URL}/admin/unload" \
        -H "X-API-KEY: ${API_KEY}" \
        -H "Content-Type: application/json" 2>/dev/null || echo '{"error": "endpoint not found"}')
    
    if echo "$response" | grep -q '"success": true' || echo "$response" | grep -q '"success":true'; then
        log_info "Model unloaded successfully"
        sleep 2
        return 0
    else
        log_warn "Unload may have failed: $response"
        return 1
    fi
}

# Prepare the system - ensure MODEL_1 is loaded
prepare_system() {
    local current_model
    current_model=$(get_current_model)
    
    log_step "Checking current system state..."
    log_info "Currently loaded model: ${current_model}"
    
    if [ "$current_model" = "$MODEL_1" ]; then
        log_info "${MODEL_1} is already loaded - skipping warmup phase"
        return 0  # Already have MODEL_1 loaded
    elif [ "$current_model" = "$MODEL_2" ]; then
        log_info "${MODEL_2} is loaded - unloading to start fresh with ${MODEL_1}"
        unload_model
        sleep 2
        return 1  # Need to load MODEL_1
    elif [ "$current_model" = "None" ] || [ -z "$current_model" ]; then
        log_info "No model loaded - will load ${MODEL_1}"
        return 1  # Need to load MODEL_1
    else
        log_info "Unknown model '${current_model}' loaded - unloading"
        unload_model
        sleep 2
        return 1  # Need to load MODEL_1
    fi
}

# Main test sequence
main() {
    echo ""
    echo "=========================================="
    echo "  Hyper-Swap Model Switching Test"
    echo "=========================================="
    echo ""
    
    # Check prerequisites
    check_router || exit 1
    
    echo ""
    log_info "Current system state:"
    get_stats
    echo ""
    
    # Check what's loaded and prepare accordingly
    if prepare_system; then
        # MODEL_1 already loaded, just do a quick warmup request
        log_step "Phase 1: Quick warmup for already-loaded ${MODEL_1}"
        echo "----------------------------------------"
        local duration
        duration=$(send_request "${MODEL_1}" "Quick warmup request.")
        log_info "Warmup request: ${duration}s"
    else
        # Need to load MODEL_1
        log_step "Phase 1: Loading ${MODEL_1} into VRAM"
        echo "----------------------------------------"
        warmup_model "${MODEL_1}"
    fi
    echo ""
    log_info "Stats after warmup:"
    get_stats
    echo ""
    
    # Wait for RAM cache to stabilize
    log_info "Waiting 5s for RAM cache to stabilize..."
    sleep 5
    
    # Phase 2: Test swapping back and forth
    log_step "Phase 2: Testing rapid model swaps"
    echo "----------------------------------------"
    
    declare -a swap_times=()
    local current_model="${MODEL_1}"
    local next_model="${MODEL_2}"
    
    for i in $(seq 1 ${SWAP_ITERATIONS}); do
        echo ""
        log_info "Swap iteration ${i}/${SWAP_ITERATIONS}"
        
        local swap_time
        swap_time=$(test_swap "${current_model}" "${next_model}")
        swap_times+=("${swap_time}")
        
        # Swap model references
        local temp="${current_model}"
        current_model="${next_model}"
        next_model="${temp}"
        
        # Brief pause between swaps
        sleep 2
    done
    
    # Phase 3: Summary
    echo ""
    echo "=========================================="
    log_step "Test Summary"
    echo "=========================================="
    echo ""
    
    log_info "Swap times (seconds):"
    local total=0
    for i in "${!swap_times[@]}"; do
        # The swap_time should now be clean (just the number)
        local clean_time="${swap_times[$i]}"
        log_info "  Swap $((i+1)): ${clean_time}s"
        total=$(echo "$total + $clean_time" | bc 2>/dev/null || echo "$total")
    done
    
    local avg
    local count=${#swap_times[@]}
    if [ "$count" -gt 0 ] && [ "$(echo "$total > 0" | bc)" -eq 1 ]; then
        avg=$(echo "scale=3; $total / $count" | bc)
    else
        avg="0"
    fi
    echo ""
    log_time "Average swap time: ${avg}s"
    log_time "Total test time: ${total}s"
    
    echo ""
    log_info "Final system state:"
    get_stats
    echo ""
    
    if [ "$(echo "$avg < 5.0" | bc -l 2>/dev/null || echo 0)" -eq 1 ]; then
        log_info "✓ Swap times are within acceptable range (<5s)"
    else
        log_warn "⚠ Swap times are higher than expected (>5s)"
        log_warn "  Check if models are properly cached in RAM with vmtouch"
    fi
}

main "$@"
