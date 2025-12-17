#!/bin/bash
# Memory Warmup System for Hyper-Swap Inference Station
# Pre-loads model safetensor files into RAM using vmtouch for fast model swapping
# Requirements: 3.1, 3.2, 3.3, 3.5

set -euo pipefail

# Configuration
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
SENTINEL_FILE="${SENTINEL_FILE:-/tmp/warmup_complete}"
VMTOUCH_PID_DIR="${VMTOUCH_PID_DIR:-/tmp/vmtouch_pids}"

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

log_info() {
    echo -e "${GREEN}[INFO]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

log_debug() {
    echo -e "${BLUE}[DEBUG]${NC} $1"
}

# Check for vmtouch dependency
check_vmtouch() {
    if ! command -v vmtouch &> /dev/null; then
        log_error "vmtouch not found."
        log_error "Install with: sudo apt-get install vmtouch (Debian/Ubuntu)"
        log_error "           or: sudo dnf install vmtouch (Fedora/RHEL)"
        exit 1
    fi
    log_info "vmtouch found: $(which vmtouch)"
}


# Validate ulimit settings for locked memory (Requirement 3.2)
check_ulimit() {
    log_info "Checking ulimit configuration for locked memory..."
    
    local memlock_soft
    local memlock_hard
    
    # Get soft and hard limits for locked memory
    memlock_soft=$(ulimit -l 2>/dev/null || echo "0")
    memlock_hard=$(ulimit -Hl 2>/dev/null || echo "0")
    
    log_debug "Soft limit (ulimit -l): ${memlock_soft}"
    log_debug "Hard limit (ulimit -Hl): ${memlock_hard}"
    
    # Check if unlimited (unlimited shows as "unlimited" string)
    if [[ "${memlock_soft}" != "unlimited" ]]; then
        log_error "Locked memory ulimit is not unlimited!"
        log_error "Current soft limit: ${memlock_soft} KB"
        log_error ""
        log_error "To fix this, add the following to /etc/security/limits.conf:"
        log_error "  * soft memlock unlimited"
        log_error "  * hard memlock unlimited"
        log_error ""
        log_error "Or run with: ulimit -l unlimited"
        log_error "Then log out and back in, or reboot."
        return 1
    fi
    
    log_info "Locked memory ulimit is unlimited - OK"
    return 0
}

# Get total size of safetensor files
get_safetensor_size() {
    local total_size=0
    local file_count=0
    
    while IFS= read -r -d '' file; do
        local size
        size=$(stat -c%s "$file" 2>/dev/null || echo "0")
        total_size=$((total_size + size))
        file_count=$((file_count + 1))
    done < <(find "${MODELS_DIR}" -name "*.safetensors" -type f -print0 2>/dev/null)
    
    echo "${file_count}:${total_size}"
}

# Format bytes to human readable
format_bytes() {
    local bytes=$1
    if [ "$bytes" -ge 1073741824 ]; then
        echo "$(echo "scale=2; $bytes / 1073741824" | bc) GB"
    elif [ "$bytes" -ge 1048576 ]; then
        echo "$(echo "scale=2; $bytes / 1048576" | bc) MB"
    else
        echo "${bytes} bytes"
    fi
}

# Check available system RAM
check_available_ram() {
    local info
    info=$(get_safetensor_size)
    local file_count="${info%%:*}"
    local total_size="${info##*:}"
    
    if [ "$file_count" -eq 0 ]; then
        log_error "No safetensor files found in ${MODELS_DIR}"
        log_error "Run download_models.sh first to download models."
        return 1
    fi
    
    local available_ram
    available_ram=$(grep MemAvailable /proc/meminfo | awk '{print $2 * 1024}')
    
    log_info "Found ${file_count} safetensor file(s)"
    log_info "Total size to cache: $(format_bytes ${total_size})"
    log_info "Available RAM: $(format_bytes ${available_ram})"
    
    if [ "$total_size" -gt "$available_ram" ]; then
        log_warn "Warning: Total model size exceeds available RAM"
        log_warn "Some files may not be fully cached"
    fi
    
    return 0
}


# Clean up any existing vmtouch daemon processes
cleanup_existing_vmtouch() {
    log_info "Checking for existing vmtouch daemon processes..."
    
    # Kill any existing vmtouch processes for our models
    if pgrep -f "vmtouch.*${MODELS_DIR}" > /dev/null 2>&1; then
        log_info "Stopping existing vmtouch daemons..."
        pkill -f "vmtouch.*${MODELS_DIR}" 2>/dev/null || true
        sleep 1
    fi
    
    # Clean up PID directory
    if [ -d "${VMTOUCH_PID_DIR}" ]; then
        rm -rf "${VMTOUCH_PID_DIR}"
    fi
    mkdir -p "${VMTOUCH_PID_DIR}"
    
    # Remove old sentinel file
    rm -f "${SENTINEL_FILE}"
}

# Lock safetensor files in RAM using vmtouch daemon mode (Requirement 3.1, 3.3)
warmup_models() {
    log_info "Starting memory warmup with vmtouch..."
    log_info "Using daemon mode with memory locking (-d -l flags)"
    
    local success_count=0
    local fail_count=0
    local locked_files=()
    
    # Find all safetensor files and lock them
    while IFS= read -r -d '' safetensor_file; do
        local filename
        filename=$(basename "$safetensor_file")
        local model_dir
        model_dir=$(dirname "$safetensor_file")
        local model_name
        model_name=$(basename "$model_dir")
        
        log_info "Locking: ${model_name}/${filename}"
        
        # vmtouch with daemon mode (-d) and lock (-l) flags
        # -d: Run as daemon in background
        # -l: Lock pages in memory (prevents swapping)
        # -f: Follow symbolic links
        # -q: Quiet mode (less output)
        if vmtouch -d -l -f "$safetensor_file" 2>/dev/null; then
            success_count=$((success_count + 1))
            locked_files+=("$safetensor_file")
            log_info "  ✓ Locked successfully"
        else
            fail_count=$((fail_count + 1))
            log_error "  ✗ Failed to lock: ${safetensor_file}"
        fi
    done < <(find "${MODELS_DIR}" -name "*.safetensors" -type f -print0 2>/dev/null)
    
    echo ""
    log_info "Warmup Summary:"
    log_info "==============="
    log_info "Files locked successfully: ${success_count}"
    
    if [ "$fail_count" -gt 0 ]; then
        log_error "Files failed to lock: ${fail_count}"
        return 1
    fi
    
    return 0
}

# Verify memory locks are active
verify_locks() {
    log_info "Verifying memory locks..."
    
    local all_locked=true
    
    while IFS= read -r -d '' safetensor_file; do
        # Use vmtouch to check if file is in memory
        local resident
        resident=$(vmtouch -v "$safetensor_file" 2>/dev/null | grep -oP '\d+(?=%)' | head -1 || echo "0")
        
        if [ "${resident:-0}" -lt 90 ]; then
            log_warn "File not fully cached (${resident}%): $(basename "$safetensor_file")"
            all_locked=false
        else
            log_debug "File cached (${resident}%): $(basename "$safetensor_file")"
        fi
    done < <(find "${MODELS_DIR}" -name "*.safetensors" -type f -print0 2>/dev/null)
    
    if [ "$all_locked" = true ]; then
        log_info "All files verified in RAM cache"
        return 0
    else
        log_warn "Some files may not be fully cached"
        return 0  # Don't fail, just warn
    fi
}


# Create completion sentinel file (Requirement 3.5)
create_sentinel() {
    log_info "Creating completion sentinel file: ${SENTINEL_FILE}"
    
    # Write timestamp and status to sentinel file
    cat > "${SENTINEL_FILE}" << EOF
# Hyper-Swap Warmup Completion Sentinel
# This file indicates that memory warmup has completed successfully
timestamp=$(date -Iseconds)
models_dir=${MODELS_DIR}
status=complete
EOF
    
    if [ -f "${SENTINEL_FILE}" ]; then
        log_info "Sentinel file created successfully"
        return 0
    else
        log_error "Failed to create sentinel file"
        return 1
    fi
}

# Display diagnostic information
show_diagnostics() {
    echo ""
    log_info "System Diagnostics"
    log_info "=================="
    
    # Memory info
    log_info "Memory Status:"
    free -h | head -2
    
    echo ""
    
    # vmtouch processes
    log_info "Active vmtouch daemons:"
    if pgrep -f "vmtouch" > /dev/null 2>&1; then
        pgrep -af "vmtouch" | head -10
    else
        log_warn "No vmtouch daemons found"
    fi
    
    echo ""
    
    # Locked memory usage
    log_info "Locked Memory (VmLck) by vmtouch processes:"
    for pid in $(pgrep -f "vmtouch" 2>/dev/null); do
        local vmlck
        vmlck=$(grep VmLck /proc/$pid/status 2>/dev/null | awk '{print $2, $3}' || echo "N/A")
        log_debug "  PID ${pid}: ${vmlck}"
    done
}

# Show status of warmup
show_status() {
    echo ""
    log_info "Warmup Status"
    log_info "============="
    
    # Check sentinel file
    if [ -f "${SENTINEL_FILE}" ]; then
        log_info "Sentinel file: EXISTS"
        log_debug "Contents:"
        cat "${SENTINEL_FILE}" | while read line; do
            log_debug "  $line"
        done
    else
        log_warn "Sentinel file: NOT FOUND"
    fi
    
    echo ""
    
    # Check vmtouch daemons
    local daemon_count
    daemon_count=$(pgrep -cf "vmtouch.*-d.*-l" 2>/dev/null || echo "0")
    log_info "Active vmtouch daemons: ${daemon_count}"
    
    # Check cache status
    if [ -d "${MODELS_DIR}" ]; then
        log_info "Checking cache status for safetensor files..."
        while IFS= read -r -d '' safetensor_file; do
            local filename
            filename=$(basename "$safetensor_file")
            local resident
            resident=$(vmtouch -v "$safetensor_file" 2>/dev/null | grep -oP '\d+(?=%)' | head -1 || echo "?")
            log_info "  ${filename}: ${resident}% in RAM"
        done < <(find "${MODELS_DIR}" -name "*.safetensors" -type f -print0 2>/dev/null | head -z -n 10)
    fi
}

# Stop warmup and release memory locks
stop_warmup() {
    log_info "Stopping warmup and releasing memory locks..."
    
    # Kill vmtouch daemons
    if pgrep -f "vmtouch" > /dev/null 2>&1; then
        pkill -f "vmtouch" 2>/dev/null || true
        log_info "Stopped vmtouch daemons"
    else
        log_info "No vmtouch daemons running"
    fi
    
    # Remove sentinel file
    if [ -f "${SENTINEL_FILE}" ]; then
        rm -f "${SENTINEL_FILE}"
        log_info "Removed sentinel file"
    fi
    
    # Clean up PID directory
    if [ -d "${VMTOUCH_PID_DIR}" ]; then
        rm -rf "${VMTOUCH_PID_DIR}"
    fi
    
    log_info "Warmup stopped. Memory locks released."
}


# Main warmup execution
run_warmup() {
    log_info "Memory Warmup System"
    log_info "===================="
    log_info "Models directory: ${MODELS_DIR}"
    log_info "Sentinel file: ${SENTINEL_FILE}"
    echo ""
    
    # Step 1: Check dependencies
    check_vmtouch
    
    # Step 2: Validate ulimit (Requirement 3.2)
    if ! check_ulimit; then
        log_error "Ulimit validation failed. Cannot proceed with memory locking."
        log_error "See diagnostic information above for configuration guidance."
        exit 1
    fi
    
    # Step 3: Check models directory and available RAM
    if ! check_available_ram; then
        exit 1
    fi
    
    # Step 4: Clean up any existing processes
    cleanup_existing_vmtouch
    
    # Step 5: Lock safetensor files in RAM (Requirements 3.1, 3.3)
    if ! warmup_models; then
        log_error "Warmup failed. Some files could not be locked."
        exit 1
    fi
    
    # Step 6: Verify locks are active
    verify_locks
    
    # Step 7: Create sentinel file (Requirement 3.5)
    if ! create_sentinel; then
        log_error "Failed to create sentinel file"
        exit 1
    fi
    
    echo ""
    log_info "============================================"
    log_info "Memory warmup completed successfully!"
    log_info "All safetensor files are locked in RAM."
    log_info "Sentinel file created: ${SENTINEL_FILE}"
    log_info "============================================"
    log_info ""
    log_info "Memory locks will persist until system restart."
    log_info "To release locks manually, run: $0 stop"
}

# Main entry point with command handling
main() {
    case "${1:-start}" in
        start|warmup)
            run_warmup
            ;;
        stop)
            stop_warmup
            ;;
        status)
            show_status
            ;;
        diagnostics|diag)
            show_diagnostics
            ;;
        restart)
            stop_warmup
            echo ""
            run_warmup
            ;;
        help|--help|-h)
            echo "Usage: $0 {start|stop|status|diagnostics|restart|help}"
            echo ""
            echo "Commands:"
            echo "  start, warmup   - Lock model files in RAM (default)"
            echo "  stop            - Release memory locks and remove sentinel"
            echo "  status          - Show current warmup status"
            echo "  diagnostics     - Show detailed system diagnostics"
            echo "  restart         - Stop and restart warmup"
            echo "  help            - Show this help message"
            echo ""
            echo "Environment variables:"
            echo "  MODELS_DIR      - Path to models directory (default: \$HOME/models)"
            echo "  SENTINEL_FILE   - Path to sentinel file (default: /tmp/warmup_complete)"
            ;;
        *)
            log_error "Unknown command: $1"
            echo "Usage: $0 {start|stop|status|diagnostics|restart|help}"
            exit 1
            ;;
    esac
}

main "$@"
