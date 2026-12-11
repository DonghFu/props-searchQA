#!/usr/bin/env bash
set -euo pipefail

repo="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
data="$repo/assets/data"
retrieval="$repo/assets/retrieval"
model="$repo/assets/model"
config="$repo/configs/searchqa.yaml"
run=""
profile=()
prepare_only=0

usage() {
    cat <<'HELP'
Usage: ./run.sh --run-dir PATH [--data-dir PATH] [--retrieval-dir PATH]
                [--model-dir PATH] [--config PATH] [--smoke] [--prepare-only]
Defaults for data, retrieval and model live under assets/ in the repository.
--smoke runs one training update without validation or checkpointing.
--prepare-only checks input files and writes the resolved recipe without starting Ray.
HELP
}

while (($#)); do
    case "$1" in
        --run-dir|--data-dir|--retrieval-dir|--model-dir|--config)
            if (($# < 2)); then usage >&2; exit 2; fi
            case "$1" in
                --run-dir) run="$2" ;;
                --data-dir) data="$2" ;;
                --retrieval-dir) retrieval="$2" ;;
                --model-dir) model="$2" ;;
                --config) config="$2" ;;
            esac
            shift 2 ;;
        --smoke) profile=(--smoke); shift ;;
        --prepare-only) prepare_only=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) usage >&2; exit 2 ;;
    esac
done
if [[ -z "$run" ]]; then usage >&2; exit 2; fi

python_bin="${PYTHON:-python}"
export SEARCHQA_RETRIEVER_PORT="${SEARCHQA_RETRIEVER_PORT:-54485}"
configure_args=(--run-dir "$run" --data-dir "$data" --retrieval-dir "$retrieval"
                --model-dir "$model" --config "$config" --port "$SEARCHQA_RETRIEVER_PORT")
if ((${#profile[@]})); then configure_args+=("${profile[@]}"); fi
"$python_bin" "$repo/scripts/configure_run.py" "${configure_args[@]}"
if ((prepare_only)); then exit 0; fi
if [[ -z "${DEEPSEEK_API_KEY:-}${DEEPSEEK_KEY_FILE:-}" ]]; then
    echo "Set DEEPSEEK_API_KEY or DEEPSEEK_KEY_FILE before training." >&2
    exit 2
fi

export SEARCHQA_RUN="$(cd "$run" && pwd)"
export SEARCHQA_RETRIEVAL_DIR="$(cd "$retrieval" && pwd)"
export SEARCHQA_DATA_DIR="$(cd "$data" && pwd)"
export SEARCHQA_RUNTIME="$repo"
export SEARCHQA_CORPUS_DIR="${SEARCHQA_CORPUS_DIR:-${TMPDIR:-/tmp}/props-searchqa-corpus}"
export SEARCHQA_LOCAL="$(mktemp -d "${TMPDIR:-/tmp}/props-searchqa-run.XXXXXX")"
export PYTHONPATH="$repo/runtime:$repo/src${PYTHONPATH:+:$PYTHONPATH}"
export PROPS_SHARED_READ_ROOTS="${PROPS_SHARED_READ_ROOTS:-$SEARCHQA_RUN:$SEARCHQA_DATA_DIR:$SEARCHQA_RETRIEVAL_DIR}"
export PROPS_SHARED_READ_RETRY="${PROPS_SHARED_READ_RETRY:-1}"
export SEARCHQA_RETRIEVAL_THREADS="${SEARCHQA_RETRIEVAL_THREADS:-20}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
exec "$python_bin" -u "$repo/runtime/supervisor.py"
