#! /bin/bash

# This script is used to run inference on a trained model.
# On GPU, nnU-Net (PyTorch) is used. With "-device cpu", inference runs with
# OpenVINO instead (5-fold ensemble, no TTA). Add "--pytorch" to force the
# original nnU-Net PyTorch CPU inference.

python3 /assets/avnir_iips_banner.py

DEVICE=cuda
FORCE_PYTORCH=0
NNUNET_ARGS=()
OPENVINO_ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        -device)
            DEVICE="$2"
            NNUNET_ARGS+=("$1" "$2")
            shift 2
            ;;
        -step_size)
            OPENVINO_ARGS+=(--step-size "$2")
            NNUNET_ARGS+=("$1" "$2")
            shift 2
            ;;
        -f)
            # nnU-Net accepts several folds after -f (e.g. -f 0 1 2)
            NNUNET_ARGS+=("$1")
            OPENVINO_ARGS+=(--folds)
            shift
            while [ $# -gt 0 ] && [ "${1#-}" = "$1" ]; do
                NNUNET_ARGS+=("$1")
                OPENVINO_ARGS+=("$1")
                shift
            done
            ;;
        --pytorch)
            FORCE_PYTORCH=1
            shift
            ;;
        *)
            NNUNET_ARGS+=("$1")
            shift
            ;;
    esac
done

python3 /assets/preprocess.py --input_folder /input --output_folder /preprocessed

for file in /preprocessed/*; do
    if [ "${file##*_}" != "0000.nii.gz" ]; then
        mv "$file" "${file%.nii.gz}_0000.nii.gz"
    fi
done

if [ "$DEVICE" = "cpu" ] && [ "$FORCE_PYTORCH" = "0" ]; then
    echo "Running CPU inference with OpenVINO (TTA disabled). Use --pytorch to run nnU-Net PyTorch on CPU instead."
    python3 /assets/nnunet_openvino.py predict \
        --runtime-dir "$OPENVINO_RUNTIME_DIR" \
        --input /preprocessed \
        --output /output/results \
        "${OPENVINO_ARGS[@]}"
else
    nnUNetv2_predict -i /preprocessed -o /output/results -d 003 -c 3d_fullres "${NNUNET_ARGS[@]}"
fi
