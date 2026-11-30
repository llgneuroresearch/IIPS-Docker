#!/usr/bin/env python3
"""
Minimal nnU-Net v2 -> OpenVINO CPU deployment helper with multi-fold ensembling.

Two phases:
  1) convert: reconstruct one or more trained nnU-Net folds and export one OpenVINO IR per fold.
  2) predict: load only OpenVINO IR(s) + plans.json + dataset.json, clip CT to a fixed HU window,
     run nnU-Net preprocessing/export, use batched 2D sliding-window inference when requested,
     and infer each patch batch with every OpenVINO fold before averaging fold logits.

Designed for single-channel nnU-Net v2 models. TTA/mirroring is intentionally disabled for speed
and to keep the runtime wrapper small.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import openvino as ov
import openvino.properties.hint as hints
import torch
from tqdm import tqdm

from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
from nnunetv2.inference.sliding_window_prediction import compute_gaussian
from nnunetv2.utilities.plans_handling.plans_handler import PlansManager
from nnunetv2.utilities.label_handling.label_handling import determine_num_input_channels


DEFAULT_HU_MIN = -10.0
DEFAULT_HU_MAX = 140.0
DEFAULT_FOLDS = ("0", "1", "2", "3", "4")


class _NoOpNetwork:
    """Satisfies parent nnUNetPredictor calls; actual patch inference uses OpenVINO."""

    def to(self, *args, **kwargs):
        return self

    def eval(self):
        return self


class OpenVINONNUNetPredictor(nnUNetPredictor):
    """Reuse nnU-Net preprocessing/sliding window/export, with OpenVINO fold ensemble forwards."""

    def __init__(
        self,
        tile_step_size: float = 0.5,
        verbose: bool = False,
        allow_tqdm: bool = True,
        batch_size: int = 8,
    ):
        super().__init__(
            tile_step_size=tile_step_size,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=False,
            device=torch.device("cpu"),
            verbose=verbose,
            verbose_preprocessing=verbose,
            allow_tqdm=allow_tqdm,
        )
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        self.batch_size = int(batch_size)
        self.ov_core = None
        self.ov_compiled_models = []
        self.ov_outputs = []
        self.runtime_folds = []

    def initialize_from_runtime_folder(self, runtime_dir: Path, folds=None):
        runtime_dir = Path(runtime_dir)
        manifest_path = runtime_dir / "runtime_config.json"
        plans_path = runtime_dir / "plans.json"
        dataset_path = runtime_dir / "dataset.json"

        for p in (manifest_path, plans_path, dataset_path):
            if not p.is_file():
                raise FileNotFoundError(f"Required runtime file not found: {p}")

        with manifest_path.open("r", encoding="utf-8") as f:
            manifest = json.load(f)
        with plans_path.open("r", encoding="utf-8") as f:
            plans = json.load(f)
        with dataset_path.open("r", encoding="utf-8") as f:
            dataset_json = json.load(f)

        # New multi-fold manifest. Also accept the original single-fold bundle for backwards compatibility.
        model_entries = manifest.get("models")
        if model_entries is None:
            legacy_model = runtime_dir / "model.xml"
            legacy_weights = runtime_dir / "model.bin"
            for p in (legacy_model, legacy_weights):
                if not p.is_file():
                    raise FileNotFoundError(
                        f"No multi-fold model list in manifest and legacy runtime file is missing: {p}"
                    )
            model_entries = [{
                "fold": str(manifest.get("source_fold", "0")),
                "xml": "model.xml",
                "bin": "model.bin",
            }]

        if not model_entries:
            raise RuntimeError("runtime_config.json contains no OpenVINO models")

        # Optional subset of the converted folds (e.g. a single fold for comparison runs).
        if folds:
            folds = [str(f) for f in folds]
            available = [str(entry["fold"]) for entry in model_entries]
            missing = [f for f in folds if f not in available]
            if missing:
                raise ValueError(f"Requested fold(s) {missing} not in runtime bundle (available: {available})")
            model_entries = [entry for entry in model_entries if str(entry["fold"]) in folds]

        plans_manager = PlansManager(plans)
        configuration_manager = plans_manager.get_configuration(manifest["configuration"])

        self.plans_manager = plans_manager
        self.configuration_manager = configuration_manager
        self.dataset_json = dataset_json
        self.label_manager = plans_manager.get_label_manager(dataset_json)
        self.allowed_mirroring_axes = None
        self.list_of_parameters = []  # parent checkpoint loop is intentionally bypassed
        self.trainer_name = manifest.get("trainer_name", "OpenVINO runtime")
        self.network = _NoOpNetwork()

        self.ov_core = ov.Core()
        try:
            self.ov_core.set_property("CPU", {hints.execution_mode: hints.ExecutionMode.PERFORMANCE})
        except Exception:
            pass

        compile_config = {hints.performance_mode: hints.PerformanceMode.LATENCY}
        try:
            compile_config[hints.enable_cpu_pinning()] = True
        except Exception:
            pass

        self.ov_compiled_models = []
        self.ov_outputs = []
        self.runtime_folds = []

        for entry in model_entries:
            fold = str(entry["fold"])
            xml_path = runtime_dir / entry["xml"]
            bin_path = runtime_dir / entry.get("bin", Path(entry["xml"]).with_suffix(".bin").name)
            for p in (xml_path, bin_path):
                if not p.is_file():
                    raise FileNotFoundError(f"Required OpenVINO fold file not found: {p}")

            model = self.ov_core.read_model(str(xml_path))

            # The converted IR is stored with batch=1. For 2D inference we can reuse the
            # same IR and reshape it once, before compilation, to a fixed larger batch.
            # Static batches are intentional here: they avoid dynamic-shape overhead.
            if len(self.configuration_manager.patch_size) == 2 and self.batch_size > 1:
                num_input_channels = determine_num_input_channels(
                    self.plans_manager, self.configuration_manager, self.dataset_json
                )
                batch_shape = [
                    self.batch_size,
                    int(num_input_channels),
                    *[int(x) for x in self.configuration_manager.patch_size],
                ]
                model.reshape(batch_shape)

            try:
                compiled = self.ov_core.compile_model(model, "CPU", config=compile_config)
            except Exception as exc:
                print(f"OpenVINO CPU hint fallback for fold {fold}: {exc}")
                compiled = self.ov_core.compile_model(
                    model, "CPU", config={hints.performance_mode: hints.PerformanceMode.LATENCY}
                )

            self.ov_compiled_models.append(compiled)
            self.ov_outputs.append(compiled.output(0))
            self.runtime_folds.append(fold)

        return manifest

    def _internal_maybe_mirror_and_predict(self, x: torch.Tensor) -> torch.Tensor:
        if self.use_mirroring:
            raise RuntimeError("This minimal OpenVINO wrapper intentionally disables TTA/mirroring.")
        if not self.ov_compiled_models:
            raise RuntimeError("OpenVINO runtime has not been initialized")

        x_np = x.detach().cpu().contiguous().numpy()

        # Average raw fold logits for this patch. We accumulate rather than stack to keep RAM small.
        ensemble = None
        for compiled, output in zip(self.ov_compiled_models, self.ov_outputs):
            result = compiled(x_np)
            fold_logits = np.asarray(result[output])
            if ensemble is None:
                ensemble = np.array(fold_logits, dtype=np.float32, copy=True)
            else:
                ensemble += fold_logits.astype(np.float32, copy=False)

        if len(self.ov_compiled_models) > 1:
            ensemble *= 1.0 / len(self.ov_compiled_models)

        return torch.from_numpy(ensemble)

    @torch.inference_mode()
    def _internal_predict_sliding_window_return_logits(
        self,
        data: torch.Tensor,
        slicers,
        do_on_device: bool = True,
    ):
        """
        Batch 2D nnU-Net tiles/slices before each OpenVINO call.

        nnU-Net represents a preprocessed 2D case as [C, Z, H, W]. Each
        sliding-window slicer selects one [C, patch_H, patch_W] tile. The
        stock predictor sends those tiles through the network one at a time.
        Here we stack up to batch_size tiles into [B, C, patch_H, patch_W],
        run all OpenVINO folds on that batch, average fold logits, and scatter
        the results back into nnU-Net's normal Gaussian accumulation buffers.

        3D models, and 2D runs with --batch-size 1, use nnU-Net's original
        implementation unchanged.
        """
        is_2d = len(self.configuration_manager.patch_size) == 2
        if not is_2d or self.batch_size == 1:
            return super()._internal_predict_sliding_window_return_logits(
                data, slicers, do_on_device
            )

        # This wrapper runs OpenVINO on CPU, so nnU-Net's accumulation buffers
        # stay on CPU as well. Keep fp16 accumulation to match nnU-Net's stock
        # memory-efficient sliding-window implementation.
        results_device = self.device if do_on_device else torch.device("cpu")
        predicted_logits = None
        n_predictions = None
        gaussian = None

        try:
            data = data.to(results_device)
            predicted_logits = torch.zeros(
                (self.label_manager.num_segmentation_heads, *data.shape[1:]),
                dtype=torch.half,
                device=results_device,
            )
            n_predictions = torch.zeros(
                data.shape[1:], dtype=torch.half, device=results_device
            )

            if self.use_gaussian:
                gaussian = compute_gaussian(
                    tuple(self.configuration_manager.patch_size),
                    sigma_scale=1.0 / 8,
                    value_scaling_factor=10,
                    device=results_device,
                )
            else:
                gaussian = 1

            with tqdm(
                total=len(slicers),
                disable=not self.allow_tqdm,
                desc=f"2D batch={self.batch_size}",
            ) as pbar:
                for start in range(0, len(slicers), self.batch_size):
                    batch_slicers = slicers[start : start + self.batch_size]
                    real_count = len(batch_slicers)

                    # data[sl] has shape [C, patch_H, patch_W] for a 2D nnU-Net.
                    patches = [
                        torch.clone(data[sl], memory_format=torch.contiguous_format)
                        for sl in batch_slicers
                    ]

                    # The OpenVINO model is compiled for a fixed batch size. Pad
                    # only the final partial batch and ignore those outputs later.
                    if real_count < self.batch_size:
                        pad_patch = torch.zeros_like(patches[0])
                        patches.extend(
                            pad_patch.clone()
                            for _ in range(self.batch_size - real_count)
                        )

                    workon = torch.stack(patches, dim=0).contiguous().to(self.device)
                    batch_prediction = self._internal_maybe_mirror_and_predict(workon)
                    batch_prediction = batch_prediction[:real_count].to(results_device)

                    for j, sl in enumerate(batch_slicers):
                        prediction = batch_prediction[j]
                        if self.use_gaussian:
                            prediction = prediction * gaussian
                        predicted_logits[sl] += prediction
                        n_predictions[sl[1:]] += gaussian

                    pbar.update(real_count)

            torch.div(predicted_logits, n_predictions, out=predicted_logits)
            if torch.any(torch.isinf(predicted_logits)):
                raise RuntimeError(
                    "Encountered inf in predicted array. Try --batch-size 1 to "
                    "confirm whether the issue is unrelated to batching."
                )
            return predicted_logits
        finally:
            # Let Python release batch temporaries as soon as this case completes.
            pass

    def predict_logits_from_preprocessed_data(self, data: torch.Tensor) -> torch.Tensor:
        # Bypass nnU-Net's PyTorch checkpoint-ensemble loop. The OpenVINO ensemble happens per patch above.
        return self.predict_sliding_window_return_logits(data)


def _load_json(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(obj, path: Path):
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")


def _normalize_folds(args):
    # --fold is retained for backwards compatibility with the first package.
    if getattr(args, "fold", None) is not None:
        folds = [str(args.fold)]
    elif getattr(args, "folds", None):
        folds = [str(f) for f in args.folds]
    else:
        folds = list(DEFAULT_FOLDS)

    if len(set(folds)) != len(folds):
        raise ValueError(f"Duplicate folds are not allowed: {folds}")
    return folds


def _load_fold_checkpoint_metadata(model_dir: Path, fold: str, checkpoint_name: str):
    checkpoint_path = model_dir / f"fold_{fold}" / checkpoint_name
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Required checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=torch.device("cpu"), weights_only=False)
    return checkpoint_path, checkpoint


def convert(args):
    model_dir = Path(args.model_dir).resolve()
    runtime_dir = Path(args.runtime_dir).resolve()
    runtime_dir.mkdir(parents=True, exist_ok=True)

    plans_path = model_dir / "plans.json"
    dataset_path = model_dir / "dataset.json"
    for p in (plans_path, dataset_path):
        if not p.is_file():
            raise FileNotFoundError(f"Required model file not found: {p}")

    folds = _normalize_folds(args)
    print(f"Folds to convert: {', '.join(folds)}")

    # Validate metadata across all folds before writing model files.
    fold_metadata = []
    configuration_name = None
    trainer_name = None
    for fold in folds:
        checkpoint_path, checkpoint = _load_fold_checkpoint_metadata(model_dir, fold, args.checkpoint)
        fold_configuration = checkpoint["init_args"]["configuration"]
        fold_trainer = checkpoint["trainer_name"]
        if configuration_name is None:
            configuration_name = fold_configuration
            trainer_name = fold_trainer
        else:
            if fold_configuration != configuration_name:
                raise RuntimeError(
                    f"Fold {fold} uses configuration {fold_configuration!r}, expected {configuration_name!r}"
                )
            if fold_trainer != trainer_name:
                raise RuntimeError(
                    f"Fold {fold} uses trainer {fold_trainer!r}, expected {trainer_name!r}"
                )
        fold_metadata.append((fold, checkpoint_path))

    models_manifest = []
    expected_patch_size = None
    expected_num_input_channels = None

    for fold, checkpoint_path in fold_metadata:
        predictor = nnUNetPredictor(
            tile_step_size=0.5,
            use_gaussian=True,
            use_mirroring=False,
            perform_everything_on_device=False,
            device=torch.device("cpu"),
            verbose=False,
            verbose_preprocessing=False,
            allow_tqdm=False,
        )
        predictor.initialize_from_trained_model_folder(
            str(model_dir),
            use_folds=(fold,),
            checkpoint_name=args.checkpoint,
        )

        # Be explicit: the network being exported must contain this fold's weights.
        if predictor.list_of_parameters:
            predictor.network.load_state_dict(predictor.list_of_parameters[0])
        predictor.network.eval()

        num_input_channels = determine_num_input_channels(
            predictor.plans_manager,
            predictor.configuration_manager,
            predictor.dataset_json,
        )
        if num_input_channels != 1:
            raise RuntimeError(
                f"This minimal wrapper is intentionally single-channel; model has {num_input_channels} channels."
            )

        patch_size = tuple(int(x) for x in predictor.configuration_manager.patch_size)
        if expected_patch_size is None:
            expected_patch_size = patch_size
            expected_num_input_channels = num_input_channels
        elif patch_size != expected_patch_size or num_input_channels != expected_num_input_channels:
            raise RuntimeError(
                f"Fold {fold} architecture/input mismatch: patch={patch_size}, channels={num_input_channels}; "
                f"expected patch={expected_patch_size}, channels={expected_num_input_channels}"
            )

        example_input = torch.randn(1, num_input_channels, *patch_size, dtype=torch.float32)
        safe_fold = str(fold).replace(os.sep, "_")
        xml_name = f"model_fold{safe_fold}.xml"
        bin_name = f"model_fold{safe_fold}.bin"

        print(
            f"Converting fold {fold}: configuration={configuration_name}, "
            f"patch_size={patch_size}, checkpoint={checkpoint_path.name}"
        )
        ov_model = ov.convert_model(predictor.network, example_input=example_input)
        ov.save_model(
            ov_model,
            str(runtime_dir / xml_name),
            compress_to_fp16=not args.fp32_ir,
        )
        models_manifest.append({"fold": str(fold), "xml": xml_name, "bin": bin_name})

        # Free the large PyTorch network before converting the next fold.
        del ov_model, predictor, example_input

    # Shared inference metadata only. dataset_fingerprint.json is intentionally not required.
    shutil.copy2(plans_path, runtime_dir / "plans.json")
    shutil.copy2(dataset_path, runtime_dir / "dataset.json")

    plans = _load_json(plans_path)
    cfg = PlansManager(plans).get_configuration(configuration_name)
    manifest = {
        "configuration": configuration_name,
        "trainer_name": trainer_name,
        "source_folds": folds,
        "source_checkpoint": args.checkpoint,
        "models": models_manifest,
        "ensemble": "mean_logits_per_patch",
        "hu_window": [float(args.hu_min), float(args.hu_max)],
        "patch_size": [int(x) for x in cfg.patch_size],
        "normalization_schemes": list(cfg.normalization_schemes),
        "ir_fp16_weight_compression": not args.fp32_ir,
        "tta_mirroring": False,
        "tile_step_size_default": 0.5,
    }
    _save_json(manifest, runtime_dir / "runtime_config.json")

    print(f"Runtime bundle created at: {runtime_dir}")
    print(f"OpenVINO fold ensemble: {', '.join(folds)} ({len(folds)} model(s))")
    print("Keep: model_fold*.xml/.bin, plans.json, dataset.json, runtime_config.json")
    print("The .pth checkpoints and dataset_fingerprint.json are not needed by this runtime bundle.")


def _case_id_from_filename(path: Path, file_ending: str) -> str:
    name = path.name
    if not name.endswith(file_ending):
        raise ValueError(f"Input {name!r} does not end with expected {file_ending!r}")
    base = name[: -len(file_ending)]
    if base.endswith("_0000"):
        base = base[:-5]
    return base


def predict(args):
    runtime_dir = Path(args.runtime_dir).resolve()
    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    predictor = OpenVINONNUNetPredictor(
        tile_step_size=args.step_size,
        verbose=args.verbose,
        allow_tqdm=not args.no_progress,
        batch_size=args.batch_size,
    )
    manifest = predictor.initialize_from_runtime_folder(runtime_dir, folds=args.folds)

    hu_min, hu_max = manifest.get("hu_window", [DEFAULT_HU_MIN, DEFAULT_HU_MAX])
    if args.hu_min is not None:
        hu_min = args.hu_min
    if args.hu_max is not None:
        hu_max = args.hu_max
    hu_min, hu_max = float(hu_min), float(hu_max)
    if hu_min >= hu_max:
        raise ValueError("HU minimum must be smaller than HU maximum")

    channel_names = predictor.dataset_json.get("channel_names", {})
    if len(channel_names) != 1:
        raise RuntimeError(f"This minimal runtime supports one input channel; dataset has {len(channel_names)}")

    file_ending = predictor.dataset_json["file_ending"]
    input_files = sorted(p for p in input_dir.iterdir() if p.is_file() and p.name.endswith(file_ending))
    if not input_files:
        raise FileNotFoundError(f"No *{file_ending} files found in {input_dir}")

    rw = predictor.plans_manager.image_reader_writer_class()

    print(f"OpenVINO CPU inference: {len(input_files)} case(s)")
    print(f"Fold ensemble: {', '.join(predictor.runtime_folds)} ({len(predictor.runtime_folds)} model(s))")
    print(f"HU clipping: [{hu_min:g}, {hu_max:g}] BEFORE nnU-Net preprocessing/normalization")
    is_2d = len(predictor.configuration_manager.patch_size) == 2
    batch_text = str(args.batch_size) if is_2d else "ignored (3D model)"
    print(
        f"configuration={manifest['configuration']}, patch_size={manifest['patch_size']}, "
        f"step_size={args.step_size}, batch_size={batch_text}"
    )

    for input_file in input_files:
        case_id = _case_id_from_filename(input_file, file_ending)
        output_truncated = output_dir / case_id
        output_file = Path(str(output_truncated) + file_ending)
        if output_file.exists() and not args.overwrite:
            print(f"Skipping existing: {output_file.name}")
            continue

        start = perf_counter()
        image, properties = rw.read_images([str(input_file)])
        image = image.astype(np.float32, copy=False)

        # Explicit model contract: pre-window CT before nnU-Net Z-score normalization.
        np.clip(image[0], hu_min, hu_max, out=image[0])

        predictor.predict_single_npy_array(
            input_image=image,
            image_properties=properties,
            segmentation_previous_stage=None,
            output_file_truncated=str(output_truncated),
            save_or_return_probabilities=False,
        )
        print(f"{input_file.name} -> {output_file.name}  ({perf_counter() - start:.2f}s)")


def inspect_runtime(args):
    runtime_dir = Path(args.runtime_dir).resolve()
    manifest = _load_json(runtime_dir / "runtime_config.json")
    plans = _load_json(runtime_dir / "plans.json")
    dataset = _load_json(runtime_dir / "dataset.json")
    cfg = PlansManager(plans).get_configuration(manifest["configuration"])

    folds = manifest.get("source_folds")
    if folds is None:
        folds = [str(manifest.get("source_fold", "0"))]

    print(json.dumps({
        "runtime_dir": str(runtime_dir),
        "configuration": manifest["configuration"],
        "folds": folds,
        "num_folds": len(folds),
        "ensemble": manifest.get("ensemble", "single_fold"),
        "patch_size": list(cfg.patch_size),
        "spacing": list(cfg.spacing),
        "normalization_schemes": list(cfg.normalization_schemes),
        "labels": dataset.get("labels"),
        "hu_window": manifest.get("hu_window"),
        "ir_fp16_weight_compression": manifest.get("ir_fp16_weight_compression"),
        "openvino_version": ov.__version__,
        "torch_version": torch.__version__,
    }, indent=2))


def build_parser():
    parser = argparse.ArgumentParser(
        description="Minimal nnU-Net v2 + OpenVINO CPU inference with HU clipping and fold ensembling"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_convert = sub.add_parser(
        "convert", help="Convert one or more nnU-Net folds/checkpoints to a compact OpenVINO runtime bundle"
    )
    p_convert.add_argument(
        "--model-dir", required=True,
        help="nnUNetTrainer__... model folder containing plans.json, dataset.json, fold_X/"
    )
    p_convert.add_argument("--runtime-dir", required=True, help="Output folder for compact runtime model files")
    fold_group = p_convert.add_mutually_exclusive_group()
    fold_group.add_argument(
        "--folds", nargs="+", default=None,
        help="Folds to ensemble, e.g. --folds 0 1 2 3 4. Default: 0 1 2 3 4"
    )
    fold_group.add_argument(
        "--fold", default=None,
        help="Deprecated single-fold alias retained for compatibility, e.g. --fold 0"
    )
    p_convert.add_argument("--checkpoint", default="checkpoint_final.pth")
    p_convert.add_argument("--hu-min", type=float, default=DEFAULT_HU_MIN)
    p_convert.add_argument("--hu-max", type=float, default=DEFAULT_HU_MAX)
    p_convert.add_argument(
        "--fp32-ir", action="store_true",
        help="Disable default FP16 weight compression in the saved IR (larger, useful for parity testing)"
    )
    p_convert.set_defaults(func=convert)

    p_predict = sub.add_parser("predict", help="Run OpenVINO CPU fold-ensemble inference on NIfTI inputs")
    p_predict.add_argument("--runtime-dir", required=True)
    p_predict.add_argument("--input", required=True, help="Folder containing .nii.gz inputs (single-channel model)")
    p_predict.add_argument("--output", required=True)
    p_predict.add_argument(
        "--step-size", type=float, default=0.5,
        help="nnU-Net sliding-window step size; 0.5 matches standard/default setup"
    )
    p_predict.add_argument(
        "--batch-size", type=int, default=8,
        help="Fixed OpenVINO batch for 2D sliding-window tiles/slices. Default: 8. Ignored for 3D."
    )
    p_predict.add_argument(
        "--folds", nargs="+", default=None,
        help="Subset of converted folds to ensemble, e.g. --folds 0. Default: all folds in the runtime bundle"
    )
    p_predict.add_argument("--hu-min", type=float, default=None, help="Override runtime manifest HU minimum")
    p_predict.add_argument("--hu-max", type=float, default=None, help="Override runtime manifest HU maximum")
    p_predict.add_argument("--overwrite", action="store_true")
    p_predict.add_argument("--verbose", action="store_true")
    p_predict.add_argument("--no-progress", action="store_true")
    p_predict.set_defaults(func=predict)

    p_inspect = sub.add_parser("inspect", help="Print the runtime model contract")
    p_inspect.add_argument("--runtime-dir", required=True)
    p_inspect.set_defaults(func=inspect_runtime)

    return parser


def main():
    os.environ.setdefault("nnUNet_compile", "false")
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
