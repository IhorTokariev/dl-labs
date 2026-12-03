"""Послідовний запуск експорту, квантизації, перевірок і вимірювань."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import time_ns

import numpy as np
import onnx
import torch

from image_data import (
    CALIBRATION_SEED,
    MEAN,
    QUALITY_BATCH,
    STD,
    ImageReader,
    Images,
    check_image_paths,
    check_split,
    labels_for,
    read_split,
    select_calibration_rows,
)
from evaluation import (
    LATENCY_BATCH,
    MEASUREMENTS,
    MIN_INT8_AGREEMENT,
    NOISE_MULTIPLIER,
    PAUSE_SECONDS,
    ROUNDS,
    WARMUP,
    check_fp32,
    evaluate_quantized,
    measure_latency,
    write_readme,
)
from onnx_pipeline import (
    ACTIVATION_TYPE,
    CALIBRATION_METHOD,
    OPSET_VERSION,
    QUANT_FORMAT,
    THREADS,
    WEIGHT_TYPE,
    check_graph,
    convolution_ranges,
    cpu_session,
    export_fp32,
    load_model,
    preprocess,
    quantize,
)


# Опис середовища й налаштувань для JSON.

PACKAGES = ("torch", "torchvision", "onnx", "onnxruntime", "numpy", "scikit-learn", "pillow")


def sysctl(name):
    result = subprocess.run(["sysctl", "-n", name], capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def describe_environment():
    system = platform.system()
    arm_features = {}
    if system == "Darwin":
        cpu = sysctl("machdep.cpu.brand_string")
        if not cpu:
            raise RuntimeError("Не вдалося прочитати модель CPU через sysctl machdep.cpu.brand_string.")
        for feature in ("FEAT_DotProd", "FEAT_I8MM"):
            arm_features[feature] = sysctl(f"hw.optional.arm.{feature}")
    else:
        cpu = platform.processor()
        cpuinfo = Path("/proc/cpuinfo")
        if not cpu and cpuinfo.is_file():
            for line in cpuinfo.read_text().splitlines():
                if line.startswith("model name"):
                    cpu = line.partition(":")[2].strip()
                    break
    return {
        "cpu": cpu or platform.machine(),
        "system": system,
        "os_version": platform.mac_ver()[0] if system == "Darwin" else platform.release(),
        "architecture": platform.machine(),
        "arm_features": arm_features,
        "python": platform.python_version(),
        "packages": {name: importlib.metadata.version(name) for name in PACKAGES},
        "provider": "CPUExecutionProvider",
        "intra_op_num_threads": THREADS,
        "inter_op_num_threads": THREADS,
        "quality_batch_size": QUALITY_BATCH,
        "latency_batch_size": LATENCY_BATCH,
    }


def describe_settings(img_size):
    return {
        "opset": OPSET_VERSION,
        "img_size": img_size,
        "mean": MEAN,
        "std": STD,
        "calibration_seed": CALIBRATION_SEED,
        "calibration_batch_size": 1,
        "quant_format": QUANT_FORMAT.name,
        "activation_type": ACTIVATION_TYPE.name,
        "weight_type": WEIGHT_TYPE.name,
        "calibration_method": CALIBRATION_METHOD.name,
        "min_int8_agreement": MIN_INT8_AGREEMENT,
        "noise_multiplier": NOISE_MULTIPLIER,
        "latency_rounds": ROUNDS,
        "latency_warmup_calls": WARMUP,
        "latency_measurements_per_round": MEASUREMENTS,
        "latency_pause_seconds": PAUSE_SECONDS,
        "weight_bytes_fp32": 4,
        "weight_bytes_int8": 1,
        "deviations": [],
    }


# Шляхи, стани експерименту і команда запуску.

PROJECT = Path(__file__).resolve().parent
ARTIFACTS = PROJECT / "artifacts"
PREDICTION = PROJECT / "prediction.md"
FP32 = ARTIFACTS / "lab4_fp32.onnx"
PREPARED = ARTIFACTS / "lab4_prepared.onnx"
INT8 = ARTIFACTS / "lab4_int8.onnx"
PER_TENSOR = ARTIFACTS / "lab4_int8_per_tensor.onnx"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_record(path):
    return {"file": str(path.relative_to(PROJECT)), "sha256": sha256(path), "size_bytes": path.stat().st_size}


def store_results(path, results):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_through_ranges(result, rows, calibration):
    model, metadata = load_model(Path(result["inputs"]["model"]))
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(THREADS)
    result["checkpoint"] = metadata
    result["settings"] = describe_settings(metadata["img_size"])
    images = Images(Path(result["inputs"]["data"]), metadata["img_size"])
    labels = labels_for(rows)
    ARTIFACTS.mkdir(exist_ok=True)

    print("Експорт FP32 і перевірка логітів на test.", flush=True)
    export_seconds = export_fp32(model, FP32, metadata["img_size"])
    graph = onnx.load(FP32)
    result["controls"]["graph"] = check_graph(graph)
    checks, pytorch, fp32, fp32_predictions = check_fp32(model, cpu_session(FP32), images.batches(rows), labels)
    result["controls"]["export"] = checks
    result["quality"] = {"pytorch": pytorch, "fp32": fp32}
    result["fp32_test_predictions"] = fp32_predictions.tolist()
    print(f"FP32 macro-F1 = {fp32['macro_f1']:.12f}; збіг argmax = {checks['argmax_agreement']['actual']:.4f}; "
          f"max |Δ логітів| = {checks['max_abs_logit_difference']['actual']:.8g}.", flush=True)
    del model

    print("Підготовка графа, калібрування та поканальна квантизація QDQ.", flush=True)
    result["timings_seconds"] = {
        "export": export_seconds,
        "quant_pre_process": preprocess(FP32, PREPARED),
        "quantize_static_per_channel": quantize(PREPARED, INT8, ImageReader(images, calibration), per_channel=True),
    }
    result["artifacts"] = {name: file_record(path) for name, path in
                           (("fp32", FP32), ("prepared", PREPARED), ("int8_per_channel", INT8))}
    int8 = evaluate_quantized(cpu_session(INT8), images.batches(rows), labels, fp32_predictions)
    if int8["agreement"] < MIN_INT8_AGREEMENT:
        raise AssertionError(f"Згода поканальної INT8 з FP32 = {int8['agreement']:.6f}, межа {MIN_INT8_AGREEMENT:g}.")
    result["quality"]["int8_per_channel"] = int8
    result["ranges"] = convolution_ranges(graph)
    result["stage"] = "ranges"


def prediction_record():
    before = PREDICTION.stat()
    payload = PREDICTION.read_bytes()
    if PREDICTION.stat().st_mtime_ns != before.st_mtime_ns:
        raise RuntimeError("prediction.md змінився під час зчитування.")
    content = payload.decode("utf-8").strip()
    if not content:
        raise ValueError("prediction.md порожній.")
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "mtime_ns": before.st_mtime_ns,
        "mtime_utc": datetime.fromtimestamp(before.st_mtime, timezone.utc).isoformat(),
        "content": content,
    }


def compare_prediction(channel, tensor):
    # Перевіряємо три очікування із затвердженого прогнозу.
    n = tensor["paired"]["n"]
    channel_changes = round((1 - channel["agreement"]) * n)
    tensor_changes = round((1 - tensor["agreement"]) * n)
    return {
        "channel_disagreements": channel_changes,
        "tensor_disagreements": tensor_changes,
        "lower_agreement_confirmed": tensor_changes > channel_changes,
        "delta_macro_f1_from_channel": tensor["macro_f1"] - channel["macro_f1"],
        "lower_macro_f1_confirmed": tensor["macro_f1"] < channel["macro_f1"],
        "accuracy_within_noise_confirmed": tensor["paired"]["verdict"] == "within_noise",
    }


def run_per_tensor(out, result, rows, calibration):
    if not PREDICTION.is_file():
        raise FileNotFoundError(f"Для етапу per_tensor потрібен {PREDICTION}.")
    snapshot = prediction_record()
    if "prediction" in result and result["prediction"] != snapshot:
        raise RuntimeError("prediction.md змінився після початку етапу per_tensor.")
    result["prediction"] = snapshot
    if "per_tensor_started_at_utc" not in result:
        started_at = time_ns()
        if snapshot["mtime_ns"] >= started_at:
            raise RuntimeError("Час модифікації prediction.md має передувати потензорному запуску.")
        result["per_tensor_started_at_utc"] = datetime.fromtimestamp(started_at / 1e9, timezone.utc).isoformat()
        result["per_tensor_started_at_ns"] = started_at
    # Записуємо узгоджений прогноз у JSON перед першим викликом quantize_static.
    store_results(out, result)
    images = Images(Path(result["inputs"]["data"]), result["checkpoint"]["img_size"])
    labels = labels_for(rows)
    fp32_predictions = np.array(result["fp32_test_predictions"])
    print("Потензорна квантизація QDQ і оцінювання на test.", flush=True)
    result["timings_seconds"]["quantize_static_per_tensor"] = quantize(
        PREPARED, PER_TENSOR, ImageReader(images, calibration), per_channel=False
    )
    result["quality"]["int8_per_tensor"] = evaluate_quantized(
        cpu_session(PER_TENSOR), images.batches(rows), labels, fp32_predictions
    )
    if prediction_record() != snapshot:
        raise RuntimeError("prediction.md змінився після початку етапу per_tensor.")
    result["prediction_comparison"] = compare_prediction(
        result["quality"]["int8_per_channel"], result["quality"]["int8_per_tensor"]
    )
    result["artifacts"]["int8_per_tensor"] = file_record(PER_TENSOR)
    result["stage"] = "per_tensor"
    store_results(out, result)


def print_ranges(result):
    print("Найбільші співвідношення діапазонів каналів:")
    for row in result["ranges"]["top"]:
        print(f"  {row['node']}: r = {row['r']:.8f}")
    ranges = result["ranges"]
    print(f"Медіана r = {ranges['median_r']:.8f}; втрата log₂(r) = {ranges['median_bits_lost']:.8f} біта.")


def load_incomplete(out, inputs, environment):
    if not out.is_file():
        return None
    previous = json.loads(out.read_text(encoding="utf-8"))
    if previous.get("stage") not in {"ranges", "per_tensor"} or previous.get("inputs") != inputs:
        return None
    if previous["environment"] != environment:
        raise RuntimeError("Середовище змінилося між етапами. Для повного запуску вкажіть новий шлях --out.")
    for recorded in previous["artifacts"].values():
        path = PROJECT / recorded["file"]
        if not path.is_file() or file_record(path) != recorded:
            raise RuntimeError(f"Змінився або відсутній проміжний артефакт: {path}. Для повного запуску вкажіть новий --out.")
    return previous


def execute(args):
    split = args.split.resolve(strict=True)
    subsets = read_split(split)
    split_controls = check_split(subsets)
    model = args.model.resolve(strict=True)
    data = args.data.resolve(strict=True)
    check_image_paths(data, subsets)
    calibration, calibration_controls = select_calibration_rows(subsets["train"])
    rows = subsets["test"]
    print("Контроль поділу й калібрувальної вибірки пройдено.", flush=True)

    inputs = {
        "model": str(model), "model_sha256": sha256(model),
        "split": str(split), "split_sha256": sha256(split), "data": str(data),
    }
    environment = describe_environment()
    out = args.out.resolve()
    result = load_incomplete(out, inputs, environment)
    if result is None:
        result = {
            "inputs": inputs,
            "environment": environment,
            "controls": {"split": split_controls, "calibration": calibration_controls},
            "calibration_rows": [{"file": row.file, "label": row.label} for row in calibration],
        }
        run_through_ranges(result, rows, calibration)
        store_results(out, result)
    print_ranges(result)

    if not PREDICTION.is_file():
        write_readme(out, PROJECT / "README.md")
        print(f"Завершено етап ranges. Для етапу per_tensor потрібен затверджений {PREDICTION}.", flush=True)
        return
    if result["stage"] == "ranges":
        run_per_tensor(out, result, rows, calibration)

    if prediction_record() != result["prediction"]:
        raise RuntimeError("prediction.md змінився після початку етапу per_tensor.")
    write_readme(out, PROJECT / "README.md")
    images = Images(data, result["checkpoint"]["img_size"])
    result["latency_input"] = {"file": rows[0].file, "class": rows[0].label}
    result["latency"] = measure_latency(FP32, INT8, images.single(rows[0]))
    result["stage"] = "complete"
    store_results(out, result)
    write_readme(out, PROJECT / "README.md")
    print(f"Результати записано в {out}, звіт у {PROJECT / 'README.md'}.", flush=True)


def main():
    parser = argparse.ArgumentParser(description="ЛР4. Порівняння FP32 з квантизованою ResNet18 на CPU.")
    parser.add_argument("--model", type=Path, required=True, help="Шлях до lab3_model.pt")
    parser.add_argument("--split", type=Path, required=True, help="Шлях до split.csv")
    parser.add_argument("--data", type=Path, required=True, help="Тека з seg_train і seg_test")
    parser.add_argument("--out", type=Path, default=PROJECT / "lab4_results.json", help="Шлях до JSON результатів")
    args = parser.parse_args()
    try:
        execute(args)
    except (AssertionError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Зупинено: {error}\n")


if __name__ == "__main__":
    main()
