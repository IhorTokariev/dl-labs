"""Експорт, сесії ONNX Runtime, квантизація і діапазони ваг."""

import math
from collections import Counter
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx.numpy_helper import to_array
from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
from torchvision.models import resnet18

from image_data import CLASSES, require_equal


# Модель ResNet18, експорт і контроль графа.

OPSET_VERSION = 17


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    require_equal("Порядок класів чекпойнта", tuple(checkpoint["classes"]), CLASSES)
    require_equal("Розмір зображення чекпойнта", checkpoint["img_size"], 160)
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(checkpoint["state_dict"])
    details = {key: checkpoint[key] for key in ("regime", "seed", "classes", "img_size")}
    return model.eval(), details


def export_fp32(model, destination, img_size):
    example = torch.zeros((1, 3, img_size, img_size), dtype=torch.float32)
    start = perf_counter()
    torch.onnx.export(
        model,
        example,
        str(destination),
        dynamo=False,
        opset_version=OPSET_VERSION,
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
    )
    seconds = perf_counter() - start
    return seconds


def check_graph(model):
    nodes = Counter(node.op_type for node in model.graph.node)
    return {
        "Conv": require_equal("Вузли Conv", nodes["Conv"], 20),
        "BatchNormalization": require_equal("Вузли BatchNormalization", nodes["BatchNormalization"], 0),
    }


# Сесія ONNX Runtime на CPU.

THREADS = 1


def cpu_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = THREADS
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


# Попередня обробка графа і статична квантизація QDQ.

QUANT_FORMAT = QuantFormat.QDQ
ACTIVATION_TYPE = QuantType.QUInt8
WEIGHT_TYPE = QuantType.QInt8
CALIBRATION_METHOD = CalibrationMethod.MinMax


def preprocess(source, destination):
    start = perf_counter()
    quant_pre_process(source, destination, skip_symbolic_shape=True)
    return perf_counter() - start


def quantize(source, destination, reader, *, per_channel):
    start = perf_counter()
    quantize_static(
        source,
        destination,
        reader,
        quant_format=QUANT_FORMAT,
        activation_type=ACTIVATION_TYPE,
        weight_type=WEIGHT_TYPE,
        per_channel=per_channel,
        calibrate_method=CALIBRATION_METHOD,
    )
    seconds = perf_counter() - start
    node_types = {node.op_type for node in onnx.load(destination).graph.node}
    if not {"QuantizeLinear", "DequantizeLinear"}.issubset(node_types):
        raise AssertionError(f"У квантизованому графі немає пари вузлів QDQ: {destination}")
    return seconds


# Діапазони вихідних каналів згорток.

TOP_COUNT = 3


def convolution_ranges(model):
    initializers = {tensor.name: tensor for tensor in model.graph.initializer}
    convolutions = []
    for node in model.graph.node:
        if node.op_type != "Conv":
            continue
        initializer = node.input[1]
        weights = to_array(initializers[initializer])
        maxima = np.max(np.abs(weights), axis=(1, 2, 3))
        median = float(np.median(maxima))
        if not median > 0:
            raise ValueError(f"Непозитивна медіана діапазонів каналів у {node.name}.")
        peak = float(np.max(maxima))
        convolutions.append({
            "node": node.name,
            "weight_initializer": initializer,
            "weight_shape": list(weights.shape),
            "alpha_by_channel": maxima.tolist(),
            "max_alpha": peak,
            "median_alpha": median,
            "r": peak / median,
        })
    median_r = float(np.median([item["r"] for item in convolutions]))
    ranked = sorted(convolutions, key=lambda item: item["r"], reverse=True)
    return {
        "convolutions": convolutions,
        "top": [{"node": item["node"], "r": item["r"]} for item in ranked[:TOP_COUNT]],
        "median_r": median_r,
        "median_bits_lost": math.log2(median_r),
    }
