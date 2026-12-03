"""Метрики якості й затримки та формування звіту з JSON."""

import json
import math
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score

from image_data import CLASSES, require_equal
from onnx_pipeline import cpu_session


# Відповідність FP32, оцінка якості та парне порівняння.

MAX_LOGIT_DIFFERENCE = 1e-3
MIN_INT8_AGREEMENT = 0.9
# Значення Test macro-F1 з README тієї версії ЛР3, якій належить чекпойнт.
EXPECTED_LAB3_TEST_F1 = 0.879450401759
NOISE_MULTIPLIER = 2


def scores(labels, predictions, fp32_predictions):
    return {
        "macro_f1": float(f1_score(labels, predictions, average="macro", labels=range(len(CLASSES)), zero_division=0)),
        "accuracy": float(accuracy_score(labels, predictions)),
        "agreement": float(np.mean(predictions == fp32_predictions)),
    }


def check_fp32(model, session, batches, labels):
    pytorch_logits, onnx_logits = [], []
    with torch.no_grad():
        for batch in batches:
            pytorch_logits.append(model(batch).numpy())
            onnx_logits.append(session.run(["logits"], {"input": batch.numpy()})[0])
    pytorch = np.concatenate(pytorch_logits)
    onnx = np.concatenate(onnx_logits)
    max_difference = float(np.max(np.abs(onnx - pytorch)))
    if not max_difference < MAX_LOGIT_DIFFERENCE:
        raise AssertionError(f"Максимальна різниця логітів {max_difference:.9g}, межа {MAX_LOGIT_DIFFERENCE:g}.")

    pytorch_predictions = pytorch.argmax(axis=1)
    fp32_predictions = onnx.argmax(axis=1)
    pytorch_scores = scores(labels, pytorch_predictions, fp32_predictions)
    fp32_scores = scores(labels, fp32_predictions, fp32_predictions)
    controls = {
        "max_abs_logit_difference": {"actual": max_difference, "upper_bound_exclusive": MAX_LOGIT_DIFFERENCE, "passed": True},
        "argmax_agreement": require_equal("Збіг argmax PyTorch і ONNX", pytorch_scores["agreement"], 1.0),
        "matching_macro_f1": require_equal("Збіг macro-F1 PyTorch і ONNX", pytorch_scores["macro_f1"], fp32_scores["macro_f1"]),
        "lab3_test_macro_f1": require_equal(
            "Test macro-F1 до точності README ЛР3", round(pytorch_scores["macro_f1"], 12), EXPECTED_LAB3_TEST_F1
        ),
    }
    return controls, pytorch_scores, fp32_scores, fp32_predictions


def paired_comparison(labels, fp32_predictions, predictions):
    fp32_correct = fp32_predictions == labels
    correct = predictions == labels
    b = int(np.count_nonzero(correct & ~fp32_correct))
    c = int(np.count_nonzero(fp32_correct & ~correct))
    n = len(labels)
    p = float(np.mean(fp32_correct))
    se = math.sqrt(b + c) / n
    difference = b - c
    limit = NOISE_MULTIPLIER * math.sqrt(b + c)
    verdict = "within_noise"
    if abs(difference) > limit:
        verdict = "increase" if difference > 0 else "decrease"
    return {
        "n": n, "b": b, "c": c,
        "delta_accuracy": difference / n,
        "standard_error": se,
        "noise_limit_count": limit,
        "single_model_standard_error": math.sqrt(p * (1 - p) / n),
        "verdict": verdict,
    }


def evaluate_quantized(session, batches, labels, fp32_predictions):
    results = [session.run(["logits"], {"input": batch.numpy()})[0] for batch in batches]
    logits = np.concatenate(results)
    if not np.isfinite(logits).all():
        raise ValueError("Логіти INT8 містять нескінченність або NaN.")
    predictions = logits.argmax(axis=1)
    quality = scores(labels, predictions, fp32_predictions)
    quality["paired"] = paired_comparison(labels, fp32_predictions, predictions)
    return quality


# Протокол і підсумки вимірювання затримки.

ROUNDS = 3
WARMUP = 20
MEASUREMENTS = 100
LATENCY_BATCH = 1
PAUSE_SECONDS = 5
BYTES_PER_MB = 10**6


def summarize(rounds, path):
    all_ms = rounds.ravel()
    p50, p95 = np.percentile(all_ms, [50, 95])
    round_p50 = np.median(rounds, axis=1)
    size_bytes = path.stat().st_size
    return {
        "size_bytes": size_bytes,
        "size_mb": size_bytes / BYTES_PER_MB,
        "samples_ms": all_ms.tolist(),
        "p50_ms": float(p50),
        "p95_ms": float(p95),
        "round_p50_ms": round_p50.tolist(),
        "round_p50_interval_ms": [float(round_p50.min()), float(round_p50.max())],
    }


def check_power_source():
    if platform.system() != "Darwin":
        return None
    source = subprocess.check_output(["pmset", "-g", "batt"], text=True).splitlines()[0]
    if "AC Power" not in source:
        raise RuntimeError("Перед вимірюванням затримки підключіть ноутбук до живлення та повторіть команду.")
    return source


def measure_latency(fp32_path, int8_path, image):
    print("Затримка: підключіть ноутбук до живлення та закрийте важкі програми.", flush=True)
    paths = {"fp32": fp32_path, "int8_per_channel": int8_path}
    sessions = {name: cpu_session(path) for name, path in paths.items()}
    rounds = {name: np.empty((ROUNDS, MEASUREMENTS)) for name in paths}
    feed, outputs = {"input": image}, ["logits"]
    print(f"Початок вимірювань через {PAUSE_SECONDS} с.", flush=True)
    time.sleep(PAUSE_SECONDS)
    power_source = check_power_source()

    for number in range(ROUNDS):
        for name, session in sessions.items():
            samples = rounds[name][number]
            for _ in range(WARMUP):
                session.run(outputs, feed)
            for index in range(MEASUREMENTS):
                t0 = time.perf_counter()
                session.run(outputs, feed)
                t1 = time.perf_counter()
                samples[index] = (t1 - t0) * 1000

    # Перевіряємо живлення після серій, поза вимірюваними викликами.
    check_power_source()
    variants = {name: summarize(rounds[name], path) for name, path in paths.items()}
    fp32, int8 = variants["fp32"], variants["int8_per_channel"]
    fp32_min, fp32_max = fp32["round_p50_interval_ms"]
    int8_min, int8_max = int8["round_p50_interval_ms"]
    measured = fp32_max < int8_min or int8_max < fp32_min
    return {
        "variants": variants,
        "power_source": power_source,
        "size_ratio": fp32["size_bytes"] / int8["size_bytes"],
        "p50_ratio": fp32["p50_ms"] / int8["p50_ms"],
        "p95_ratio": fp32["p95_ms"] / int8["p95_ms"],
        "measured": measured,
    }


# Таблиці й текст README.

NAMES = {"fp32": "FP32", "int8_per_channel": "INT8 поканальна", "int8_per_tensor": "INT8 потензорна"}
PAIR_VERDICTS = {
    "within_noise": "Зміна accuracy у межах шуму",
    "increase": "Accuracy зросла понад шум",
    "decrease": "Accuracy знизилася понад шум",
}


def table(headers, rows):
    lines = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in lines)


def control_line(name, control, format_value=str):
    expected = format_value(control["expected"]) if "expected" in control else f"< {format_value(control['upper_bound_exclusive'])}"
    return name, format_value(control["actual"]), expected, "✓" if control["passed"] else "✗"


def controls_section(result):
    controls = result["controls"]
    rows = []
    for part, stats in controls["split"].items():
        rows.append(control_line(f"{part}, кількість", stats["count"]))
        rows.append(control_line(f"{part}, сума імен", stats["filename_sum"]))
    calibration = controls["calibration"]
    rows.append(control_line("Калібрування, кількість", calibration["count"]))
    rows.append(control_line("Калібрування, сума імен", calibration["filename_sum"]))
    classes = calibration["class_counts"]
    for label, count in classes["actual"].items():
        rows.append(control_line(f"Калібрування, {label}", {
            "actual": count, "expected": classes["expected"][label], "passed": classes["passed"]
        }))
    for node, count in controls["graph"].items():
        rows.append(control_line(f"Вузли {node}", count))
    export_names = {
        "max_abs_logit_difference": ("Макс. абсолютна різниця логітів", ".8g"),
        "argmax_agreement": ("Збіг argmax", ".4f"),
        "matching_macro_f1": ("Збіг macro-F1 PyTorch та ONNX", ".12f"),
        "lab3_test_macro_f1": ("Test macro-F1 з README ЛР3", ".12f"),
    }
    for key, (name, specifier) in export_names.items():
        rows.append(control_line(name, controls["export"][key], lambda number: format(number, specifier)))
    agreement = result["quality"]["int8_per_channel"]["agreement"]
    minimum = result["settings"]["min_int8_agreement"]
    rows.append(("Згода INT8 поканальної з FP32", f"{agreement:.6f}", f"≥ {minimum:g}", "✓" if agreement >= minimum else "✗"))
    return table(("Перевірка", "Отримано", "Очікувано", "Стан"), rows)


def quality_section(quality, noise_multiplier):
    rows = []
    for name in NAMES:
        if name in quality:
            scores = quality[name]
            rows.append((NAMES[name], f"{scores['macro_f1']:.10f}", f"{scores['accuracy']:.10f}", f"{scores['agreement']:.10f}"))
    paired_rows = []
    for name in ("int8_per_channel", "int8_per_tensor"):
        if name in quality:
            pair = quality[name]["paired"]
            paired_rows.append((NAMES[name], pair["b"], pair["c"], f"{pair['delta_accuracy']:+.8f} ± {pair['standard_error']:.8f}",
                                f"{pair['noise_limit_count']:.4f}", PAIR_VERDICTS[pair["verdict"]]))
    pair = quality["int8_per_channel"]["paired"]
    single_se = pair["single_model_standard_error"]
    paired_se = pair["standard_error"]
    ratio = (f"Співвідношення похибок `SE(FP32)/SE(Δacc)` дорівнює {single_se / paired_se:.3f}."
             if paired_se else "У поканальному порівнянні парна похибка за цією формулою дорівнює нулю.")
    return "\n\n".join([
        table(("Варіант", "macro-F1", "accuracy", "Згода з FP32"), rows),
        table(("Варіант", "b", "c", "Δacc ± SE", f"{noise_multiplier}√(b+c)", "Вердикт"), paired_rows),
        f"Обидва варіанти оцінено на тих самих {pair['n']} зображеннях. `b` рахує виправлення помилок FP32, "
        f"`c` рахує нові помилки INT8. Різниця accuracy дорівнює `(b−c)/n`, а `SE(Δacc) ≈ √(b+c)/n`. "
        f"За правилом досліду зміна accuracy у межах шуму, якщо `|b−c| ≤ {noise_multiplier}√(b+c)`.",
        f"Похибка accuracy однієї моделі `√(p(1−p)/n)` для FP32 дорівнює {single_se:.8f}. "
        f"Для парного порівняння з поканальною INT8 вона дорівнює {paired_se:.8f}. {ratio} "
        f"На більшості тих самих зображень моделі однаково правильні або однаково хибні. У парну оцінку "
        f"дисперсії входять лише {pair['b'] + pair['c']} випадків зі зміною правильності.",
    ])


def ranges_section(result):
    ranges = result["ranges"]
    rows = [
        (f"`{row['node']}`", f"{row['r']:.8f}", f"{math.log2(row['r']):.8f}")
        for row in ranges["top"]
    ]
    rows.append((
        f"Медіана `r` за {len(ranges['convolutions'])} згортками",
        f"{ranges['median_r']:.8f}",
        f"{ranges['median_bits_lost']:.8f}",
    ))
    sections = [
        "Для кожного `Conv` взято ваги з `graph.initializer` за другим входом вузла. "
        "У кожному вихідному каналі `α_c = max|w|`, а для згортки `r = max(α_c) / median(α_c)`. "
        "Великі `r` вказують на грубіший потензорний крок для типового каналу.",
        table(("Згортка", "r", "log₂(r)"), rows),
        "Значення `log₂(r)` оцінює, скільки бітів втрачає медіанний канал за потензорного кроку.",
    ]
    if "prediction" not in result:
        return "\n\n".join([*sections, "### Прогноз до запуску\n\nОчікується затверджений `prediction.md`."])

    prediction = result["prediction"]
    sections.extend([
        "### Прогноз до запуску",
        "\n".join(f"> {line}" for line in prediction["content"].splitlines()),
        f"Початок потензорного етапу — `{result['per_tensor_started_at_utc']}`.",
    ])
    tensor = result["quality"].get("int8_per_tensor")
    if tensor is not None:
        channel = result["quality"]["int8_per_channel"]
        paired = tensor["paired"]
        comparison = result["prediction_comparison"]
        decisions = (
            ("Понад кількість змін поканальної INT8", f"{comparison['tensor_disagreements']} проти {comparison['channel_disagreements']}",
             comparison["lower_agreement_confirmed"]),
            ("Зниження macro-F1 відносно поканальної INT8", f"{comparison['delta_macro_f1_from_channel']:+.10f}",
             comparison["lower_macro_f1_confirmed"]),
            ("Зміна accuracy відносно FP32 у межах шуму", f"|b−c| = {abs(paired['b'] - paired['c'])}, поріг {paired['noise_limit_count']:.4f}".replace("|", "\\|"),
             comparison["accuracy_within_noise_confirmed"]),
        )
        sections.extend([
            "### Результат і зіставлення",
            f"При переході від поканальних до потензорних ваг зміна згоди з FP32 дорівнює "
            f"{tensor['agreement'] - channel['agreement']:+.10f}, а зміна macro-F1 дорівнює "
            f"{tensor['macro_f1'] - channel['macro_f1']:+.10f}. Потензорна модель відносно FP32 має "
            f"b = {paired['b']}, c = {paired['c']}, Δacc = {paired['delta_accuracy']:+.8f} ± {paired['standard_error']:.8f}. "
            f"Вердикт за парним правилом — {PAIR_VERDICTS[paired['verdict']].lower()}. Macro-F1 наведено як окрему метрику. "
            "Парна формула з b і c оцінює шум accuracy.",
            table(("Прогноз", "Отримано", "Підтвердження"), [
                (claim, value, "так" if confirmed else "ні") for claim, value, confirmed in decisions
            ]),
            "Згода враховує кожну зміну передбаченого класу. Macro-F1 усереднює F1 за класами, "
            "тому зміни точності й повноти в різних класах можуть компенсуватися. Перехід між двома хибними класами "
            "теж може змінити macro-F1 через кількість хибнопозитивних прогнозів за класами. Для accuracy "
            "виправлені та нові помилки компенсуються безпосередньо в різниці `b−c`.",
        ])
    return "\n\n".join(sections)


def latency_verdict(latency):
    if not latency["measured"]:
        return "Інтервали p50 за раундами перетинаються, тому зміну затримки за заданим правилом не встановлено."
    direction = "прискорення" if latency["p50_ratio"] > 1 else "сповільнення"
    return f"Інтервали p50 за раундами не перетинаються, тому {direction} вважається виміряним."


def latency_section(result):
    environment, settings = result["environment"], result["settings"]
    if "latency" not in result:
        return "Затримку буде виміряно окремо після потензорного досліду за живлення від мережі."
    latency = result["latency"]
    rows = []
    intervals = []
    for name, stats in latency["variants"].items():
        round_values = ", ".join(f"{value:.6f}" for value in stats["round_p50_ms"])
        rows.append((NAMES[name], f"{stats['size_mb']:.6f}", f"{stats['p50_ms']:.6f}", f"{stats['p95_ms']:.6f}", round_values))
        lo, hi = stats["round_p50_interval_ms"]
        intervals.append(f"{NAMES[name]} [{lo:.6f}; {hi:.6f}] мс")
    versions = environment["packages"]
    system = "macOS" if environment["system"] == "Darwin" else environment["system"]
    features = ", ".join(f"`{name}={value if value is not None else 'невідомо'}`" for name, value in environment["arm_features"].items())
    first = result["latency_input"]
    return "\n\n".join([
        f"Процесор {environment['cpu']} ({environment['architecture']}), {system} {environment['os_version']}. "
        f"Python {environment['python']}, PyTorch {versions['torch']}, ONNX {versions['onnx']}, ONNX Runtime {versions['onnxruntime']}. "
        f"`{environment['provider']}`, intra-op = {environment['intra_op_num_threads']}, inter-op = {environment['inter_op_num_threads']}, "
        f"пакет для якості = {environment['quality_batch_size']}, пакет для затримки = {environment['latency_batch_size']}. Оптимізація графа ONNX Runtime за замовчуванням. "
        + (f"Ознаки Arm від `sysctl` — {features}. " if features else "")
        + (f"Живлення під час вимірювання — `{latency['power_source']}`." if latency['power_source'] else ""),
        f"Вхід для обох сесій — `{first['class']}/{first['file']}`, перший рядок test. Виміряно "
        f"{settings['latency_rounds']} раунди FP32 → INT8 із {settings['latency_warmup_calls']} прогрівальними викликами "
        f"і {settings['latency_measurements_per_round']} вимірами на варіант у кожному раунді. "
        f"Кожна серія у JSON містить {len(latency['variants']['fp32']['samples_ms'])} вимірів. p50 описує типовий виклик, p95 — хвіст затримки.",
        table(("Варіант", "Файл, МБ", "p50, мс", "p95, мс", "p50 за раундами, мс"), rows),
        f"FP32 / INT8 за розміром — {latency['size_ratio']:.6f}×, за p50 — {latency['p50_ratio']:.6f}×, "
        f"за p95 — {latency['p95_ratio']:.6f}×. Інтервали — {', '.join(intervals)}. {latency_verdict(latency)}",
    ])


def conclusion(result):
    if result["stage"] != "complete":
        return "Висновок буде згенеровано після завершення експерименту."
    latency, settings, environment = result["latency"], result["settings"], result["environment"]
    quality, baseline = result["quality"]["int8_per_channel"], result["quality"]["fp32"]
    pair = quality["paired"]
    theoretical = settings["weight_bytes_fp32"] / settings["weight_bytes_int8"]
    ratio = latency["p50_ratio"]
    if ratio < theoretical:
        roofline_observation = (
            "Спостережуване відношення менше за теоретичне відношення байтів ваг. "
            "Економія трафіку ваг впливає лише на частину затрат графа. За обчислювального обмеження "
            "виграш залежить від пропускної здатності цілочисельних ядер та їхніх накладних витрат."
        )
    elif ratio > theoretical:
        roofline_observation = (
            "Спостережуване відношення перевищує відношення байтів ваг. "
            "Можливий внесок швидших цілочисельних обчислень і кращого використання кешу разом зі зменшенням трафіку ваг."
        )
    else:
        roofline_observation = (
            "Спостережуване відношення збігається з відношенням байтів ваг. "
            "Такий виграш сумісний з обмеженням трафіком ваг. На нього також впливають обчислювальні ядра й кеш."
        )
    features = environment["arm_features"]
    arm = ("На цьому процесорі `sysctl` підтверджує DotProd та I8MM. Ці розширення ARM64 надають інструкції для "
           "цілочисельних добутків і матричного множення INT8. Ефект залежить від ядер, які вибирає ONNX Runtime. "
           if features.get("FEAT_DotProd") == features.get("FEAT_I8MM") == "1" else "")
    speed = "Вимірювання підтвердило зменшення затримки" if latency["measured"] and ratio > 1 else (
        "Вимірювання підтвердило збільшення затримки" if latency["measured"] else "Виграш у затримці за заданим правилом не встановлено")
    suitable = "придатна для цієї задачі" if pair["verdict"] != "decrease" else "дає економію місця ціною виміряного зниження accuracy"
    return "\n".join([
        f"- Відношення FP32 / INT8 за розміром становить {latency['size_ratio']:.6f}×, за p50 — {ratio:.6f}×, "
        f"за p95 — {latency['p95_ratio']:.6f}×. {latency_verdict(latency)}",
        f"- Згода з FP32 становить {quality['agreement']:.10f}, macro-F1 змінився з {baseline['macro_f1']:.10f} до "
        f"{quality['macro_f1']:.10f}. За b = {pair['b']} та c = {pair['c']} маємо Δacc = "
        f"{pair['delta_accuracy']:+.8f} ± {pair['standard_error']:.8f}. {PAIR_VERDICTS[pair['verdict']]}.",
        f"- Відношення p50 становить {ratio:.6f}×, а відношення байтів на одну вагу — {theoretical:g}×. "
        "За моделлю даху швидкість обмежена доступною пропускною здатністю пам’яті та обчислювальною продуктивністю. "
        f"{roofline_observation} Проміжні активації, пакування даних і перемасштабування теж займають час. "
        f"{arm}Замір усієї сесії дає сумарний ефект цих чинників.",
        f"- На {environment['cpu']} з ONNX Runtime {environment['packages']['onnxruntime']} модель INT8 {suitable}. "
        f"Згода з FP32 становить {quality['agreement']:.10f}, відношення розмірів {latency['size_ratio']:.6f}×. "
        f"{speed}. Відношення p50 становить {ratio:.6f}×.",
    ])


def render_readme(result):
    environment, settings = result["environment"], result["settings"]
    export = result["controls"]["export"]
    timings = result["timings_seconds"]
    versions = ", ".join(f"`{name}=={version}`" for name, version in environment["packages"].items())
    timing_labels = {"export": "Експорт FP32", "quant_pre_process": "Підготовка графа",
                     "quantize_static_per_channel": "Калібрування і поканальна квантизація",
                     "quantize_static_per_tensor": "Калібрування і потензорна квантизація"}
    times = table(("Етап", "Час, с"), [(timing_labels[key], f"{seconds:.6f}") for key, seconds in timings.items()])
    return "\n\n".join([
        "# ЛР4. FP32 проти INT8",
        "## Запуск і залежності",
        f"Запустіть з кореня `lab4/` через uv під Python {environment['python']}. Версії в `pyproject.toml` і `uv.lock` зафіксовано. {versions}.",
        "```bash\nuv run --locked python run_experiment.py \\\n  --model ../lab3/lab3_model.pt --split ../lab3/split.csv \\\n  --data ../lab3/intel_image --out lab4_results.json\n```",
        "`--data` вказує на теку з `seg_train` і `seg_test`. Перший запуск без `prediction.md` завершується після обчислення діапазонів. "
        "Після затвердження прогнозу повторіть команду. З готовим `prediction.md` команда відтворює всі етапи. "
        "Створені моделі зберігаються в `artifacts/`. Таблиці цього README генеруються з `lab4_results.json`.",
        "## Контрольні числа", controls_section(result),
        "## Експорт і відповідність",
        f"Експортовано ResNet18 у `eval()` з `dynamo=False`, opset {settings['opset']} і динамічною віссю пакета. "
        f"На test максимальна абсолютна різниця логітів становить {export['max_abs_logit_difference']['actual']:.8g}, "
        f"збіг argmax — {export['argmax_agreement']['actual']:.4f}. Macro-F1 PyTorch — {result['quality']['pytorch']['macro_f1']:.12f}, "
        f"ONNX FP32 — {result['quality']['fp32']['macro_f1']:.12f}. Пакетну нормалізацію під час експорту злито зі згортками.",
        "## Калібрування й квантизація",
        f"Після лексикографічного сортування імен із train вибірку визначено перестановкою `default_rng({settings['calibration_seed']})`. "
        f"Зображення калібрування і test перетворено з RGB через `Resize`, `ToTensor`, `Normalize` до розміру "
        f"{settings['img_size']} × {settings['img_size']}. Розмір пакета калібратора — {settings['calibration_batch_size']}. "
        f"Параметри — {settings['quant_format']}, активації {settings['activation_type']}, ваги {settings['weight_type']}, "
        f"калібрування {settings['calibration_method']}. Граф підготовлено з `skip_symbolic_shape=True`.",
        times,
        "## Якість і парне порівняння", quality_section(result["quality"], settings["noise_multiplier"]),
        "## Дослід із потензорними вагами", ranges_section(result),
        "## Затримка", latency_section(result),
        "## Висновок", conclusion(result),
        "## Використані інструменти",
        "Роботу виконано з допомогою генеративного інтелекту **ChatGpt**.",
    ]) + "\n"


def write_readme(results_path: Path, readme: Path):
    result = json.loads(results_path.read_text(encoding="utf-8"))
    readme.write_text(render_readme(result), encoding="utf-8")
