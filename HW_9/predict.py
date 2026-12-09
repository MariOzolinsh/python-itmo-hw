from pathlib import Path
from typing import Any
import joblib
import pandas as pd

DEFAULT_MODEL_PATH = Path("model_bundle.joblib")


def load_model_bundle(model_path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(
            f"Файл модели '{path}' не найден. Сначала запустите: python train_model.py"
        )
    return joblib.load(path)


def predict_price(bundle: dict[str, Any], user_inputs: dict[str, Any]) -> float:
    """Возвращает прогнозируемую стоимость объекта недвижимости по словарю признаков."""
    features: list[str] = bundle["features"]
    missing = [col for col in features if col not in user_inputs]
    if missing:
        raise ValueError(f"Не переданы обязательные признаки: {missing}")

    input_df = pd.DataFrame([{col: user_inputs[col] for col in features}])
    prediction = float(bundle["model"].predict(input_df)[0])
    return max(prediction, 0.0)


if __name__ == "__main__":
    # Быстрая проверка инференса из консоли на значениях по умолчанию
    artifact = load_model_bundle()
    sample_inputs = {
        col: info["default"] for col, info in artifact["feature_meta"].items()
    }
    price = predict_price(artifact, sample_inputs)
    print("Тестовые признаки:", sample_inputs)
    print(f"Прогнозируемая стоимость: {price:,.0f}")