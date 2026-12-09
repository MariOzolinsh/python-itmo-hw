from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# --- Настройки ---
DATA_CANDIDATES = [Path("realty_data.csv"), Path("train_data (1).zip")]
MODEL_PATH = Path("model_bundle.joblib")

# Укажите точное имя целевого столбца из realty_data.csv (или оставьте None для автопоиска)
TARGET_COL: str | None = None

# Укажите список нужных признаков вручную, например ["total_square", "rooms"],
# либо оставьте None, чтобы скрипт автоматически выбрал информативные признаки.
SELECTED_FEATURES: list[str] | None = None
MAX_AUTO_FEATURES = 8


def load_dataset() -> pd.DataFrame:
    for path in DATA_CANDIDATES:
        if path.exists():
            print(f"Загрузка данных из: {path}")
            return pd.read_csv(path, low_memory=False)
    raise FileNotFoundError(
        "Не найден ни realty_data.csv, ни train_data (1).zip в текущей папке."
    )


def resolve_target_column(df: pd.DataFrame, target_col: str | None) -> str:
    if target_col is not None:
        if target_col not in df.columns:
            raise ValueError(
                f"Столбец '{target_col}' не найден. Доступные столбцы: {df.columns.tolist()}"
            )
        return target_col

    common_names = {"price", "target", "cost", "total_price", "sale_price", "цена"}
    for col in df.columns:
        if col.strip().lower() in common_names:
            return col

    raise ValueError(
        "Не удалось автоматически определить целевой столбец. "
        f"Укажите TARGET_COL вручную. Столбцы файла: {df.columns.tolist()}"
    )


def select_features(
    df: pd.DataFrame, target_col: str, manual_features: list[str] | None
) -> tuple[list[str], list[str]]:
    if manual_features is not None:
        missing = [c for c in manual_features if c not in df.columns]
        if missing:
            raise ValueError(f"Указанные признаки отсутствуют в данных: {missing}")
        cols = manual_features
    else:
        ignore_substrings = ("id", "unnamed", "url", "link", "date", "time", "description")
        candidates = [
            c
            for c in df.columns
            if c != target_col
            and not any(tok in c.lower() for tok in ignore_substrings)
            and df[c].nunique(dropna=True) > 1
            and df[c].isna().mean() < 0.5
        ]
        num_all = [c for c in candidates if pd.api.types.is_numeric_dtype(df[c])]
        cat_all = [
            c
            for c in candidates
            if not pd.api.types.is_numeric_dtype(df[c])
            and 2 <= df[c].nunique(dropna=True) <= 30
        ]
        # Берём наиболее скоррелированные числовые признаки и до 2 категориальных
        if num_all:
            corrs = df[num_all].corrwith(df[target_col]).abs().sort_values(ascending=False)
            top_num = corrs.head(MAX_AUTO_FEATURES - min(2, len(cat_all))).index.tolist()
        else:
            top_num = []
        cols = top_num + cat_all[:2]

    num_cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    cat_cols = [c for c in cols if c not in num_cols]
    if not (num_cols or cat_cols):
        raise ValueError("Не удалось выбрать ни одного признака. Задайте SELECTED_FEATURES вручную.")
    return num_cols, cat_cols


def build_feature_metadata(
    df: pd.DataFrame, num_cols: list[str], cat_cols: list[str]
) -> dict[str, dict]:
    meta: dict[str, dict] = {}
    for col in num_cols:
        series = df[col].dropna()
        is_int = bool(
            pd.api.types.is_integer_dtype(series)
            or np.all(np.isclose(series.to_numpy(dtype=float) % 1, 0))
        )
        q_low = float(series.quantile(0.01))
        q_high = float(series.quantile(0.99))
        median = float(series.median())
        if q_high <= q_low:
            q_low, q_high = float(series.min()), float(series.max())
        if q_high <= q_low:
            q_high = q_low + 1.0

        if is_int:
            meta[col] = {
                "type": "num",
                "is_int": True,
                "min": int(np.floor(q_low)),
                "max": int(np.ceil(q_high)),
                "default": int(np.clip(round(median), np.floor(q_low), np.ceil(q_high))),
                "step": 1,
            }
        else:
            span = q_high - q_low
            step = round(span / 100, 2) if span >= 1 else 0.01
            meta[col] = {
                "type": "num",
                "is_int": False,
                "min": round(q_low, 2),
                "max": round(q_high, 2),
                "default": round(float(np.clip(median, q_low, q_high)), 2),
                "step": float(max(step, 0.01)),
            }

    for col in cat_cols:
        categories = sorted(df[col].dropna().astype(str).unique().tolist())
        default_val = str(df[col].mode(dropna=True).iloc[0])
        meta[col] = {
            "type": "cat",
            "options": categories,
            "default": default_val,
        }
    return meta


def main() -> None:
    df = load_dataset()
    print(f"Размер датасета: {df.shape}")
    print(f"Столбцы: {df.columns.tolist()}")

    target_col = resolve_target_column(df, TARGET_COL)
    df[target_col] = pd.to_numeric(df[target_col], errors="coerce")
    df = df.dropna(subset=[target_col])
    df = df[df[target_col] > 0]

    # Отсекаем экстремальные выбросы по цене (1% и 99% квантили)
    low, high = df[target_col].quantile([0.01, 0.99])
    df = df[(df[target_col] >= low) & (df[target_col] <= high)].copy()

    num_cols, cat_cols = select_features(df, target_col, SELECTED_FEATURES)
    features = num_cols + cat_cols
    print(f"Целевая переменная: {target_col}")
    print(f"Числовые признаки: {num_cols}")
    print(f"Категориальные признаки: {cat_cols}")

    X = df[features].copy()
    for col in cat_cols:
        X[col] = X[col].astype(str)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    transformers = []
    if num_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median"), num_cols)
        )
    if cat_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                cat_cols,
            )
        )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", ColumnTransformer(transformers=transformers)),
            (
                "regressor",
                HistGradientBoostingRegressor(
                    max_iter=300,
                    learning_rate=0.05,
                    max_depth=8,
                    random_state=42,
                ),
            ),
        ]
    )

    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    metrics = {
        "MAE": float(mean_absolute_error(y_test, preds)),
        "RMSE": float(root_mean_squared_error(y_test, preds)),
        "R2": float(r2_score(y_test, preds)),
    }
    print(
        f"Качество на тесте -> MAE: {metrics['MAE']:,.0f} | "
        f"RMSE: {metrics['RMSE']:,.0f} | R²: {metrics['R2']:.4f}"
    )

    bundle = {
        "model": pipeline,
        "target_col": target_col,
        "features": features,
        "feature_meta": build_feature_metadata(df, num_cols, cat_cols),
        "metrics": metrics,
    }
    joblib.dump(bundle, MODEL_PATH)
    print(f"Модель сохранена в {MODEL_PATH.resolve()}")


if __name__ == "__main__":
    main()