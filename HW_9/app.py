import pandas as pd
import streamlit as st
from predict import DEFAULT_MODEL_PATH, load_model_bundle, predict_price

st.set_page_config(
    page_title="Прогноз стоимости недвижимости",
    page_icon="🏠",
    layout="centered",
)


@st.cache_resource
def get_bundle():
    return load_model_bundle(DEFAULT_MODEL_PATH)


def format_price(value: float) -> str:
    return f"{value:,.0f}".replace(",", " ")


def main() -> None:
    st.title("🏠 Прогнозирование стоимости недвижимости")
    st.write("Введите характеристики объекта и нажмите кнопку для расчёта прогноза.")

    try:
        bundle = get_bundle()
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()

    metrics = bundle.get("metrics", {})
    with st.sidebar:
        st.header("Информация о модели")
        st.write(f"**Целевой столбец:** `{bundle['target_col']}`")
        st.write(f"**Число признаков:** {len(bundle['features'])}")
        if metrics:
            st.metric("R² (тест)", f"{metrics['R2']:.3f}")
            st.metric("MAE (тест)", format_price(metrics["MAE"]))
            st.metric("RMSE (тест)", format_price(metrics["RMSE"]))

    st.subheader("Параметры объекта")
    user_inputs = {}
    features = bundle["features"]
    feature_meta = bundle["feature_meta"]

    col1, col2 = st.columns(2)
    for idx, feat in enumerate(features):
        info = feature_meta[feat]
        container = col1 if idx % 2 == 0 else col2

        with container:
            if info["type"] == "num":
                if info["is_int"]:
                    user_inputs[feat] = st.number_input(
                        label=feat,
                        min_value=int(info["min"]),
                        max_value=int(info["max"]),
                        value=int(info["default"]),
                        step=int(info["step"]),
                    )
                else:
                    user_inputs[feat] = st.number_input(
                        label=feat,
                        min_value=float(info["min"]),
                        max_value=float(info["max"]),
                        value=float(info["default"]),
                        step=float(info["step"]),
                        format="%.2f",
                    )
            else:
                options = info["options"]
                default_idx = (
                    options.index(info["default"]) if info["default"] in options else 0
                )
                user_inputs[feat] = st.selectbox(
                    label=feat,
                    options=options,
                    index=default_idx,
                )

    st.divider()

    if st.button("Рассчитать стоимость", type="primary", use_container_width=True):
        predicted_value = predict_price(bundle, user_inputs)
        st.success("Расчёт выполнен")
        st.metric(
            label="Прогнозируемая стоимость недвижимости",
            value=format_price(predicted_value),
        )
        with st.expander("Переданные значения признаков"):
            st.dataframe(pd.DataFrame([user_inputs]), hide_index=True)


if __name__ == "__main__":
    main()