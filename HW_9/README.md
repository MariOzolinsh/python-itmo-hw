# Прогнозирование стоимости недвижимости (HW 9)

## Состав проекта
- `train_model.py` — загрузка датасета, обучение модели (`HistGradientBoostingRegressor`) и сохранение артефакта в `model_bundle.joblib`
- `predict.py` — функция загрузки модели и получения предсказания
- `app.py` — веб-интерфейс на Streamlit для ввода признаков и расчёта стоимости по кнопке
- `requirements.txt` — список зависимостей

## Запуск
1. Установите зависимости:
   ```bash
   pip install -r requirements.txt