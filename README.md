# SLOP.DETECT

Двуязычный (RU / EN) детектор текста, сгенерированного ИИ, с двумя режимами работы:
- **Быстрый (`lgbm_lr`, по умолчанию):** классическое МО — **TF-IDF + LogisticRegression (OOF) + LightGBM** по 35 стилометрическим признакам (`~15 мс`, `<420 МБ` RAM, идеально для Render Free).
- **Глубокий (`Binoculars`, опционально):** zero-shot детектор по паре **`Qwen/Qwen2.5-3B` + `3B-Instruct`** (`ENABLE_BINOCULARS=1`, подходит для бесплатного Hugging Face Docker Space с 16 ГБ RAM).

Обучено на датасете `iitolstykh/LLMTrace_classification` (589 086 текстов, 2 языка, 9 доменов, 38 современных LLM) с валидацией `StratifiedGroupKFold` по `topic_id`.

## Метрики на test (90 950 текстов)

| Модель | Valid AUC | Test AUC | Test RU | Test ENG | Test F1@0.5 |
|---|---:|---:|---:|---:|---:|
| **`lgbm_lr` (35 фичей)** | **0.9876** | **0.9869** | **0.9881** | **0.9848** | **0.9534** |
| `lr` (`C=4.0`, `saga`) | 0.9791 | 0.9785 | 0.9785 | 0.9783 | 0.9398 |
| `sgd` (`alpha=1e-6`) | 0.9784 | 0.9778 | 0.9780 | 0.9775 | 0.9387 |
| `lgbm_stylo` (35 фичей) | 0.9517 | 0.9503 | 0.9524 | 0.9470 | 0.8984 |

## Структура проекта

```text
text_detect/
├── artifacts/               # (~31 МБ) модель, векторизаторы, метрики и графики для сайта
├── notebooks/
│   ├── train_kaggle.ipynb   # обучение классического пайплайна на Kaggle
│   ├── binoculars_kaggle.ipynb # zero-shot бенчмарк Binoculars (Qwen2.5-3B) на T4 x2
│   └── binoculars_out/      # результаты и графики прогона Binoculars
├── src/
│   ├── app.py               # FastAPI-сервер (режимы fast / binoculars)
│   ├── features.py          # 35 стилометрических признаков
│   └── binoculars.py        # ленивый zero-shot модуль Binoculars (HF Spaces)
├── web/
│   ├── index.html           # 2 вкладки: Детектор (переключатель режимов) + Аналитика
│   ├── styles.css           # светлая/тёмная темы, градиент, кастомный скроллбар
│   └── app.js
├── Dockerfile               # деплой на Hugging Face Docker Space (порт 7860, 16 ГБ RAM)
├── .dockerignore
├── requirements.txt         # лёгкие зависимости (Render Free)
├── requirements-hf.txt      # доп. зависимости для Binoculars (HF Spaces)
├── .gitignore
└── README.md
```

## Запуск локально (лёгкий режим, <450 МБ RAM)

```powershell
pip install -r requirements.txt
python -m uvicorn src.app:app --host 127.0.0.1 --port 8000
```

После запуска откройте: `http://127.0.0.1:8000`

## Деплой с Binoculars на Hugging Face Spaces (бесплатно, 16 ГБ RAM)

1. Создайте новый Space на https://huggingface.co/spaces → **SDK: Docker** → **Hardware: CPU Basic (2 vCPU · 16 GB RAM, Free)**.
2. Загрузите файлы репозитория (включая `Dockerfile`, `requirements*.txt`, `src/`, `web/`, `artifacts/`).
3. Space автоматически соберётся и запустится на порту `7860` с `ENABLE_BINOCULARS=1` (первый запрос в режиме Binoculars скачает `Qwen2.5-3B` и `3B-Instruct`, после чего оба режима будут доступны через переключатель).
