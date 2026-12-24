# SLOP.DETECT

Двуязычный (RU / EN) детектор текста, сгенерированного ИИ, с двумя режимами работы:
- **Быстрый (`lgbm_lr`, по умолчанию):** классическое МО — **TF-IDF + LogisticRegression (OOF) + LightGBM** по 35 стилометрическим признакам (`~15 мс`, `<420 МБ` RAM, идеально для Render Free).
- **Глубокий (`Binoculars`, опционально):** zero-shot детектор по паре **`Qwen/Qwen2.5-3B` + `3B-Instruct`** — подключается либо через бесплатный удалённый GPU-бэкенд в Colab / Kaggle (`BINO_REMOTE_URL`), либо локально (`ENABLE_BINOCULARS=1`).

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
│   ├── train_kaggle.ipynb      # обучение классического пайплайна на Kaggle
│   ├── binoculars_kaggle.ipynb # zero-shot бенчмарк Binoculars (Qwen2.5-3B) на T4 x2
│   ├── binoculars_server.ipynb # GPU-бэкенд Binoculars (Colab / Kaggle + cloudflared)
│   └── binoculars_out/         # результаты и графики прогона Binoculars
├── src/
│   ├── app.py               # FastAPI-сервер (режимы fast / binoculars)
│   ├── features.py          # 35 стилометрических признаков
│   ├── binoculars.py        # ленивый zero-shot модуль Binoculars (fp16 / bf16 / 4-bit NF4)
│   └── bino_server.py       # отдельный GPU-сервер Binoculars (по умолчанию 1.5B 4-bit для 4 ГБ VRAM)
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

## Бесплатный деплой: Render Free + Colab / Kaggle GPU

1. **Сайт 24/7 на Render Free** (быстрый режим `lgbm_lr`, `<420 МБ` RAM):
   - Подключите GitHub-репозиторий на https://render.com (**Web Service**, Free).
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn src.app:app --host 0.0.0.0 --port $PORT`
2. **Подключение `Binoculars` через бесплатный GPU (по требованию):**
   - Откройте [notebooks/binoculars_server.ipynb](notebooks/binoculars_server.ipynb) в Google Colab (`T4`) или Kaggle (`T4 x2`, включён Internet).
   - Запустите все 3 ячейки — в выводе появится `BINO_REMOTE_URL = https://<...>.trycloudflare.com`.
   - На Render в **Environment Variables** задайте `BINO_REMOTE_URL` равным этому URL (и при необходимости `BINO_REMOTE_TIMEOUT=60`) — переключатель **Binoculars** автоматически активируется и будет отправлять запросы на GPU.
   - Без `BINO_REMOTE_URL` сайт продолжает стабильно работать в быстром режиме (`lgbm_lr`).

## Постоянный GPU-сервер Binoculars на ПК с 4 ГБ VRAM (GTX 1050 Ti)

`src/bino_server.py` запускает **`Qwen/Qwen2.5-1.5B` + `1.5B-Instruct`** в **4-bit NF4** (`bitsandbytes`, ~2.3–2.6 ГБ VRAM, без загрузки LightGBM/TF-IDF):

```powershell
# Python 3.11 / 3.12; CUDA 12.4 подходит для Pascal (GTX 1050 Ti, sm_61)
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install fastapi uvicorn transformers accelerate bitsandbytes
python -m uvicorn src.bino_server:app --host 127.0.0.1 --port 8001
```

Во втором окне терминала пробросьте порт через `cloudflared`:

```powershell
cloudflared tunnel --url http://127.0.0.1:8001
```

Полученный `https://<...>.trycloudflare.com` укажите в `BINO_REMOTE_URL` на Render.
