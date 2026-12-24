"""FastAPI backend for the bilingual (RU/EN) AI-text detector web app."""

from __future__ import annotations

import json
import sys
import time
import warnings
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from scipy import sparse
from sklearn.exceptions import InconsistentVersionWarning

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
WEB_DIR = ROOT_DIR / "web"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import FEATURE_NAMES, extract_features_array  # noqa: E402

ALLOWED_ARTIFACT_FILES = {"roc_curves.png", "feature_importance.png"}
MAX_TEXT_CHARS = 30_000
MAX_BODY_BYTES = 256 * 1024  # 256 KB

FEATURE_DESCRIPTIONS: dict[str, tuple[str, str]] = {
    "lr_logit": (
        "Логит LogisticRegression (TF-IDF)",
        "Out-of-fold скор (log-odds) линейной модели по 230 000 словных и символьных n-грамм — главный сигнал о типичных для LLM словах, связках и оборотах.",
    ),
    "sgd_logit": (
        "Логит SGDClassifier (TF-IDF)",
        "Out-of-fold скор (log-odds) SGD-классификатора с L2-регуляризацией по тем же словным и символьным n-граммам TF-IDF.",
    ),
    "char_len": (
        "Длина текста в символах",
        "Общее количество символов (включая пробелы и пунктуацию). Помогает LightGBM по-разному калибровать вероятность для коротких и длинных текстов.",
    ),
    "word_count": (
        "Количество слов",
        "Число слов в тексте. Короткие тексты содержат меньше лексических улик, поэтому модель учитывает объём при оценке уверенности.",
    ),
    "sent_count": (
        "Количество предложений",
        "Число предложений по разделителям `.`, `!`, `?`, `…`. Характеризует развёрнутость и структуру текста.",
    ),
    "line_count": (
        "Количество строк",
        "Число строк (`splitlines`). У ответов LLM часто выше из-за списков, заголовков и дроблёных абзацев.",
    ),
    "para_count": (
        "Количество абзацев",
        "Число непустых абзацев, разделённых пустой строкой. Показывает привычку LLM разбивать текст на ровные блоки.",
    ),
    "avg_word_len": (
        "Средняя длина слова",
        "Среднее число символов в слове. Зависит от языка (в русском длиннее) и от склонности моделей к более книжной лексике.",
    ),
    "std_word_len": (
        "Разброс длин слов",
        "Стандартное отклонение длины слов. Отражает чередование служебных и сложных терминологических слов.",
    ),
    "avg_sent_len_words": (
        "Средняя длина предложения",
        "Среднее количество слов в предложении. Современные LLM обычно держат умеренную, ровную длину фраз.",
    ),
    "std_sent_len_words": (
        "Разброс длин предложений",
        "Стандартное отклонение длины предложений в словах. У людей часто выше из-за сочетания коротких реплик и длинных мыслей.",
    ),
    "cv_sent_len": (
        "Burstiness (коэф. вариации длин)",
        "Отношение разброса длин предложений к средней длине. Классический признак авторства: у людей ритм предложений заметно рванее, чем у ИИ.",
    ),
    "max_sent_len_words": (
        "Самое длинное предложение",
        "Максимум слов в одном предложении. Отлавливает человеческие длинные конструкции и особенности разных жанров.",
    ),
    "min_sent_len_words": (
        "Самое короткое предложение",
        "Минимум слов в одном предложении. Короткие фрагменты («Да.», «Посмотрим.») заметно чаще встречаются в живой человеческой речи.",
    ),
    "avg_para_len_chars": (
        "Средняя длина абзаца",
        "Средний объём абзаца в символах. Помогает отличать ровную журнально-структурную разбивку LLM от сплошного текста или обрывков.",
    ),
    "ttr": (
        "Лексическое разнообразие (TTR)",
        "Отношение числа уникальных слов к общему числу слов. Показывает богатство и повторяемость словаря с поправкой на длину.",
    ),
    "hapax_ratio": (
        "Доля слов с частотой 1 (Hapax)",
        "Процент слов, встретившихся в тексте ровно один раз. Отражает плотность редкой, нешаблонной лексики.",
    ),
    "bigram_unique_ratio": (
        "Уникальность биграмм",
        "Доля неповторяющихся пар соседних слов. Улавливает шаблонные повторы словосочетаний, характерные для генерации.",
    ),
    "long_word_ratio": (
        "Доля длинных слов (≥8 символов)",
        "Процент слов длиной от 8 букв. Различает формальный/академический стиль и разговорную речь (а также русский и английский).",
    ),
    "short_word_ratio": (
        "Доля коротких слов (≤3 символов)",
        "Процент коротких слов (союзы, предлоги, частицы). Чувствителен к языку и степени синтаксической сжатости текста.",
    ),
    "comma_ratio": (
        "Частота запятых",
        "Число запятых на символ текста. LLM очень последовательно расставляют запятые в вводных и сложных конструкциях, в отличие от многих живых авторов.",
    ),
    "period_ratio": (
        "Частота точек",
        "Число точек на символ текста. Отражает дробность текста и плотность законченных предложений.",
    ),
    "excl_ratio": (
        "Частота восклицательных знаков",
        "Число `!` на символ текста. Маркер эмоциональности: в отзывах, соцсетях и живых текстах распределяется иначе, чем у LLM.",
    ),
    "quest_ratio": (
        "Частота вопросительных знаков",
        "Число `?` на символ текста. Указывает на диалогичность, риторические вопросы и домен текста.",
    ),
    "colon_ratio": (
        "Частота двоеточий",
        "Число `:` на символ текста. LLM регулярно используют двоеточие перед списками, пояснениями и выводами.",
    ),
    "semicolon_ratio": (
        "Частота точек с запятой",
        "Число `;` на символ текста. Часто встречается в аккуратно выстроенных ответах ИИ («во-первых …; во-вторых …»).",
    ),
    "hyphen_ratio": (
        "Частота дефисов (`-`)",
        "Число ASCII-дефисов на символ. Помогает отличать человеческие тексты (где дефис ставят вместо тире) от типографских ответов LLM.",
    ),
    "em_dash_ratio": (
        "Частота длинного тире (`—`)",
        "Число типографских длинных тире на символ — один из самых известных стилистических маркеров современных чат-ботов.",
    ),
    "en_dash_ratio": (
        "Частота среднего тире (`–`)",
        "Число средних тире на символ. Отражает типографские привычки редакторов, веб-площадок и отдельных LLM.",
    ),
    "quote_ratio": (
        "Частота кавычек",
        "Суммарная доля `\"`, `'`, `«`, `»` на символ. Чувствительна к цитированию, прямой речи и стандартам форматирования.",
    ),
    "paren_ratio": (
        "Частота скобок",
        "Суммарная доля `(` и `)` на символ. Показывает привычку добавлять уточнения и пояснения в скобках.",
    ),
    "newline_ratio": (
        "Частота переносов строк",
        "Число одиночных `\\n` на символ текста. Сильно возрастает в стихах, списках и структурированных ответах ИИ.",
    ),
    "double_newline_ratio": (
        "Частота двойных переносов (`\\n\\n`)",
        "Число пустых строк-разделителей на символ. LLM часто отделяют каждый абзац и пункт пустой строкой.",
    ),
    "bullet_line_ratio": (
        "Доля строк-списков",
        "Доля строк, начинающихся с маркера (`- `, `* `, `•`) или нумерации (`1.`). Типичный признак структурированного ответа ИИ.",
    ),
    "markdown_marker_ratio": (
        "Частота Markdown-маркеров",
        "Доля `**`, `#` и `` ` `` на символ. Прямой индикатор разметки, которую часто оставляют LLM.",
    ),
    "upper_ratio": (
        "Доля заглавных букв",
        "Процент символов в верхнем регистре. Чувствителен к аккуратной капитализации начал предложений, имён собственных и аббревиатур.",
    ),
    "digit_ratio": (
        "Доля цифр",
        "Процент цифр в тексте. Помогает модели учитывать контекст домена (новости, факты, обзоры, списки).",
    ),
    "space_ratio": (
        "Доля пробелов",
        "Процент пробельных символов. Косвенно кодирует среднюю длину слова, плотность пунктуации и язык.",
    ),
    "cyrillic_ratio": (
        "Доля кириллицы",
        "Процент букв кириллицы в тексте. Позволяет единой двуязычной модели автоматически подстраивать пороги под русский язык.",
    ),
    "latin_ratio": (
        "Доля латиницы",
        "Процент латинских букв в тексте. Даёт модели сигнал языка (EN vs RU), а также наличие англицизмов и названий брендов внутри русского текста.",
    ),
    "all_caps_word_ratio": (
        "Доля слов КАПСОМ",
        "Процент слов (≥2 букв) полностью в верхнем регистре. Различает аббревиатуры и эмоциональное выделение в человеческих текстах.",
    ),
    "char_entropy": (
        "Энтропия символов (Шеннон)",
        "Информационная энтропия распределения символов (бит). Измеряет разнообразие и предсказуемость символьного состава текста.",
    ),
}


def _resolve_artifacts_dir() -> Path:
    path = ROOT_DIR / "artifacts"
    if not (path / "config.json").exists():
        raise FileNotFoundError(f"Could not locate {path / 'config.json'}")
    return path


def _sigmoid(x: float) -> float:
    x_clip = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + float(np.exp(-x_clip)))


def _detect_lang(cyrillic_ratio: float, latin_ratio: float) -> str:
    total = cyrillic_ratio + latin_ratio
    if total < 0.05:
        return "Mixed"
    cyr_share = cyrillic_ratio / total
    if cyr_share >= 0.7:
        return "RU"
    if cyr_share <= 0.3:
        return "EN"
    return "Mixed"


_state: dict[str, Any] = {}


def _load_bundle() -> dict[str, Any]:
    artifacts_dir = _resolve_artifacts_dir()
    with open(artifacts_dir / "config.json", "r", encoding="utf-8") as f:
        config = json.load(f)

    metrics = {}
    metrics_path = artifacts_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        word_vec = joblib.load(artifacts_dir / "vectorizer_word.joblib") if (config.get("uses_sgd") or config.get("uses_lr")) else None
        char_vec = joblib.load(artifacts_dir / "vectorizer_char.joblib") if (config.get("uses_sgd") or config.get("uses_lr")) else None
        lr_model = joblib.load(artifacts_dir / "lr_model.joblib") if config.get("uses_lr") else None
        sgd_model = joblib.load(artifacts_dir / "sgd_model.joblib") if config.get("uses_sgd") else None
        lgbm_model = joblib.load(artifacts_dir / "lgbm_best.joblib") if config.get("uses_stylo") else None

    feat_idx = {name: i for i, name in enumerate(FEATURE_NAMES)}
    top_features: list[dict[str, Any]] = []
    if lgbm_model is not None:
        lgbm_feature_names = list(FEATURE_NAMES)
        if config.get("uses_sgd"):
            lgbm_feature_names.append("sgd_logit")
        if config.get("uses_lr"):
            lgbm_feature_names.append("lr_logit")
        gains = lgbm_model.booster_.feature_importance(importance_type="gain")
        if len(gains) == len(lgbm_feature_names):
            total_gain = float(np.sum(gains)) or 1.0
            ranked = sorted(
                zip(lgbm_feature_names, gains),
                key=lambda kv: float(kv[1]),
                reverse=True,
            )[:20]
            for rank, (fname, gain_val) in enumerate(ranked, start=1):
                g = float(gain_val)
                title, desc = FEATURE_DESCRIPTIONS.get(
                    fname, (fname, "Статистический или стилометрический признак текста.")
                )
                top_features.append(
                    {
                        "rank": rank,
                        "feature": fname,
                        "title": title,
                        "description": desc,
                        "gain": round(g, 2),
                        "share_pct": round((g / total_gain) * 100.0, 2),
                    }
                )

    return {
        "artifacts_dir": artifacts_dir,
        "config": config,
        "metrics": metrics,
        "word_vec": word_vec,
        "char_vec": char_vec,
        "lr_model": lr_model,
        "sgd_model": sgd_model,
        "lgbm_model": lgbm_model,
        "feat_idx": feat_idx,
        "top_features": top_features,
    }


@asynccontextmanager
async def lifespan(_app: FastAPI):
    bundle = _load_bundle()
    _state.clear()
    _state.update(bundle)
    print(
        f"[app] Loaded model '{bundle['config']['best_model']}' "
        f"from {bundle['artifacts_dir']}",
        flush=True,
    )
    yield
    _state.clear()


app = FastAPI(title="SLOP.DETECT — Bilingual AI Text Detector", lifespan=lifespan)


@app.middleware("http")
async def limit_request_size(request: Request, call_next):
    if request.url.path == "/api/predict":
        cl = request.headers.get("content-length")
        if cl is not None:
            try:
                if int(cl) > MAX_BODY_BYTES:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Размер запроса превышает лимит {MAX_BODY_BYTES // 1024} КБ"},
                    )
            except ValueError:
                pass
    return await call_next(request)

if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class PredictRequest(BaseModel):
    text: str = Field(..., description="Input Russian or English text to classify")


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/metrics")
async def get_metrics() -> dict[str, Any]:
    if not _state:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded")
    return {
        "config": _state["config"],
        "metrics": _state["metrics"],
        "top_features": _state["top_features"],
        "max_text_chars": MAX_TEXT_CHARS,
        "artifacts_dir": str(_state["artifacts_dir"].relative_to(ROOT_DIR)).replace("\\", "/"),
    }


@app.get("/artifacts/{filename}")
async def get_artifact(filename: str) -> FileResponse:
    if filename not in ALLOWED_ARTIFACT_FILES:
        raise HTTPException(status_code=404, detail="Artifact not found")
    if not _state:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded")
    target = _state["artifacts_dir"] / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Artifact file missing on disk")
    return FileResponse(target, media_type="image/png")


@app.post("/api/predict")
async def predict(payload: PredictRequest) -> dict[str, Any]:
    if not _state:
        raise HTTPException(status_code=503, detail="Model bundle is not loaded")

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Текст не может быть пустым")
    if len(text) > MAX_TEXT_CHARS:
        limit_fmt = f"{MAX_TEXT_CHARS:,}".replace(",", " ")
        raise HTTPException(
            status_code=400,
            detail=f"Превышен лимит: максимум {limit_fmt} символов (сейчас {len(text):,})".replace(",", " "),
        )

    t0 = time.perf_counter()
    cfg = _state["config"]
    winner = cfg["best_model"]
    threshold = float(cfg.get("threshold", 0.5))

    Xs = extract_features_array([text])
    feat_idx = _state["feat_idx"]
    row = Xs[0]

    extra_cols: list[np.ndarray] = []
    ai_prob: float

    if cfg.get("uses_sgd") or cfg.get("uses_lr"):
        Xw = _state["word_vec"].transform([text]).astype(np.float32, copy=False)
        Xc = _state["char_vec"].transform([text]).astype(np.float32, copy=False)
        X_tfidf = sparse.hstack([Xw, Xc], format="csr", dtype=np.float32)

        if cfg.get("uses_sgd") and _state["sgd_model"] is not None:
            sgd_logit = _state["sgd_model"].decision_function(X_tfidf).astype(np.float32)
            extra_cols.append(sgd_logit)
        if cfg.get("uses_lr") and _state["lr_model"] is not None:
            lr_logit = _state["lr_model"].decision_function(X_tfidf).astype(np.float32)
            extra_cols.append(lr_logit)
        del Xw, Xc, X_tfidf

    if winner == "sgd" and extra_cols:
        ai_prob = _sigmoid(float(extra_cols[0][0]))
    elif winner == "lr" and extra_cols:
        ai_prob = _sigmoid(float(extra_cols[-1][0]))
    elif cfg.get("uses_stylo") and _state["lgbm_model"] is not None:
        X_in = np.column_stack([Xs, *extra_cols]) if extra_cols else Xs
        ai_prob = float(_state["lgbm_model"].predict_proba(X_in)[0, 1])
    else:
        raise HTTPException(status_code=500, detail=f"Unsupported model configuration: {winner}")

    inference_ms = (time.perf_counter() - t0) * 1000.0
    label = "ai" if ai_prob >= threshold else "human"
    detected_lang = _detect_lang(
        float(row[feat_idx["cyrillic_ratio"]]),
        float(row[feat_idx["latin_ratio"]]),
    )

    stats = {
        "word_count": int(row[feat_idx["word_count"]]),
        "sent_count": int(row[feat_idx["sent_count"]]),
        "avg_sent_len_words": round(float(row[feat_idx["avg_sent_len_words"]]), 2),
        "cv_sent_len": round(float(row[feat_idx["cv_sent_len"]]), 3),
        "ttr": round(float(row[feat_idx["ttr"]]), 3),
        "char_entropy": round(float(row[feat_idx["char_entropy"]]), 3),
        "comma_ratio": round(float(row[feat_idx["comma_ratio"]]), 4),
        "em_dash_ratio": round(float(row[feat_idx["em_dash_ratio"]]), 4),
        "double_newline_ratio": round(float(row[feat_idx["double_newline_ratio"]]), 4),
        "bullet_line_ratio": round(float(row[feat_idx["bullet_line_ratio"]]), 4),
    }

    return {
        "model": winner,
        "label": label,
        "ai_probability": round(ai_prob, 6),
        "human_probability": round(1.0 - ai_prob, 6),
        "detected_lang": detected_lang,
        "inference_ms": round(inference_ms, 1),
        "threshold": threshold,
        "max_text_chars": MAX_TEXT_CHARS,
        "stats": stats,
    }
