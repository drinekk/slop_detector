import asyncio
import hmac
import json
import os
import sys
import time
import urllib.error
import urllib.request
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from scipy import sparse
from sklearn.exceptions import InconsistentVersionWarning

SRC_DIR = Path(__file__).resolve().parent
ROOT_DIR = SRC_DIR.parent
WEB_DIR = ROOT_DIR / "web"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from features import FEATURE_NAMES, extract_features_array

ALLOWED_PLOTS = {"roc_curves.png", "feature_importance.png", "qlora_roc.png", "binoculars_results.png"}
MAX_TEXT_CHARS = 30_000
MAX_BODY_BYTES = 256 * 1024

ENABLE_BINOCULARS = os.getenv("ENABLE_BINOCULARS", "0") == "1"
BINO_REMOTE_URL = os.getenv("BINO_REMOTE_URL", "").strip().rstrip("/")
BINO_REMOTE_TIMEOUT = float(os.getenv("BINO_REMOTE_TIMEOUT", "60"))
BINO_ADMIN_TOKEN = os.getenv("BINO_ADMIN_TOKEN", "").strip()
BINO_OBSERVER = os.getenv("BINO_OBSERVER", "Qwen/Qwen2.5-3B")
BINO_PERFORMER = os.getenv("BINO_PERFORMER", "Qwen/Qwen2.5-3B-Instruct")
BINO_MAX_LENGTH = int(os.getenv("BINO_MAX_LENGTH", "256"))
BINO_THRESHOLD = float(os.getenv("BINO_THRESHOLD", "0.972"))
BINO_LOAD_IN_4BIT = os.getenv("BINO_LOAD_IN_4BIT", "0") == "1"

runtime_bino_url = BINO_REMOTE_URL


def get_bino_source() -> str:
    if runtime_bino_url:
        return "remote"
    if ENABLE_BINOCULARS:
        return "local"
    return "off"


def is_bino_enabled() -> bool:
    return bool(runtime_bino_url) or ENABLE_BINOCULARS

bino_detector = None
if ENABLE_BINOCULARS and not BINO_REMOTE_URL:
    from binoculars import BinocularsDetector

    bino_detector = BinocularsDetector(
        observer_name=BINO_OBSERVER,
        performer_name=BINO_PERFORMER,
        max_length=BINO_MAX_LENGTH,
        threshold=BINO_THRESHOLD,
        load_in_4bit=BINO_LOAD_IN_4BIT,
    )

FEATURE_DESCRIPTIONS = {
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

state = {}


def sigmoid(x):
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + float(np.exp(-x)))


def call_remote_binoculars(text: str, remote_url: str) -> dict:
    target = remote_url if remote_url.endswith("/score") else f"{remote_url}/score"
    body = json.dumps({"text": text}).encode("utf-8")
    req = urllib.request.Request(
        target,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": "slop-detect/1.0",
            "ngrok-skip-browser-warning": "1",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=BINO_REMOTE_TIMEOUT) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Удалённый GPU-бэкенд Binoculars вернул ошибку HTTP {exc.code}.",
        ) from exc
    except TimeoutError as exc:
        raise HTTPException(
            status_code=504,
            detail="Превышено время ожидания ответа от удалённого GPU-бэкенда Binoculars.",
        ) from exc
    except urllib.error.URLError as exc:
        if isinstance(exc.reason, TimeoutError):
            raise HTTPException(
                status_code=504,
                detail="Превышено время ожидания ответа от удалённого GPU-бэкенда Binoculars.",
            ) from exc
        raise HTTPException(
            status_code=502,
            detail="Не удалось подключиться к удалённому GPU-бэкенду Binoculars (проверьте, запущен ли Colab/Kaggle туннель).",
        ) from exc
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail="Удалённый GPU-бэкенд Binoculars вернул некорректный JSON.",
        ) from exc

    if not isinstance(data, dict) or "ai_probability" not in data or "label" not in data:
        raise HTTPException(
            status_code=502,
            detail="Удалённый GPU-бэкенд Binoculars вернул неполный ответ.",
        )
    return data


def detect_lang(cyr_ratio, lat_ratio):
    total = cyr_ratio + lat_ratio
    if total < 0.05:
        return "Mixed"
    share = cyr_ratio / total
    if share >= 0.7:
        return "RU"
    if share <= 0.3:
        return "EN"
    return "Mixed"


def get_top_features(lgbm_model, config):
    if lgbm_model is None:
        return []
    names = list(FEATURE_NAMES)
    if config.get("uses_sgd"):
        names.append("sgd_logit")
    if config.get("uses_lr"):
        names.append("lr_logit")

    gains = lgbm_model.booster_.feature_importance(importance_type="gain")
    if len(gains) != len(names):
        return []

    total = float(np.sum(gains)) or 1.0
    ranked = sorted(zip(names, gains), key=lambda kv: float(kv[1]), reverse=True)[:20]

    result = []
    for rank, (name, gain_val) in enumerate(ranked, start=1):
        g = float(gain_val)
        title, desc = FEATURE_DESCRIPTIONS.get(name, (name, "Статистический признак текста."))
        result.append(
            {
                "rank": rank,
                "feature": name,
                "title": title,
                "description": desc,
                "gain": round(g, 2),
                "share_pct": round((g / total) * 100.0, 2),
            }
        )
    return result


def load_bundle():
    artifacts_dir = ROOT_DIR / "artifacts"
    cfg_path = artifacts_dir / "config.json"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing {cfg_path}")

    with open(cfg_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    metrics = {}
    metrics_path = artifacts_dir / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, "r", encoding="utf-8") as f:
            metrics = json.load(f)

    needs_tfidf = config.get("uses_sgd") or config.get("uses_lr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", InconsistentVersionWarning)
        word_vec = joblib.load(artifacts_dir / "vectorizer_word.joblib") if needs_tfidf else None
        char_vec = joblib.load(artifacts_dir / "vectorizer_char.joblib") if needs_tfidf else None
        lr_model = joblib.load(artifacts_dir / "lr_model.joblib") if config.get("uses_lr") else None
        sgd_model = joblib.load(artifacts_dir / "sgd_model.joblib") if config.get("uses_sgd") else None
        lgbm_model = joblib.load(artifacts_dir / "lgbm_best.joblib") if config.get("uses_stylo") else None

    return {
        "artifacts_dir": artifacts_dir,
        "config": config,
        "metrics": metrics,
        "word_vec": word_vec,
        "char_vec": char_vec,
        "lr_model": lr_model,
        "sgd_model": sgd_model,
        "lgbm_model": lgbm_model,
        "feat_idx": {name: i for i, name in enumerate(FEATURE_NAMES)},
        "top_features": get_top_features(lgbm_model, config),
    }


@asynccontextmanager
async def lifespan(_app):
    bundle = load_bundle()
    state.clear()
    state.update(bundle)
    print(f"Loaded {bundle['config']['best_model']} from {bundle['artifacts_dir']}", flush=True)
    yield
    state.clear()


app = FastAPI(title="SLOP.DETECT — Bilingual AI Text Detector", lifespan=lifespan)


@app.middleware("http")
async def check_body_size(request: Request, call_next):
    if request.url.path == "/api/predict":
        raw_len = request.headers.get("content-length")
        if raw_len and raw_len.isdigit() and int(raw_len) > MAX_BODY_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": f"Размер запроса превышает лимит {MAX_BODY_BYTES // 1024} КБ"},
            )
    return await call_next(request)


if WEB_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


class PredictRequest(BaseModel):
    text: str
    mode: str = "fast"


class BinoUrlUpdate(BaseModel):
    url: str


@app.post("/api/bino-url")
async def update_bino_url(payload: BinoUrlUpdate, request: Request):
    global runtime_bino_url
    if not BINO_ADMIN_TOKEN:
        raise HTTPException(status_code=403, detail="BINO_ADMIN_TOKEN не задан на сервере")
    token = request.headers.get("x-admin-token", "")
    if not hmac.compare_digest(token, BINO_ADMIN_TOKEN):
        raise HTTPException(status_code=403, detail="Неверный X-Admin-Token")

    url = payload.url.strip().rstrip("/")
    if url and not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
        raise HTTPException(
            status_code=400,
            detail="URL должен начинаться с https:// (или http://127.0.0.1 / http://localhost)",
        )
    runtime_bino_url = url
    return {
        "status": "ok",
        "bino_remote_url": runtime_bino_url,
        "binoculars_enabled": is_bino_enabled(),
        "binoculars_source": get_bino_source(),
    }


@app.get("/")
async def index():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/metrics")
async def get_metrics():
    if not state:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")
    return {
        "config": state["config"],
        "metrics": state["metrics"],
        "top_features": state["top_features"],
        "max_text_chars": MAX_TEXT_CHARS,
        "binoculars_enabled": is_bino_enabled(),
        "binoculars_source": get_bino_source(),
        "binoculars_model": BINO_OBSERVER,
        "artifacts_dir": str(state["artifacts_dir"].relative_to(ROOT_DIR)).replace("\\", "/"),
    }


@app.get("/artifacts/{filename}")
async def get_artifact(filename: str):
    if filename not in ALLOWED_PLOTS or not state:
        raise HTTPException(status_code=404, detail="Файл не найден")
    target = state["artifacts_dir"] / filename
    if not target.exists():
        raise HTTPException(status_code=404, detail="Файл отсутствует")
    return FileResponse(target, media_type="image/png")


@app.post("/api/predict")
async def predict(payload: PredictRequest):
    if not state:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")

    text = payload.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="Текст не может быть пустым")
    if len(text) > MAX_TEXT_CHARS:
        limit_str = f"{MAX_TEXT_CHARS:,}".replace(",", " ")
        cur_str = f"{len(text):,}".replace(",", " ")
        raise HTTPException(
            status_code=400,
            detail=f"Превышен лимит: максимум {limit_str} символов (сейчас {cur_str})",
        )

    t0 = time.perf_counter()
    mode = payload.mode if payload.mode in ("fast", "binoculars") else "fast"
    xs = extract_features_array([text])
    idx = state["feat_idx"]
    row = xs[0]
    detected_lang = detect_lang(float(row[idx["cyrillic_ratio"]]), float(row[idx["latin_ratio"]]))
    stats = {
        "word_count": int(row[idx["word_count"]]),
        "sent_count": int(row[idx["sent_count"]]),
        "avg_sent_len_words": round(float(row[idx["avg_sent_len_words"]]), 2),
        "cv_sent_len": round(float(row[idx["cv_sent_len"]]), 3),
        "ttr": round(float(row[idx["ttr"]]), 3),
        "char_entropy": round(float(row[idx["char_entropy"]]), 3),
        "comma_ratio": round(float(row[idx["comma_ratio"]]), 4),
        "em_dash_ratio": round(float(row[idx["em_dash_ratio"]]), 4),
        "bullet_line_ratio": round(float(row[idx["bullet_line_ratio"]]), 4),
    }

    if mode == "binoculars":
        if runtime_bino_url:
            bino_res = await asyncio.to_thread(call_remote_binoculars, text, runtime_bino_url)
        elif ENABLE_BINOCULARS and bino_detector is not None:
            bino_res = await asyncio.to_thread(bino_detector.score, text)
        else:
            raise HTTPException(
                status_code=503,
                detail="Режим Binoculars отключён. Задайте BINO_REMOTE_URL (Colab/Kaggle GPU) или ENABLE_BINOCULARS=1.",
            )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        ai_prob = float(bino_res["ai_probability"])
        model_label = bino_res.get("model") or f"binoculars ({BINO_OBSERVER.split('/')[-1]})"
        bino_thr = float(bino_res.get("threshold", BINO_THRESHOLD))
        return {
            "model": model_label,
            "mode": "binoculars",
            "label": bino_res["label"],
            "ai_probability": round(ai_prob, 6),
            "human_probability": round(1.0 - ai_prob, 6),
            "bino_score": bino_res.get("bino_score"),
            "bino_threshold": bino_thr,
            "detected_lang": detected_lang,
            "inference_ms": round(elapsed_ms, 1),
            "threshold": 0.5,
            "max_text_chars": MAX_TEXT_CHARS,
            "stats": stats,
        }

    cfg = state["config"]
    winner = cfg["best_model"]
    threshold = float(cfg.get("threshold", 0.5))

    logits = []
    if cfg.get("uses_sgd") or cfg.get("uses_lr"):
        xw = state["word_vec"].transform([text]).astype(np.float32, copy=False)
        xc = state["char_vec"].transform([text]).astype(np.float32, copy=False)
        x_tfidf = sparse.hstack([xw, xc], format="csr", dtype=np.float32)

        if cfg.get("uses_sgd") and state["sgd_model"] is not None:
            logits.append(state["sgd_model"].decision_function(x_tfidf).astype(np.float32))
        if cfg.get("uses_lr") and state["lr_model"] is not None:
            logits.append(state["lr_model"].decision_function(x_tfidf).astype(np.float32))
        del xw, xc, x_tfidf

    if winner == "sgd" and logits:
        ai_prob = sigmoid(float(logits[0][0]))
    elif winner == "lr" and logits:
        ai_prob = sigmoid(float(logits[-1][0]))
    elif cfg.get("uses_stylo") and state["lgbm_model"] is not None:
        x_in = np.column_stack([xs, *logits]) if logits else xs
        ai_prob = float(state["lgbm_model"].predict_proba(x_in)[0, 1])
    else:
        raise HTTPException(status_code=500, detail=f"Неизвестная модель: {winner}")

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "model": winner,
        "mode": "fast",
        "label": "ai" if ai_prob >= threshold else "human",
        "ai_probability": round(ai_prob, 6),
        "human_probability": round(1.0 - ai_prob, 6),
        "detected_lang": detected_lang,
        "inference_ms": round(elapsed_ms, 1),
        "threshold": threshold,
        "max_text_chars": MAX_TEXT_CHARS,
        "stats": stats,
    }
