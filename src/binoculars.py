import math
import os
import re
import threading
import unicodedata

MULTI_NL_RE = re.compile(r"(?:\r\n|\r|\n)+")
INVISIBLE_RE = re.compile(
    r"[\u00ad\u034f\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\ufe00-\ufe0f\U000e0100-\U000e01ef]"
)
CYR_RE = re.compile(r"[\u0410-\u044f\u0401\u0451]")
LAT_RE = re.compile(r"[A-Za-z]")
GREEK_CONFUSABLES_RE = re.compile(
    r"[\u0391\u0392\u0395\u0397\u0399\u039a\u039c\u039d\u039f\u03a1\u03a4\u03a5\u03a7"
    r"\u03b1\u03b5\u03b9\u03ba\u03bd\u03bf\u03c1\u03c4\u03c5\u03c7]"
)
TO_CYR = str.maketrans({
    "a": "\u0430", "c": "\u0441", "e": "\u0435", "o": "\u043e", "p": "\u0440", "x": "\u0445",
    "y": "\u0443", "k": "\u043a", "m": "\u043c", "t": "\u0442", "h": "\u043d", "b": "\u0432",
    "A": "\u0410", "B": "\u0412", "C": "\u0421", "E": "\u0415", "H": "\u041d", "K": "\u041a",
    "M": "\u041c", "O": "\u041e", "P": "\u0420", "T": "\u0422", "X": "\u0425", "Y": "\u0423",
    "\u03bf": "\u043e", "\u03b1": "\u0430", "\u03b5": "\u0435", "\u03c1": "\u0440", "\u03ba": "\u043a", "\u03c7": "\u0445",
    "\u0391": "\u0410", "\u0392": "\u0412", "\u0395": "\u0415", "\u039a": "\u041a", "\u039c": "\u041c",
    "\u039f": "\u041e", "\u03a1": "\u0420", "\u03a4": "\u0422", "\u03a5": "\u0423", "\u03a7": "\u0425",
    "\u0456": "\u0438", "\u0455": "\u0441", "\u0406": "\u0418", "\u0405": "\u0421",
})
TO_LAT = str.maketrans({
    "\u0430": "a", "\u0441": "c", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0445": "x",
    "\u0443": "y", "\u043a": "k", "\u043c": "m", "\u0442": "t", "\u043d": "h", "\u0432": "b",
    "\u0410": "A", "\u0412": "B", "\u0421": "C", "\u0415": "E", "\u041d": "H", "\u041a": "K",
    "\u041c": "M", "\u041e": "O", "\u0420": "P", "\u0422": "T", "\u0425": "X", "\u0423": "Y",
    "\u0456": "i", "\u0455": "s", "\u0406": "I", "\u0405": "S",
    "\u03bf": "o", "\u03b1": "a", "\u03b5": "e", "\u03b9": "i", "\u03ba": "k",
    "\u03bd": "v", "\u03c1": "p", "\u03c4": "t", "\u03c5": "u", "\u03c7": "x",
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0397": "H", "\u0399": "I", "\u039a": "K",
    "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
})


def sanitize_text(text: str) -> str:
    """Strip invisible characters and normalize mixed-script homoglyphs."""
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    text = INVISIBLE_RE.sub("", text)
    text = MULTI_NL_RE.sub("\n", text)
    text_is_cyr = len(CYR_RE.findall(text)) >= len(LAT_RE.findall(text))

    def _fix_word(match: re.Match) -> str:
        word = match.group(0)
        n_cyr = len(CYR_RE.findall(word))
        n_lat = len(LAT_RE.findall(word))
        has_greek = bool(GREEK_CONFUSABLES_RE.search(word))
        if (n_cyr > 0 and n_lat > 0) or has_greek:
            if (n_cyr > 0 and n_cyr >= n_lat) or (n_cyr == 0 and n_lat == 0 and text_is_cyr):
                return word.translate(TO_CYR)
            if n_lat > n_cyr or (n_cyr == 0 and n_lat == 0 and not text_is_cyr):
                return word.translate(TO_LAT)
        return word

    return re.sub(r"[^\W_]+", _fix_word, text).strip()


def _sigmoid(x):
    x = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


class BinocularsDetector:
    def __init__(
        self,
        observer_name="Qwen/Qwen2.5-3B",
        performer_name="Qwen/Qwen2.5-3B-Instruct",
        max_length=256,
        threshold=0.972,
        load_in_4bit=False,
    ):
        self.observer_name = observer_name
        self.performer_name = performer_name
        self.max_length = int(max_length)
        self.threshold = float(threshold)
        self.load_in_4bit = bool(load_in_4bit)
        self._lock = threading.Lock()
        self._loaded = False
        self._device = "cpu"
        self.tokenizer = None
        self.observer = None
        self.performer = None

    def _ensure_loaded(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            os.environ.setdefault("USE_HUB_KERNELS", "0")
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            use_cuda = torch.cuda.is_available()
            self._device = "cuda:0" if use_cuda else "cpu"
            self.tokenizer = AutoTokenizer.from_pretrained(self.observer_name)

            if self.load_in_4bit and use_cuda:
                from transformers import BitsAndBytesConfig

                print(
                    f"Loading Binoculars pair: {self.observer_name} + {self.performer_name} "
                    f"on {self._device} (4-bit NF4)",
                    flush=True,
                )
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                self.observer = AutoModelForCausalLM.from_pretrained(
                    self.observer_name,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
                self.observer.eval()
                self.observer.config.use_cache = False

                self.performer = AutoModelForCausalLM.from_pretrained(
                    self.performer_name,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
                self.performer.eval()
                self.performer.config.use_cache = False
                vram_gb = torch.cuda.memory_allocated() / 1e9
                print(f"Binoculars 4-bit NF4 loaded. VRAM: {vram_gb:.2f} GB", flush=True)
            else:
                if self.load_in_4bit and not use_cuda:
                    print("Note: 4-bit quantization requires CUDA; falling back to CPU bfloat16.", flush=True)
                dtype = torch.float16 if use_cuda else torch.bfloat16
                print(
                    f"Loading Binoculars pair: {self.observer_name} + {self.performer_name} "
                    f"on {self._device} ({dtype})",
                    flush=True,
                )
                self.observer = AutoModelForCausalLM.from_pretrained(
                    self.observer_name,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                ).to(self._device)
                self.observer.eval()
                self.observer.config.use_cache = False

                self.performer = AutoModelForCausalLM.from_pretrained(
                    self.performer_name,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                ).to(self._device)
                self.performer.eval()
                self.performer.config.use_cache = False
            self._loaded = True

    def score(self, text):
        self._ensure_loaded()
        import torch
        import torch.nn.functional as F

        clean = sanitize_text(text)
        enc = self.tokenizer(
            clean,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=True,
        )
        input_ids = enc["input_ids"].to(self._device)
        model_label = f"binoculars ({self.observer_name.split('/')[-1]})"
        if input_ids.shape[1] < 2:
            return {
                "bino_score": None,
                "ppl_perf": None,
                "x_ppl": None,
                "ai_probability": 0.5,
                "label": "human",
                "threshold": self.threshold,
                "model": model_label,
            }

        with torch.no_grad():
            logits_obs = self.observer(input_ids=input_ids).logits[0, :-1, :].float()
            logits_perf = self.performer(input_ids=input_ids).logits[0, :-1, :].float()
            targets = input_ids[0, 1:]

            ppl_perf = F.cross_entropy(logits_perf, targets).item()
            p_obs = F.softmax(logits_obs, dim=-1)
            log_q_perf = F.log_softmax(logits_perf, dim=-1)
            x_ppl = (-(p_obs * log_q_perf).sum(dim=-1).mean()).item()
            del logits_obs, logits_perf, p_obs, log_q_perf

        if self._device.startswith("cuda"):
            torch.cuda.empty_cache()

        bino_score = ppl_perf / (x_ppl + 1e-8)
        ai_prob = _sigmoid((self.threshold - bino_score) * 14.0)
        label = "ai" if bino_score <= self.threshold else "human"
        return {
            "bino_score": round(float(bino_score), 6),
            "ppl_perf": round(float(ppl_perf), 4),
            "x_ppl": round(float(x_ppl), 4),
            "ai_probability": round(ai_prob, 6),
            "label": label,
            "threshold": self.threshold,
            "model": model_label,
        }
