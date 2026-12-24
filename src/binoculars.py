import math
import re
import threading

MULTI_NL_RE = re.compile(r"(?:\r\n|\r|\n)+")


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

        clean = MULTI_NL_RE.sub("\n", text).strip()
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
