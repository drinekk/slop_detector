import os
import threading

from binoculars import sanitize_text


class QLoRADetector:
    def __init__(
        self,
        base_model="Qwen/Qwen2.5-3B",
        adapter_dir="qlora_adapter",
        max_length=384,
        threshold=0.5,
        load_in_4bit=True,
    ):
        self.base_model = base_model
        self.adapter_dir = adapter_dir
        self.max_length = int(max_length)
        self.threshold = float(threshold)
        self.load_in_4bit = bool(load_in_4bit)
        self._lock = threading.Lock()
        self._loaded = False
        self._device = "cpu"
        self.tokenizer = None
        self.model = None

    def _ensure_loaded(self):
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            os.environ.setdefault("USE_HUB_KERNELS", "0")
            import torch
            from peft import PeftModel
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            use_cuda = torch.cuda.is_available()
            self._device = "cuda:0" if use_cuda else "cpu"

            tok_src = (
                self.adapter_dir
                if os.path.exists(os.path.join(self.adapter_dir, "tokenizer.json"))
                else self.base_model
            )
            self.tokenizer = AutoTokenizer.from_pretrained(tok_src)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.padding_side = "right"

            if self.load_in_4bit and use_cuda:
                from transformers import BitsAndBytesConfig

                print(
                    f"Loading QLoRA classifier: {self.base_model} + {self.adapter_dir} "
                    f"on {self._device} (4-bit NF4)",
                    flush=True,
                )
                bnb_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.float16,
                    bnb_4bit_use_double_quant=True,
                )
                base = AutoModelForSequenceClassification.from_pretrained(
                    self.base_model,
                    num_labels=2,
                    quantization_config=bnb_cfg,
                    device_map={"": 0},
                    low_cpu_mem_usage=True,
                )
            else:
                if self.load_in_4bit and not use_cuda:
                    print("Note: 4-bit quantization requires CUDA; falling back to CPU bfloat16.", flush=True)
                dtype = torch.float16 if use_cuda else torch.bfloat16
                print(
                    f"Loading QLoRA classifier: {self.base_model} + {self.adapter_dir} "
                    f"on {self._device} ({dtype})",
                    flush=True,
                )
                base = AutoModelForSequenceClassification.from_pretrained(
                    self.base_model,
                    num_labels=2,
                    dtype=dtype,
                    low_cpu_mem_usage=True,
                ).to(self._device)

            base.config.pad_token_id = self.tokenizer.pad_token_id
            base.config.use_cache = False
            self.model = PeftModel.from_pretrained(base, self.adapter_dir)
            self.model.eval()
            if use_cuda:
                vram_gb = torch.cuda.memory_allocated() / 1e9
                print(f"QLoRA classifier loaded. VRAM: {vram_gb:.2f} GB", flush=True)
            self._loaded = True

    def score(self, text):
        self._ensure_loaded()
        import torch

        clean = sanitize_text(text)
        model_label = f"qlora ({self.base_model.split('/')[-1]})"
        if not clean:
            return {
                "ai_probability": 0.5,
                "label": "human",
                "threshold": self.threshold,
                "model": model_label,
            }

        enc = self.tokenizer(
            clean,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
        ).to(self._device)

        with torch.no_grad():
            logits = self.model(**enc).logits[0].float()
            ai_prob = torch.softmax(logits, dim=-1)[1].item()
            del logits, enc

        if self._device.startswith("cuda"):
            torch.cuda.empty_cache()

        return {
            "ai_probability": round(float(ai_prob), 6),
            "label": "ai" if ai_prob >= self.threshold else "human",
            "threshold": self.threshold,
            "model": model_label,
        }
