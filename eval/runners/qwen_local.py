"""
Qwen2.5-Coder-1.5B local runner via transformers on MPS/CPU.

Device and dtype selection (PITFALLS.md #8, RESEARCH.md anti-patterns):
    - MPS available: device="mps", dtype=torch.float16 (NEVER bfloat16 on MPS)
    - CPU fallback:  device="cpu", dtype=torch.float32
    - device_map is set EXPLICITLY (never "auto" -- can route layers to CPU unexpectedly)
    - torch_dtype is set EXPLICITLY (never "auto" -- picks bfloat16 based on CUDA conventions)

Model: Qwen/Qwen2.5-Coder-1.5B (BASE, not Instruct -- PITFALLS.md Integration Gotchas)

Memory footprint (M1/8GB):
    - float16 weights: ~3 GB
    - KV cache for 512 tokens: ~200-400 MB additional
    - Total: ~3.5 GB peak -- fits comfortably in 8 GB unified memory

Speed estimate on M1 via MPS:
    - 15-30 tok/sec via transformers+MPS (community benchmarks)
    - If baseline run exceeds 90 min, switch to mlx_lm.generate (see RESEARCH.md)

First-time construction downloads ~3 GB from Hugging Face Hub.
Cache location: ~/.cache/huggingface/hub/
"""
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

from .base import BaseRunner

MODEL_ID = "Qwen/Qwen2.5-Coder-1.5B"


class QwenLocalRunner(BaseRunner):
    """Real Qwen2.5-Coder-1.5B runner.

    Loads model at construction time (one download on first use, then cached).
    Runs inference on MPS (float16) or CPU (float32).

    Args:
        temperature: Sampling temperature. Defaults to 0.2 (CONTEXT.md locked protocol).
        max_new_tokens: Maximum new tokens to generate. Defaults to 512.

    NOTE: First instantiation downloads ~3 GB from HuggingFace Hub.
          Cache lives at ~/.cache/huggingface/hub/
          Subsequent instantiations are fast (cache hit).
          Tests that instantiate this class are marked @pytest.mark.slow.
    """

    MODEL_ID = MODEL_ID

    def __init__(self, temperature: float = 0.2, max_new_tokens: int = 512) -> None:
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

        # Device and dtype selection -- explicit, never "auto".
        # PITFALLS.md #8: bfloat16 is NOT supported on MPS M1.
        # RESEARCH.md: device_map="auto" can route layers to CPU unexpectedly.
        if torch.backends.mps.is_available():
            self.device = "mps"
            self.dtype = torch.float16
        else:
            self.device = "cpu"
            self.dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL_ID,
            torch_dtype=self.dtype,
            device_map=self.device,
        )
        # Disable dropout for inference stability
        self.model.eval()

    @property
    def name(self) -> str:
        """Runner identifier -- locked string 'qwen_base'; aggregator depends on this exact value."""
        return "qwen_base"

    def generate(self, prompt: str) -> str:
        """Generate LSL code for the given prompt.

        Uses do_sample=True with temperature=0.2 (near-greedy but slightly varied
        across the 3 passes, needed for spread metric -- RESEARCH.md aggregator math).

        Does NOT use:
        - do_sample=False (would ignore temperature)
        - torch.compile (MPS compile support is broken -- RESEARCH.md)
        - bitsandbytes quantization (fp16 on MPS is the right Phase 1 path)

        Returns only newly generated tokens (slices from input_ids.shape[1] onward).
        """
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                temperature=self.temperature,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        # Decode only newly generated tokens (exclude the prompt tokens)
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        return self.tokenizer.decode(new_tokens, skip_special_tokens=True)
