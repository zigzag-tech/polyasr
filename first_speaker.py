"""Decode a later piece of a dictation with the speaker's opening in front of it.

A first-speaker model writes only the person who speaks first in the audio it is
given. The server decodes a long dictation in pieces, and a later piece does not
hold that person's opening, so on its own its "first speaker" may be somebody
else. Here the model hears the first piece (the opening) and then this one, and
is handed what it already wrote for the opening, so what it adds is this piece,
by the same person. The opening is a whole piece because that ends at a pause
and its text is known: a cut inside a word would make the model write the word
again in every later piece.
"""
from __future__ import annotations

import re

import numpy as np

SR = 16000
GAP_SEC = 0.5
_CJK = re.compile(r"[\u3400-\u9fff]")
_PUNCT = " \t\n.,;:!?…。，、；：！？"


def answer_prefix(tag: str, opening_text: str) -> str:
    """What the model has 'already written'. Any Chinese means the Chinese tag:
    under the English one the model translates instead of transcribing. The
    opening's last punctuation is left out: a pause can fall inside a sentence,
    and after a full stop the model may take the dictation for finished."""
    lang = "Chinese" if _CJK.search(opening_text) or tag == "Chinese" else (tag or "English")
    return f"language {lang}<asr_text>{opening_text.rstrip(_PUNCT)}"


def _tag(answer_start: str) -> str:
    """The language the model names first. It covers opening and piece together:
    an English opening may be followed by Chinese."""
    head = re.match(r"\s*language\s+([A-Za-z]+)", answer_start)
    return head[1] if head else ""


def _join_audio(opening: np.ndarray, piece: np.ndarray) -> np.ndarray:
    return np.concatenate([opening, np.zeros(int(GAP_SEC * SR), np.float32), piece]).astype(np.float32)


def transcribe_after_opening(session, opening: np.ndarray, opening_text: str,
                             piece: np.ndarray, *, context: str = "",
                             max_new_tokens: int = 256) -> str:
    """Text of `piece` only (raw model text, wait marks included). MLX."""
    import mlx.core as mx
    from mlx_qwen3_asr.audio import compute_features
    from mlx_qwen3_asr.generate import GenerationConfig, generate
    from mlx_qwen3_asr.tokenizer import parse_asr_output

    tok, model = session.tokenizer, session.model
    audio = _join_audio(opening, piece)
    mel, lens = compute_features(audio)
    feats, _ = model.audio_tower(mel.astype(session.dtype), lens)
    prompt = tok.build_prompt_tokens(n_audio_tokens=feats.shape[1], context=context)

    def run(tokens, budget):
        ids = mx.array([tokens])
        pos = mx.arange(ids.shape[1])[None, :]
        out = generate(model=model, input_ids=ids, audio_features=feats,
                       position_ids=mx.stack([pos, pos, pos], axis=1),
                       config=GenerationConfig(max_new_tokens=budget, temperature=0.0))
        return tok.decode(out)

    text = run(prompt + list(tok.encode(answer_prefix(_tag(run(prompt, 6)), opening_text))),
               max_new_tokens)
    # It may close the opening's sentence first; that mark is not the piece's.
    return parse_asr_output(text, user_language="unknown")[1].lstrip(_PUNCT)


def transcribe_after_opening_cuda(model, opening: np.ndarray, opening_text: str,
                                  piece: np.ndarray, *, context: str = "",
                                  max_new_tokens: int = 256) -> str:
    """The same for the `qwen_asr` / `r2t2` packages (vLLM or transformers)."""
    from qwen_asr.inference.utils import parse_asr_output

    audio = _join_audio(opening, piece)
    base = model._build_text_prompt(context=context, force_language=None)

    def run(prompt, budget):
        if model.backend == "vllm":
            from vllm import SamplingParams
            out = model.model.generate([{"prompt": prompt, "multi_modal_data": {"audio": [audio]}}],
                                       sampling_params=SamplingParams(temperature=0.0, max_tokens=budget),
                                       use_tqdm=False)
            return out[0].outputs[0].text
        x = model.processor(text=[prompt], audio=[audio], return_tensors="pt", padding=True)
        x = x.to(model.model.device).to(model.model.dtype)
        ids = model.model.generate(**x, max_new_tokens=budget).sequences[:, x["input_ids"].shape[1]:]
        return model.processor.batch_decode(ids, skip_special_tokens=True,
                                            clean_up_tokenization_spaces=False)[0]

    text = run(base + answer_prefix(_tag(run(base, 6)), opening_text), max_new_tokens)
    return parse_asr_output(text, user_language="unknown")[1].lstrip(_PUNCT)
