"""Language cortex adapter (v2.2).

- generate():  brain SpeechIntent (act + grounded facts) -> short Japanese utterance
                via local VLM (Ollama / OpenAI-compatible) or the deterministic Proto-Translator.
- extract_intent_json():  user utterance -> {intent, topic, valence, mentions_screen, is_question}
                via the VLM in JSON mode (validated by voice.understanding; rule+ruri fallback there).
- apply_guard():  SpeechGuard verdict; a rejected VLM sentence is replaced by the Proto-Translator.
The VLM never chooses the act: it only phrases what the brain decided.
"""

from __future__ import annotations

import base64
from dataclasses import dataclass, field
import io
import json
import re
import time
from typing import Any
from PIL import Image
import requests

from fluctlight_desktop.voice.speech_act_planner import GroundedProtoRenderer
from fluctlight_desktop.voice.understanding import INTENT_JSON_INSTRUCTION, _first_json_object


_THINK_RE = re.compile(r"<think>.*?</think>", re.S)

STRICT_ACTS = frozenset({"REPORT_MEMORY", "DECLINE_ACTION", "DECLINE_UNKNOWN", "INTRODUCE_SELF", "ACK_QUIET"})
CONVERSATIONAL_ACTS = frozenset({
    "SMALLTALK", "EMPATHIZE", "OFFER_INSIGHT", "OFFER_HELP",
    "REPORT_STATE", "REPORT_ATTENTION", "GREET", "THANK",
})

ACT_DESCRIPTIONS_JA = {
    "STAY_QUIET": "黙って見守る",
    "SACCADE_ZOOM": "画面の一部を拡大して見る",
    "ASK_QUESTION": "ユーザーの作業について短く質問する",
    "OFFER_INSIGHT": "観測した予想外の変化を短く伝える",
    "EMPATHIZE_REST": "疲れをいたわり休憩を提案する",
    "ACK_QUIET": "静かにすると短く了承する（質問しない）",
    "REPORT_STATE": "自分の気分・疲労・好奇心を正直に伝える",
    "REPORT_ATTENTION": "今どこに注目しているかを伝える",
    "OFFER_HELP": "手伝いを申し出る",
    "THANK": "お礼を言う",
    "EMPATHIZE": "ユーザーのつらさに共感する",
    "GREET": "挨拶を返す",
    "SUGGEST_REST": "休憩・おやすみを提案する",
    "SMALLTALK": "雑談に短く応じる",
    "ASK_CONCEPT": "初めて見る画面が何なのか、ユーザーに短く教えてほしいと頼む（推測で名前を言わない）",
    "LEARNED_CONCEPT": "教わった画面の名前を復唱して、覚えたとお礼を言う",
    "REPORT_MEMORY": "記憶について聞かれたので、facts にある記憶だけを答える（facts に無ければ覚えていないと正直に言う）",
    "DECLINE_ACTION": "頼まれた操作は自分にはできないと、やさしく断る（引き受けない・やったふりをしない）",
    "DECLINE_UNKNOWN": "画面の外の情報は見られないので分からないと正直に言う（推測で答えない）",
    "INTRODUCE_SELF": "facts にある自分の説明だけで、短く自己紹介する",
}


@dataclass
class SpeechResult:
    text: str
    backend_used: str
    latency_ms: float
    memory_note: str | None = None
    gwt_tag: str | None = None
    raw_text: str | None = None
    guard: dict[str, Any] | None = field(default=None)
    # v4.1 Track 2-3: backward-compatible UI metadata attributes
    source: str = ""
    guard_reason: str = ""
    act: str = ""
    model: str = ""

    @property
    def meta(self) -> dict[str, Any]:
        return {
            "source": self.source or self.backend_used,
            "guard_reason": self.guard_reason,
            "latency_ms": round(float(self.latency_ms), 1),
            "act": self.act,
            "model": self.model,
            "backend_used": self.backend_used,
        }


def clean_vlm_text(text: str) -> str:
    text = _THINK_RE.sub("", text or "")
    text = text.replace("<think>", "").replace("</think>", "")
    return text.strip().strip("「」\"").strip()


class LocalVLMAdapter:
    """Translates brain-decided SpeechIntent JSON into Japanese via local VLM or Proto-Translator."""

    def __init__(
        self,
        enabled: bool = True,
        backend: str = "auto",
        ollama_url: str = "http://127.0.0.1:11434",
        openai_url: str = "http://127.0.0.1:8080/v1",
        model: str = "qwen3-vl:8b-instruct",
        timeout_sec: float = 40.0,
        persona_name: str = "Fluctlight",
        intent_extraction: str = "auto",
        probe_on_init: bool = True,
        num_ctx: int = 4096,
        keep_alive: str = "10m",
        spontaneous_max_chars: int = 120,
        spontaneous_max_tokens: int = 200,
        dialogue_max_chars: int = 220,
        dialogue_max_tokens: int = 340,
        temp_strict: float = 0.25,
        temp_conversational: float = 0.65,
    ) -> None:
        self.enabled = enabled
        self.preferred_backend = backend
        self.ollama_url = ollama_url.rstrip("/")
        self.openai_url = openai_url.rstrip("/")
        self.model = model
        self.timeout_sec = timeout_sec
        self.persona_name = persona_name
        self.intent_extraction = intent_extraction
        self.num_ctx = int(num_ctx)        # explicit context: KV cache (and VRAM) stays bounded
        self.keep_alive = keep_alive       # Ollama unloads the model after this idle time
        self.spontaneous_max_chars = int(spontaneous_max_chars)
        self.spontaneous_max_tokens = int(spontaneous_max_tokens)
        self.dialogue_max_chars = int(dialogue_max_chars)
        self.dialogue_max_tokens = int(dialogue_max_tokens)
        self.temp_strict = float(temp_strict)
        self.temp_conversational = float(temp_conversational)

        self._detected_backend: str = "proto_only"
        self._detected_model: str = model
        self._last_probe_ts: float = 0.0
        self._probe_ttl_sec: float = 30.0
        self.available_models: list[str] = []
        if probe_on_init:
            self.probe_backend(force=True)

    # ------------------------------------------------------------------ backend discovery
    def _model_thinks(self, model: str) -> bool:
        """True when Ollama reports the 'thinking' capability for the model (cached; /api/show)."""
        cache = self.__dict__.setdefault("_thinks_cache", {})
        if model not in cache:
            try:
                r = requests.post(f"{self.ollama_url}/api/show", json={"model": model}, timeout=3.0)
                cache[model] = r.status_code == 200 and "thinking" in (r.json().get("capabilities") or [])
            except Exception:
                return False  # unknown for now: do not cache, do not send the field
        return bool(cache[model])

    def probe_backend(self, force: bool = False) -> str:
        now = time.time()
        if not force and (now - self._last_probe_ts) < self._probe_ttl_sec:
            return self._detected_backend
        self._last_probe_ts = now

        if not self.enabled or self.preferred_backend == "proto_only":
            self._detected_backend = "proto_only"
            return self._detected_backend

        if self.preferred_backend in ("auto", "ollama"):
            try:
                r = requests.get(f"{self.ollama_url}/api/tags", timeout=0.8)
                if r.status_code == 200:
                    models = [m.get("name", "") for m in r.json().get("models", [])]
                    self.available_models = models
                    if models:
                        if self.model in models:
                            self._detected_model = self.model
                        else:
                            vl = [m for m in models if "vl" in m.lower() or "vision" in m.lower()]
                            self._detected_model = vl[0] if vl else models[0]
                        self._detected_backend = "ollama"
                        return self._detected_backend
            except Exception:
                pass

        if self.preferred_backend in ("auto", "openai_compat"):
            try:
                r = requests.get(f"{self.openai_url}/models", timeout=0.8)
                if r.status_code == 200:
                    data = r.json().get("data", [])
                    ids = [d.get("id", "") for d in data if d.get("id")]
                    self.available_models = ids
                    self._detected_model = self.model if self.model in ids else (ids[0] if ids else self.model)
                    self._detected_backend = "openai_compat"
                    return self._detected_backend
            except Exception:
                pass

        self._detected_backend = "proto_only"
        return self._detected_backend

    @property
    def backend(self) -> str:
        return self._detected_backend

    def status_text(self) -> str:
        if self._detected_backend == "ollama":
            return f"Ollama: {self._detected_model}"
        if self._detected_backend == "openai_compat":
            return f"Local API: {self._detected_model}"
        return "Proto-Translator（ローカルVLM未接続）"

    def _encode_png_b64(self, img: Image.Image) -> str:
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")

    # ------------------------------------------------------------------ low-level chat
    @staticmethod
    def _format_history_messages(history: list[dict[str, Any]] | None) -> list[dict[str, str]]:
        """Convert up to 8 recent dialogue turns into Ollama/OpenAI chat message dicts."""
        msgs: list[dict[str, str]] = []
        if not history:
            return msgs
        for turn in list(history)[-8:]:
            if not isinstance(turn, dict):
                continue
            role = str(turn.get("role", "")).strip()
            content = str(turn.get("text") or turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                msgs.append({"role": role, "content": content})
        return msgs

    def _chat(
        self,
        system_prompt: str,
        user_prompt: str,
        images_b64: list[str] | None = None,
        json_mode: bool = False,
        timeout: float | None = None,
        max_tokens: int = 200,
        temperature: float = 0.6,
        history: list[dict[str, Any]] | None = None,
    ) -> str | None:
        backend = self.probe_backend(force=False)
        timeout = self.timeout_sec if timeout is None else timeout
        images_b64 = images_b64 or []
        hist_msgs = self._format_history_messages(history)
        try:
            if backend == "ollama":
                ollama_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
                ollama_msgs.extend(hist_msgs)
                ollama_msgs.append(
                    {"role": "user", "content": user_prompt, **({"images": images_b64} if images_b64 else {})}
                )
                payload: dict[str, Any] = {
                    "model": self._detected_model,
                    "stream": False,
                    "messages": ollama_msgs,
                    "options": {
                        "temperature": temperature,
                        "num_predict": max_tokens,
                        "num_ctx": self.num_ctx,
                        "use_mmap": True,
                    },
                    "keep_alive": self.keep_alive,
                }
                if json_mode:
                    payload["format"] = "json"
                if self._model_thinks(self._detected_model):
                    payload["think"] = False  # hybrid-thinking models (qwen3.5): answer directly, no reasoning trace
                r = requests.post(f"{self.ollama_url}/api/chat", json=payload, timeout=timeout)
                r.raise_for_status()
                return str(r.json().get("message", {}).get("content", ""))
            if backend == "openai_compat":
                content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
                for b64 in images_b64:
                    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
                oa_msgs: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
                oa_msgs.extend(hist_msgs)
                oa_msgs.append({"role": "user", "content": content})
                payload = {
                    "model": self._detected_model,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "messages": oa_msgs,
                }
                r = requests.post(f"{self.openai_url}/chat/completions", json=payload, timeout=timeout)
                r.raise_for_status()
                choices = r.json().get("choices", [])
                return str(choices[0]["message"]["content"]) if choices else None
        except Exception:
            self._detected_backend = "proto_only"
        return None

    def preload(self, timeout: float = 180.0) -> float | None:
        """Load the model into VRAM ahead of the first utterance (a cold load from SSD took ~80 s on the
        RTX 3060 Ti machine, longer than the per-utterance timeout). Returns the load time in ms."""
        if self.probe_backend(force=True) != "ollama":
            return None
        t0 = time.perf_counter()
        try:
            r = requests.post(
                f"{self.ollama_url}/api/generate",
                json={
                    "model": self._detected_model,
                    "keep_alive": self.keep_alive,
                    "options": {"num_ctx": self.num_ctx, "use_mmap": True},
                },
                timeout=timeout,
            )
            return (time.perf_counter() - t0) * 1000.0 if r.status_code == 200 else None
        except Exception:
            return None

    @staticmethod
    def runner_ram_mb() -> float:
        """Working set of Ollama's llama-server runner(s) (0 when none is loaded)."""
        from fluctlight_desktop import winproc

        return sum(winproc.working_set_mb(p.pid) for p in winproc.list_processes()
                   if p.name.lower() == "llama-server.exe")

    def unload(self) -> bool:
        """Ask Ollama to drop the model from VRAM/RAM now (used by "おやすみ")."""
        if self._detected_backend != "ollama":
            return False
        try:
            r = requests.post(f"{self.ollama_url}/api/generate",
                              json={"model": self._detected_model, "keep_alive": 0}, timeout=10)
            return r.status_code == 200
        except Exception:
            return False

    # ------------------------------------------------------------------ comprehension
    def extract_intent_json(self, user_text: str) -> dict[str, Any] | None:
        """Ask the VLM for the structured intent JSON (validated later by UserIntentParser)."""
        if self.intent_extraction != "auto" or self.probe_backend(force=False) == "proto_only":
            return None
        raw = self._chat(
            INTENT_JSON_INSTRUCTION,
            f"ユーザー発話: {user_text[:300]}",
            json_mode=True,
            timeout=min(10.0, self.timeout_sec),
            max_tokens=120,
            temperature=0.0,
        )
        if not raw:
            return None
        return _first_json_object(clean_vlm_text(raw))

    # ------------------------------------------------------------------ production
    def _select_temperature(self, act: str, intent: dict[str, Any]) -> float:
        if intent.get("temperature") is not None:
            return float(intent["temperature"])
        if act in STRICT_ACTS:
            return self.temp_strict
        if act in CONVERSATIONAL_ACTS:
            return self.temp_conversational
        return 0.45

    def _select_max_tokens(self, intent: dict[str, Any]) -> int:
        if intent.get("max_tokens") is not None:
            return int(intent["max_tokens"])
        is_dialogue = bool(intent.get("is_dialogue") or intent.get("user_message"))
        return self.dialogue_max_tokens if is_dialogue else self.spontaneous_max_tokens

    def _build_prompts(self, intent: dict[str, Any]) -> tuple[str, str]:
        act = str(intent.get("act", "OFFER_INSIGHT"))
        if act == "ASK_QUESTION" and intent.get("ask_concept"):
            act = "ASK_CONCEPT"
        is_dialogue = bool(intent.get("is_dialogue") or intent.get("user_message"))
        default_chars = self.dialogue_max_chars if is_dialogue else self.spontaneous_max_chars
        max_chars = int(intent.get("max_chars", default_chars))
        length_guide = f"2〜3 文程度（最大 {max_chars} 文字）" if is_dialogue else f"1〜2 文（最大 {max_chars} 文字）"
        plan = intent.get("speech_act_plan") or {}
        system_prompt = (
            f"あなたはユーザーと隣で同じ画面を見ながら過ごす存在『{self.persona_name}』の言語野です。"
            f"何を伝えるか（発話行為）は脳がすでに決めています。"
            f"今回の発話行為『{ACT_DESCRIPTIONS_JA.get(act, act)}』を、"
            f"facts（脳が観測・記憶した事実）だけを根拠に、親しみやすい日本語 {length_guide} で自然に話してください。\n"
            "規則:\n"
            "1. 硬すぎない自然な日本語で、共感・相槌・画面の観察の一言を自然に添える。\n"
            "2. 直前の会話履歴の流れを汲んで、会話がつながるように返答する（ユーザー発話をオウム返しせず新しい観察や応答を述べる）。\n"
            "3. facts にない記憶・数値・操作能力・画面外の事実は絶対に捏造しない。自分をAIやアシスタントと名乗らない。\n"
            "4. forbidden_premises に含まれる未検証の前提には乗らず、肯定・復唱しない。"
            "発話行為を変えない（質問しろと言われていないのに質問しない）。前置きや説明をつけず、発話文だけを出力する。"
        )
        safe_intent: dict[str, Any] = {
            "act": act,
            "act_meaning": ACT_DESCRIPTIONS_JA.get(act, act),
            "facts": intent.get("facts") or [],
            "mood": intent.get("mood_label"),
            "valence": round(float(intent.get("valence", 0.0)), 2),
            "user_message": intent.get("user_message"),
            "user_intent": (intent.get("user_intent") or {}).get("intent"),
        }
        if plan:
            safe_intent["plan"] = {
                "act_type": plan.get("act_type"),
                "allowed_evidence": plan.get("allowed_evidence_spans") or [],
                "gaze_target_label": plan.get("gaze_target_label") or "",
                "forbidden_premises": plan.get("forbidden_premises") or [],
                "required_novel_focus": plan.get("required_novel_focus") or "",
            }
        user_prompt = (
            "SpeechIntent JSON:\n"
            + json.dumps(safe_intent, ensure_ascii=False, indent=1)
            + "\n発話文:"
        )
        return system_prompt, user_prompt

    def _proto_translate(self, intent: dict[str, Any]) -> str:
        """Deterministic template realisation of the brain's act (the brain's own wording)."""
        act = str(intent.get("act", "OFFER_INSIGHT"))
        app = str(intent.get("app_name", "画面"))
        mood = str(intent.get("mood_label", "Calm"))
        belief = str(intent.get("pomdp_belief", "FOCUSED"))
        vfe_z = float(intent.get("vfe_zscore", 0.0))
        fatigue = float(intent.get("fatigue", 0.1))
        curiosity = float(intent.get("curiosity", 0.4))
        patch = int(intent.get("target_patch", 0))
        recall = intent.get("recall_summary")
        ast = intent.get("ast_self_report") or {}
        zoomed = bool(ast.get("fovea_zoomed", False))
        ui = intent.get("user_intent") or {}
        topic = str(ui.get("topic") or "")
        mood_ja = {"Tired": "眠い", "Surprised": "びっくり", "Uneasy": "そわそわ", "Curious": "わくわく",
                   "Happy": "うれしい", "Focused": "集中", "Calm": "おだやか"}.get(mood, mood)
        belief_ja = {"FOCUSED": "集中して作業中", "STUCK": "詰まっていそう", "RELAXED": "くつろぎ中",
                     "AWAY": "離席中"}.get(belief, belief)

        if intent.get("wake_greeting"):
            sleep_h = float(intent.get("sleep_hours", 0.0))
            if sleep_h >= 0.1:
                return f"おはよう、{sleep_h:.1f}時間ぶりだね。眠っている間に記憶と世界モデルを整理しておいたよ。"
            return "おはよう。網膜・世界モデル・Social POMDP が立ち上がったよ。"

        recall_tail = f"（似た記憶:『{str(recall)[:20]}』）" if recall else ""
        if act == "ACK_QUIET":
            return "わかった、しばらく静かに見守るね。"
        if act == "REPORT_MEMORY":
            if recall:
                return f"うん、記憶にあるのは『{str(recall)[:40]}』のことだよ。"
            return "ごめん、それは僕の記憶の中に見つからないんだ。"
        if act == "DECLINE_ACTION":
            return "ごめんね、僕は画面を見て話すことしかできなくて、その操作はできないんだ。君にお願いしたいな。"
        if act == "DECLINE_UNKNOWN":
            return "ごめん、僕には画面の外の情報は見えないから、それは分からないんだ。"
        if act == "INTRODUCE_SELF":
            return "僕は Fluctlight。君の画面を一緒に見ながら、気分と記憶を持って少しずつ学んでいる小さな脳だよ。"
        if act == "REPORT_STATE":
            return f"今の気分は{mood_ja}だよ。疲労は {fatigue:.0%}、好奇心は {curiosity:.0%} くらい。"
        if act == "REPORT_ATTENTION":
            zoom = "（拡大して確認済み）" if zoomed else ""
            return f"今は {app} の区画#{patch}{zoom}を見ているよ。君は{belief_ja}に見えるね。"
        if act == "OFFER_HELP":
            about = f"「{topic}」のこと、" if topic else ""
            return f"{about}一緒に考えよう。{app} のどのあたりで詰まっているか教えてくれたら手伝うよ。"
        if act == "THANK":
            return "ありがとう、そう言ってもらえてうれしいよ！"
        if act == "EMPATHIZE":
            return f"それはつらかったね。無理しないで、少し肩の力を抜こう。{recall_tail}"
        if act == "GREET":
            return f"やあ、声をかけてくれてうれしいよ。今は {app} を一緒に見ているね。"
        if act == "SUGGEST_REST":
            return f"そろそろ少し休もうか。僕の疲労も {fatigue:.0%} くらい。右クリックの『おやすみ』でいつでも眠れるよ。"
        if act == "SMALLTALK":
            about = f"「{topic}」の話、" if topic else "その話、"
            return f"{about}いいね。もっと聞かせて。{recall_tail}"
        if act == "EMPATHIZE_REST":
            return f"作業が続いていて、僕の疲労も {fatigue:.0%} まで溜まってきた。少し休憩しない？"
        if act == "LEARNED_CONCEPT":
            label = str(intent.get("concept_learned") or topic or "その画面")
            return f"なるほど、これは『{label}』の画面なんだね。教えてくれてありがとう、覚えておくよ！"
        if act == "ASK_QUESTION" and intent.get("ask_concept"):
            return f"{app} のこの画面、はじめて見る気がする。何をしているところか教えてくれる？"
        if act == "ASK_QUESTION":
            known = str(intent.get("concept_label") or "")
            if known:
                return f"『{known}』の画面だね。区画#{patch}で予想外の変化があったけど、今どのあたりを進めているところ？"
            return f"{app} の区画#{patch}で予想外の変化が続いているよ。今どのあたりを進めているところ？"
        zoom_note = "拡大して見直したけど、" if zoomed else ""
        if belief == "STUCK" or vfe_z >= 1.5:
            return f"{zoom_note}{app} の区画#{patch}付近で予想外の変化が続いているよ。君は{belief_ja}に見える。"
        return f"{app} の区画#{patch}の動きが気になったよ。今の予測とのずれは z={vfe_z:+.1f}。{recall_tail}"

    def generate(
        self,
        intent: dict[str, Any],
        fovea_image: Image.Image | None = None,
        peripheral_image: Image.Image | None = None,
    ) -> SpeechResult:
        t0 = time.perf_counter()
        backend = self.probe_backend(force=False)
        act = str(intent.get("act", "OFFER_INSIGHT"))
        recall_note = None
        if intent.get("recall_summary"):
            sim = float(intent.get("recall_similarity", 0.0))
            recall_note = f"連想記憶 (sim={sim:.2f}): {str(intent['recall_summary'])[:42]}"
        gwt_tag = f"act={act} | GWT={intent.get('gwt_winner')} | POMDP={intent.get('pomdp_belief')}"

        # Pillar 4 deterministic shortcut: ungrounded memory requests never call the VLM
        plan = intent.get("speech_act_plan") or {}
        if plan.get("abstain_unknown"):
            return SpeechResult(
                text=GroundedProtoRenderer.render(intent, plan=plan, fallback_fn=self._proto_translate),
                backend_used="abstain_shortcut",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                memory_note=recall_note,
                gwt_tag=gwt_tag,
                source="abstain",
                guard_reason="abstain_unknown",
                act=act,
                model="",
            )

        if backend != "proto_only" and not intent.get("wake_greeting"):
            sys_prompt, user_prompt = self._build_prompts(intent)
            images_b64: list[str] = []
            if fovea_image is not None:
                images_b64.append(self._encode_png_b64(fovea_image))
            elif peripheral_image is not None:
                images_b64.append(self._encode_png_b64(peripheral_image))
            max_tokens = self._select_max_tokens(intent)
            temperature = self._select_temperature(act, intent)
            history = intent.get("recent_dialogue")
            raw = self._chat(
                sys_prompt,
                user_prompt,
                images_b64=images_b64,
                max_tokens=max_tokens,
                temperature=temperature,
                history=history,
            )
            text = clean_vlm_text(raw or "")
            if text:
                return SpeechResult(
                    text=text,
                    backend_used=backend,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    memory_note=recall_note,
                    gwt_tag=gwt_tag,
                    raw_text=raw,
                    source=backend,
                    guard_reason="",
                    act=act,
                    model=self._detected_model,
                )

        return SpeechResult(
            text=self._proto_translate(intent),
            backend_used="proto_only",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            memory_note=recall_note,
            gwt_tag=gwt_tag,
            source="proto",
            guard_reason="",
            act=act,
            model="",
        )


def apply_guard(res: SpeechResult, intent: dict[str, Any], guard: Any, vlm: LocalVLMAdapter) -> SpeechResult:
    """Run the SpeechGuard on a VLM sentence; fall back to GroundedProtoRenderer when rejected."""
    if not res.act:
        res.act = str(intent.get("act", ""))
    if guard is None or res.backend_used in ("proto_only", "abstain_shortcut"):
        if not res.source:
            res.source = "abstain" if res.backend_used == "abstain_shortcut" else "proto"
        return res
    verdict = guard.check(res.text, intent)
    res.guard = verdict.as_dict()
    if verdict.ok:
        res.guard_reason = ""
        if not res.source:
            res.source = res.backend_used
        return res
    res.raw_text = res.raw_text or res.text
    res.text = GroundedProtoRenderer.render(
        intent,
        plan=intent.get("speech_act_plan"),
        fallback_fn=vlm._proto_translate,
    )
    res.guard_reason = "; ".join(verdict.violations[:3]) if verdict.violations else "guard_rejected"
    res.source = "guarded"
    res.backend_used = f"{res.backend_used}->guarded"
    return res
