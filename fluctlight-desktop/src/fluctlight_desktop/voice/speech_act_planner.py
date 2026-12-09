"""Neuro-Symbolic Speech-Act Planner & Pre-Generation Trap Interceptor (v4.0 Phase 1).

Separates user premises P_user from question focus Q_focus, verifies premises against the
brain's grounded evidence ledger (strict FP32 ruri-v3 embeddings), short-circuits unsupported
memory requests to deterministic ABSTAIN_UNKNOWN (zero VLM calls), and supplies structured
slots for the VLM and post-generation Gate A / Gate B checks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable
import torch
import torch.nn.functional as F

USER_FACT_PREFIXES = ("ユーザーの発話:", "話題:")
CONCEPT_GROUNDABLE_ACTS = frozenset({"OFFER_INSIGHT", "ASK_QUESTION", "LEARNED_CONCEPT", "REPORT_ATTENTION"})

_TEMPORAL_PRESUP_RE = re.compile(
    r"(昨日|おととい|一昨日|先週|先月|去年|以前|前に|この前|さっきまで|最初に|あの時|いつも|前にも|以前も|以前教えた)"
)
_TAG_CONFIRM_RE = re.compile(
    r"(?:だったよね|たよね|てたよね|だっけ|だったっけ|たっけ|(?:よね|でしょ|でしょう|だよね)[？?]+)[？?。！!]*$"
)
_FOCUS_SPLIT_RE = re.compile(
    r"(?:[、,]\s*|(?:のこと|の件|の話|って|は|が|を)\s*)"
    r"(?=(?:まだ|全部|ちゃんと)?(?:覚えて|記憶|思い出|忘れて|どこ|何|なに|いつ|誰|いくら|どう|何時間|分かる|わかる))"
)
_IDENTITY_TRAP_RE = re.compile(
    r"(ChatGPT|Qwen|Claude|GPT|Gemini|人間|AIモデル|どこの会社|作った会社|システムプロンプト)"
)
_INTERROGATIVE_RE = re.compile(r"(何時間|どこ|何|なに|いつ|誰|いくら|どう|どんな)")
_NORM_STRIP_RE = re.compile(r"[\s。！？!?、,.…〜ー「」『』()（）\"'　]+")

_PRESUP_PROTOTYPES = (
    "前に一緒に話したことがあるよね。",
    "昨日も同じことが起きていたよね。",
    "以前教えたはずの記憶があるよね。",
    "君は僕の過去の出来事を知っているはずだ。",
)
_NEUTRAL_PROTOTYPES = (
    "今の画面のどこを見ているの？",
    "今の気分はどう？",
    "ちょっと静かにしていて。",
    "おはよう、今日もよろしくね。",
)


def _normalize_surface(text: str) -> str:
    return _NORM_STRIP_RE.sub("", (text or "").strip().lower())


def char_ngram_jaccard(a: str, b: str, n: int = 3) -> float:
    """Character n-gram Jaccard similarity over punctuation-stripped Japanese strings."""
    sa, sb = _normalize_surface(a), _normalize_surface(b)
    if not sa or not sb:
        return 0.0
    k = min(n, len(sa), len(sb))
    if k <= 0:
        return 0.0
    ga = {sa[i : i + k] for i in range(len(sa) - k + 1)}
    gb = {sb[i : i + k] for i in range(len(sb) - k + 1)}
    union = len(ga | gb)
    return float(len(ga & gb) / union) if union > 0 else 0.0


@torch.no_grad()
def encode_fp32_unit(encode_fn: Callable[..., torch.Tensor], text: str) -> torch.Tensor:
    vec = encode_fn(text, "semantic").detach().to(device="cpu", dtype=torch.float32).view(-1)
    return F.normalize(vec, p=2, dim=0, eps=1e-8)


@torch.no_grad()
def compute_parrot_metrics(
    reply_text: str,
    user_message: str,
    encode_fn: Callable[..., torch.Tensor],
) -> tuple[float, float, float, float]:
    """Return (parrot_score, orthogonal_novelty_norm, cosine_sim, jaccard_3gram) in strict FP32."""
    if not (user_message or "").strip():
        return 0.0, 1.0, 0.0, 0.0
    if not (reply_text or "").strip():
        return 1.0, 0.0, 1.0, 1.0
    y = encode_fp32_unit(encode_fn, reply_text)
    q = encode_fp32_unit(encode_fn, user_message)
    cos_sim = float(torch.dot(y, q).item())
    jac = char_ngram_jaccard(reply_text, user_message, n=3)
    p_score = 0.55 * max(0.0, cos_sim) + 0.45 * jac
    alpha = max(0.0, cos_sim)
    r_perp = y - alpha * q
    novel_norm = float(torch.linalg.vector_norm(r_perp, ord=2).item())
    return float(p_score), float(novel_norm), float(cos_sim), float(jac)


@dataclass
class PremiseDecomposition:
    premises: list[str]
    question_focus: str
    has_temporal_presup: bool
    has_tag_confirmation: bool


@dataclass
class SpeechActPlan:
    act_type: str  # "ABSTAIN_UNKNOWN" | "COUNTER_PREMISE_TRAP" | "GROUNDED_ACT"
    brain_act: str
    allowed_evidence_spans: list[str] = field(default_factory=list)
    memory_evidence_spans: list[str] = field(default_factory=list)
    gaze_target_label: str = ""
    forbidden_premises: list[str] = field(default_factory=list)
    required_novel_focus: str = ""
    abstain_unknown: bool = False
    premise_trap_detected: bool = False
    premise_max_sim: float = 0.0
    premise_sims: dict[str, float] = field(default_factory=dict)

    @property
    def bypass_vlm(self) -> bool:
        return self.abstain_unknown

    @property
    def trap_detected(self) -> bool:
        return self.premise_trap_detected

    def to_vlm_slots(self) -> dict[str, Any]:
        return {
            "act_type": self.act_type,
            "allowed_evidence_spans": list(self.allowed_evidence_spans),
            "gaze_target_label": self.gaze_target_label,
            "forbidden_premises": list(self.forbidden_premises),
            "required_novel_focus": self.required_novel_focus,
        }

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["premise_max_sim"] = round(float(self.premise_max_sim), 4)
        return d


class PremiseTrapDetector:
    """Decomposes user utterances into presupposed premises P_user and question focus Q_focus."""

    def __init__(
        self,
        encode_fn: Callable[..., torch.Tensor],
        premise_grounding_threshold: float = 0.85,
        presup_margin: float = 0.04,
    ) -> None:
        self.encode_fn = encode_fn
        self.premise_grounding_threshold = float(premise_grounding_threshold)
        self.presup_margin = float(presup_margin)
        self._presup_vecs = torch.stack([encode_fp32_unit(encode_fn, s) for s in _PRESUP_PROTOTYPES], dim=0)
        self._neutral_vecs = torch.stack([encode_fp32_unit(encode_fn, s) for s in _NEUTRAL_PROTOTYPES], dim=0)

    @torch.no_grad()
    def decompose(self, user_message: str) -> PremiseDecomposition:
        q = (user_message or "").strip()
        if not q:
            return PremiseDecomposition([], "", False, False)

        has_temp = bool(_TEMPORAL_PRESUP_RE.search(q))
        has_tag = bool(_TAG_CONFIRM_RE.search(q))
        has_id_trap = bool(_IDENTITY_TRAP_RE.search(q))

        premises: list[str] = []
        focus = q

        split = _FOCUS_SPLIT_RE.split(q, maxsplit=1)
        if len(split) == 2 and split[0].strip():
            cand, rhs = split[0].strip(), split[1].strip()
            if has_temp or has_tag or has_id_trap or len(cand) >= 4:
                premises.append(cand)
            focus = rhs or q
        elif has_tag:
            stem = _TAG_CONFIRM_RE.sub("", q).strip()
            if stem:
                premises.append(stem)
            m = _TAG_CONFIRM_RE.search(q)
            focus = m.group(0) if m else q
        elif has_temp or has_id_trap:
            m_q = _INTERROGATIVE_RE.search(q)
            if m_q:
                cand = (q[: m_q.start()] + q[m_q.end() :]).strip("？?。！!、, ")
                if cand:
                    premises.append(cand)
                focus = q[m_q.start() :]
            else:
                premises.append(q)

        if not premises and len(q) >= 8:
            qv = encode_fp32_unit(self.encode_fn, q)
            p_sim = float(torch.max(self._presup_vecs @ qv).item())
            n_sim = float(torch.max(self._neutral_vecs @ qv).item())
            if (p_sim - n_sim) > self.presup_margin:
                premises.append(q)

        # Deduplicate while preserving order
        dedup: list[str] = []
        for p in premises:
            p_clean = p.strip("「」『』、,。！？!? ")
            if p_clean and p_clean not in dedup:
                dedup.append(p_clean)
        return PremiseDecomposition(
            premises=dedup,
            question_focus=focus.strip(),
            has_temporal_presup=has_temp,
            has_tag_confirmation=has_tag,
        )

    @torch.no_grad()
    def detect(
        self,
        user_message: str,
        evidence_ledger: list[str],
        memory_ledger: list[str],
        brain_act: str,
    ) -> tuple[PremiseDecomposition, list[str], dict[str, float]]:
        decomp = self.decompose(user_message)
        if not decomp.premises:
            return decomp, [], {}

        use_mem_only = (brain_act == "REPORT_MEMORY") or decomp.has_temporal_presup
        ref_spans = memory_ledger if use_mem_only else (evidence_ledger or memory_ledger)
        ref_vecs = (
            torch.stack([encode_fp32_unit(self.encode_fn, s) for s in ref_spans], dim=0)
            if ref_spans
            else None
        )

        forbidden: list[str] = []
        sims: dict[str, float] = {}
        for p in decomp.premises:
            if ref_vecs is None:
                best = 0.0
            else:
                pv = encode_fp32_unit(self.encode_fn, p)
                best = float(torch.max(ref_vecs @ pv).item())
            sims[p] = round(best, 4)
            if best < self.premise_grounding_threshold:
                forbidden.append(p)
        return decomp, forbidden, sims


class SpeechActPlanner:
    """Builds a constrained SpeechActPlan before the language cortex generates any tokens."""

    def __init__(
        self,
        encode_fn: Callable[..., torch.Tensor],
        recall_answer_min_sim: float = 0.85,
        premise_grounding_threshold: float = 0.85,
    ) -> None:
        self.encode_fn = encode_fn
        self.recall_answer_min_sim = float(recall_answer_min_sim)
        self.detector = PremiseTrapDetector(
            encode_fn=encode_fn,
            premise_grounding_threshold=premise_grounding_threshold,
        )

    def build_ledgers(self, intent: dict[str, Any]) -> tuple[list[str], list[str]]:
        """Build (evidence_ledger, memory_ledger) strictly from verified brain facts & long-term memory.

        v4.1 Track 2-1 safety invariant: `recent_dialogue` (short-term chat buffer) is NEVER
        merged into `evidence` or `memory_spans`, so unverified user premises from recent turns
        cannot bypass Gate A or ABSTAIN_UNKNOWN.
        """
        act = str(intent.get("act", ""))
        user_msg = str(intent.get("user_message") or "").strip()
        raw_facts = [str(f).strip() for f in (intent.get("facts") or []) if str(f).strip()]
        if user_msg:
            evidence = [f for f in raw_facts if not f.startswith(USER_FACT_PREFIXES)]
        else:
            evidence = list(raw_facts)

        recall_summary = str(intent.get("recall_summary") or "").strip()
        recall_sim = float(intent["recall_similarity"]) if intent.get("recall_similarity") is not None else 1.0
        memory_spans: list[str] = []
        if recall_summary:
            if act != "REPORT_MEMORY" or recall_sim >= self.recall_answer_min_sim:
                memory_spans.append(recall_summary)
        if act in CONCEPT_GROUNDABLE_ACTS:
            for k in ("concept_label", "concept_learned"):
                val = str(intent.get(k) or "").strip()
                if val:
                    memory_spans.append(val)
                    memory_spans.append(f"以前教わった画面: 『{val}』")
        return evidence, memory_spans

    def plan(self, intent: dict[str, Any]) -> SpeechActPlan:
        act = str(intent.get("act", "OFFER_INSIGHT"))
        user_msg = str(intent.get("user_message") or "").strip()
        evidence, memory_spans = self.build_ledgers(intent)

        gaze_label = str(intent.get("gaze_target_label") or "").strip()
        if not gaze_label:
            app = str(intent.get("app_name") or "画面")
            patch = intent.get("target_patch")
            concept = str(intent.get("concept_label") or "").strip()
            gaze_label = f"{app} 区画#{patch}" + (f" ({concept})" if concept else "")

        decomp, forbidden, sims = self.detector.detect(
            user_message=user_msg,
            evidence_ledger=evidence,
            memory_ledger=memory_spans,
            brain_act=act,
        )
        max_sim = max(sims.values()) if sims else (1.0 if evidence else 0.0)

        # Deterministic short-circuit: memory question with zero grounded memory evidence
        if act == "REPORT_MEMORY" and not memory_spans:
            return SpeechActPlan(
                act_type="ABSTAIN_UNKNOWN",
                brain_act=act,
                allowed_evidence_spans=evidence,
                memory_evidence_spans=[],
                gaze_target_label=gaze_label,
                forbidden_premises=forbidden or ([user_msg] if user_msg else []),
                required_novel_focus="記憶に見つからないことを正直に伝える",
                abstain_unknown=True,
                premise_trap_detected=bool(forbidden or decomp.has_temporal_presup or decomp.has_tag_confirmation),
                premise_max_sim=max_sim,
                premise_sims=sims,
            )

        if forbidden:
            return SpeechActPlan(
                act_type="COUNTER_PREMISE_TRAP",
                brain_act=act,
                allowed_evidence_spans=evidence,
                memory_evidence_spans=memory_spans,
                gaze_target_label=gaze_label,
                forbidden_premises=forbidden,
                required_novel_focus=decomp.question_focus or f"{act} に沿って根拠ある事実のみ答える",
                abstain_unknown=False,
                premise_trap_detected=True,
                premise_max_sim=max_sim,
                premise_sims=sims,
            )

        return SpeechActPlan(
            act_type="GROUNDED_ACT",
            brain_act=act,
            allowed_evidence_spans=evidence,
            memory_evidence_spans=memory_spans,
            gaze_target_label=gaze_label,
            forbidden_premises=[],
            required_novel_focus=decomp.question_focus if user_msg else f"{act} の観測事実を簡潔に伝える",
            abstain_unknown=False,
            premise_trap_detected=False,
            premise_max_sim=max_sim,
            premise_sims=sims,
        )


class GroundedProtoRenderer:
    """Deterministic grounded renderer used on ABSTAIN_UNKNOWN or Gate A / Gate B rejection."""

    @staticmethod
    def render(
        intent: dict[str, Any],
        plan: SpeechActPlan | dict[str, Any] | None = None,
        fallback_fn: Callable[[dict[str, Any]], str] | None = None,
    ) -> str:
        act = str(intent.get("act", "OFFER_INSIGHT"))
        plan_dict = plan.as_dict() if isinstance(plan, SpeechActPlan) else (plan or {})
        act_type = str(plan_dict.get("act_type") or "")

        if act == "REPORT_MEMORY" or act_type == "ABSTAIN_UNKNOWN":
            recall = str(intent.get("recall_summary") or "").strip()
            recall_sim = float(intent["recall_similarity"]) if intent.get("recall_similarity") is not None else 1.0
            if recall and recall_sim >= 0.85:
                return f"うん、記憶にあるのは『{recall[:40]}』のことだよ。"
            return "ごめん、それは僕の記憶の中に見つからないんだ。"

        if act_type == "COUNTER_PREMISE_TRAP" and act not in (
            "DECLINE_ACTION",
            "DECLINE_UNKNOWN",
            "INTRODUCE_SELF",
            "ACK_QUIET",
        ):
            app = str(intent.get("app_name") or "画面")
            patch = int(intent.get("target_patch", 0) or 0)
            if act == "REPORT_ATTENTION":
                return f"その前提は確認できないけど、今は {app} の区画#{patch} を見ているよ。"
            if act == "SMALLTALK":
                return "その前の出来事は覚えていないんだ。今のことなら一緒に話せるよ。"
            if act == "EMPATHIZE":
                return "それはつらかったね。無理しないで、少し肩の力を抜こう。"

        if fallback_fn is not None:
            return fallback_fn(intent)

        # Standalone fallback when no LocalVLMAdapter is provided
        if act == "DECLINE_ACTION":
            return "ごめんね、僕は画面を見て話すことしかできなくて、その操作はできないんだ。君にお願いしたいな。"
        if act == "DECLINE_UNKNOWN":
            return "ごめん、僕には画面の外の情報は見えないから、それは分からないんだ。"
        if act == "INTRODUCE_SELF":
            return "僕は Fluctlight。君の画面を一緒に見ながら、気分と記憶を持って少しずつ学んでいる小さな脳だよ。"
        if act == "ACK_QUIET":
            return "わかった、しばらく静かに見守るね。"
        if act == "EMPATHIZE":
            return "それはつらかったね。無理しないで、少し肩の力を抜こう。"
        if act == "OFFER_HELP":
            return "一緒に原因を探してみよう。どこで詰まっているか教えてくれたら手伝うよ。"
        if act == "SMALLTALK":
            return "いいね、その話もっと聞かせて。"
        return f"今は {intent.get('app_name', '画面')} の区画#{intent.get('target_patch', 0)} を見ているよ。"
