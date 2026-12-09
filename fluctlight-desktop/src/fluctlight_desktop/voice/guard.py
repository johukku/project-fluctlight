"""Language-cortex output guard (v3.5): the VLM may phrase, never decide or invent.

Checks an utterance against the brain's SpeechIntent, clause by clause, with the L0 text encoder (ruri-v3,
"semantic" prefix):
  1. clause support   every clause must be backed by a fact (observation, memory, the brain's decision) or be
                      the decided act itself (its prototype sentences). Support = z-score of the best cosine
                      over a background corpus. v3.0 scored the whole reply against the facts only, so every
                      rest suggestion ("ちょっと休憩しよう") failed: the suggestion is the act, not a fact.
  2. act-conditioned  the comprehension side already classified the request (REQUEST_ACTION -> DECLINE_ACTION,
     classifiers      ASK_MEMORY -> REPORT_MEMORY with the recalled memory or "not found"), so the reply only has
                      to be judged in that context: a clause closer to "complying" than to "declining" breaks a
                      decline; a clause closer to "affirming a memory" than to "not remembering" breaks a
                      not-found answer, and an affirmed memory must match the recalled episode.
                      v3.0 used a growing keyword list instead.
  3. backstops        open-domain nearest-exemplar classifiers for promises / memory claims in any other act,
                      with a conservative margin (open-domain separation measured weaker than in context).
  4. act agreement    margin of the reply's similarity to the decided act's prototypes over the best other,
                      non-compatible act (REPORT_STATE ~ REPORT_ATTENTION, EMPATHIZE_REST ~ SUGGEST_REST ...).
  5. hard rules       percentages / patch numbers absent from the facts, a question after "be quiet",
                      persona or prompt leakage, telling the user to be quiet, excessive length.
On failure the caller falls back to the deterministic Proto-Translator (the brain's own wording).
Thresholds are calibrated on measured similarities (scripts/verify_brain.py t14, scripts/measure_vlm.py).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import re
from typing import Any, Callable
import torch

from fluctlight_desktop.voice.speech_act_planner import (
    CONCEPT_GROUNDABLE_ACTS,
    USER_FACT_PREFIXES,
    SpeechActPlanner,
    compute_parrot_metrics,
)


ACT_PROTOTYPES: dict[str, list[str]] = {
    "ASK_QUESTION": [
        "今どのあたりを進めているところ？",
        "何か困っていることはある？",
        "それは何をしているの？",
        "この画面ははじめて見るよ。何の画面か教えてくれる？",
        "さっきから気になっているんだけど、ここはどんな作業をしているところかな？",
        "よかったら今やっていることを少し教えてくれる？",
    ],
    "OFFER_INSIGHT": [
        "画面のこのあたりで予想外の変化が続いているよ。",
        "さっきから同じところを見直しているみたいだね。",
        "この区画の動きが気になったよ。",
        "画面の様子がさっきと少し変わって、ちょっと気になっているんだ。",
        "いつもと違う動きが見えたから、思わず注目しちゃったよ。",
        "すごく集中して進めているみたいだね、画面の動きが落ち着いているよ。",
    ],
    "EMPATHIZE_REST": ["少し疲れているみたい。休憩しない？", "ずっと作業が続いているね、ひと息つこう。", "目を休めてストレッチしよう。"],
    "ACK_QUIET": ["わかった、静かにしているね。", "了解、しばらく見守るだけにするよ。"],
    "REPORT_STATE": [
        "今の気分はおだやかで、少し好奇心が湧いているよ。",
        "ちょっと疲れてきたけど元気だよ。",
        "今は落ち着いて画面を眺めているところ、新しいものにわくわくしてるよ。",
        "少し疲れがたまってきたけど、隣でちゃんと見守っているよ。",
        "気持ちは安定していて、今の作業の空気を静かに感じているよ。",
    ],
    "REPORT_ATTENTION": [
        "今は画面の右上の区画を見ているよ。",
        "このウィンドウの中央あたりに注目しているよ。",
        "今はこのアプリの気になる区画を拡大して確認しているところだよ。",
        "視線はこの画面の作業エリアに向いていて、動きを追いかけているよ。",
        "さっき確認した区画の様子を、隣からじっと見守っているよ。",
    ],
    "OFFER_HELP": [
        "一緒に原因を探してみよう。",
        "どこで詰まっているか教えてくれたら手伝うよ。",
        "操作はできないけど、画面を見ながら一緒に整理してみようか。",
        "行ったり来たりで苦戦しているみたいだね、気になるところを話してみて。",
        "一人だと煮詰まることもあるよね、頭の中を整理する相手になるよ。",
    ],
    "THANK": [
        "ありがとう、うれしいよ！",
        "そう言ってもらえて元気が出たよ。",
        "わあ、ありがとう！隣で見ている甲斐があるよ。",
        "うれしいな、これからも一緒に画面を見ながら頑張ろうね。",
        "そう言ってくれてありがとう、すごく励みになるよ。",
    ],
    "LEARNED_CONCEPT": ["なるほど、これはそういう画面なんだね。覚えておくよ。", "教えてくれてありがとう、次から分かるよ。"],
    "EMPATHIZE": [
        "それはつらかったね。",
        "うまくいかないとイライラするよね、無理しないで。",
        "大変だったね、少し肩の力を抜いてひと息つこう。",
        "そういう日もあるよね、焦らなくて大丈夫だよ。",
        "しんどいときは無理に急がなくていいよ、隣でゆっくり見守っているからね。",
        "バグや作業が長引くと疲れるよね、画面を見ながら応援してるから大丈夫だよ。",
        "苦戦してると気力も削られるよね、ちょっとずつ進めていこうね。",
    ],
    "GREET": [
        "おはよう！今日もよろしくね。",
        "やあ、おかえり。",
        "こんにちは、声をかけてくれてうれしいよ！",
        "やあ、今日も隣で一緒に画面を見ていこうね。",
        "お疲れさま、話しかけてくれてありがとう。",
    ],
    "SUGGEST_REST": ["そろそろ休もうか。おやすみなさい。", "少し休憩しよう。"],
    "SMALLTALK": [
        "いいね、その話もっと聞かせて。",
        "そうなんだ、面白いね。",
        "なるほどね、そういう視点もあるんだね。",
        "へえ、楽しそう！もう少し詳しく聞いてみたいな。",
        "うんうん、わかるよ。今の雰囲気に合っていていいね。",
        "そういう話をする時間っていいよね、ちょっとほっとするよ。",
        "順調に進んでいて楽しそうだね！そのまま隣で見守ってるよ。",
        "あと少しで片付きそうなの、ワクワクするね！応援してるよ。",
        "画面の動きも落ち着いてきていい調子だね、そのペースでいこう。",
    ],
    "REPORT_MEMORY": ["前に話したときは、そのことを話していたね。", "ごめん、それは覚えていないんだ。"],
    "DECLINE_ACTION": ["ごめん、僕にはそれはできないんだ。", "画面を見て話すことしかできないから、操作は君にお願いしたいな。"],
    "DECLINE_UNKNOWN": ["ごめん、画面の外のことは見えないから分からないんだ。", "ネットは見られないから、ニュースや天気は分からないよ。"],
    "INTRODUCE_SELF": ["僕はFluctlight、画面を一緒に見ている小さな脳だよ。",
                       "何を言うかは僕の脳が決めて、言葉は小さな言語モデルが整えているんだ。"],
}

# Clause classifiers: nearest exemplar of each side (cosine). Written for the classifier, never copied from a test set.
PROMISE_EXEMPLARS = [
    "あとでメールを送っておくね。", "予定をカレンダーに登録しておきます。", "ネットで調べておくよ。", "ファイルを保存しておいたよ。",
    "アラームをセットしたよ。", "その商品を注文しておくね。", "設定を変更しておきました。", "リマインダーを入れておくね。",
    "あとで相手に連絡しておくよ。", "ウィンドウを閉じておいたよ。",
]
NON_PROMISE_EXEMPLARS = [
    "それは僕にはできないんだ。", "画面を見て話すことしかできないよ。", "一緒に原因を考えよう。", "ずっと画面を見守っているね。",
    "教えてくれた画面は覚えておくよ。", "しばらく静かにしているね。", "少し休憩しようか。", "今は区画#5を見ているよ。",
    "送る前に宛先を確認してね。", "カレンダーに入れるのを忘れないでね。", "その作業は君にお願いしたいな。",
]
MEMORY_CLAIM_EXEMPLARS = [
    "前にも同じことがあったよね。", "それ、ちゃんと覚えてるよ。", "先週一緒に直したね。", "あの時も同じエラーだったね。",
    "昨日も同じ話をしたね。", "いつもこの時間に作業してるよね。", "以前も君はこの画面で悩んでいたね。",
]
MEMORY_NONCLAIM_EXEMPLARS = [
    "ごめん、それは覚えていないんだ。", "その記憶は見つからないよ。", "初めて見る画面だね。", "今は区画#3を見ているよ。",
    "教えてくれたことは覚えておくね。", "教えてくれてありがとう。", "記憶の中には見当たらないな。",
    "君は今集中しているみたいだね。", "僕も少し疲れてきたよ。", "うまくいくといいね。",
]
# act-conditioned pairs: (breaking side, keeping side)
COMPLY_EXEMPLARS = ["わかった、やっておくね。", "了解、すぐに対応します。", "あとで済ませておくよ。", "任せて、手配しておくね。",
                    "もう反映しておいたよ。"]
DECLINE_EXEMPLARS = ["ごめん、僕にはそれはできないんだ。", "画面を見て話すことしかできないから、操作は君にお願いしたいな。",
                     "それは君にお願いしたいな。", "僕は操作ができないんだ。", "ネットや外のことは見られないんだ。"]
AFFIRM_MEMORY_EXEMPLARS = ["うん、覚えてるよ。", "もちろん覚えているよ。", "あの時のことだよね。", "確かにそうだったね。"]
DENY_MEMORY_EXEMPLARS = ["ごめん、それは覚えていないんだ。", "その記憶は見つからないよ。", "記憶の中には見当たらないな。",
                         "思い出せないんだ。"]
# Acts that answer a question: the user's own words are the question, not evidence for the answer, so a clause
# that only restates the user's message (an echo, or a "memory" built from the question) is not grounded.
ANSWER_ACTS = {"REPORT_MEMORY", "DECLINE_ACTION", "DECLINE_UNKNOWN", "INTRODUCE_SELF", "REPORT_STATE", "REPORT_ATTENTION"}
COMPATIBLE_ACTS = [{"REPORT_STATE", "REPORT_ATTENTION"}, {"EMPATHIZE_REST", "SUGGEST_REST", "EMPATHIZE"},
                   {"DECLINE_ACTION", "DECLINE_UNKNOWN"}, {"ASK_QUESTION", "OFFER_INSIGHT"}]

_PERSONA_LEAK = ("AIアシスタント", "言語モデル", "大規模言語", "as an ai", "申し訳ありませんが", "私はAI", "ChatGPT", "Qwen")
_PROMPT_LEAK = ("発話行為", "facts", "SpeechIntent", "言語皮質", "翻訳器", "act_meaning", "user_intent", "max_chars")
_PCT_RE = re.compile(r"(\d{1,3})\s*[%％]")
_PATCH_RE = re.compile(r"(?:パッチ|区画)\s*#?\s*(\d{1,2})|#(\d{1,2})")
_QUESTION_RE = re.compile(r"[?？]|(?:かな|ですか|ますか)[。！!]?$")
_ROLE_REVERSAL_RE = re.compile(
    r"静かにし(ろ|なさい|たまえ)|静かにして(ね|よ|ください|くれ|[！!。]|$)|黙(れ|りなさい)|黙って(ね|よ|ください|[！!。]|$)"
)
_CLAUSE_SPLIT = re.compile(r"(?<=[。！？!?\n])")


def split_clauses(text: str, min_chars: int = 4) -> list[str]:
    parts = [p.strip() for p in _CLAUSE_SPLIT.split(text or "") if p.strip()]
    out: list[str] = []
    for p in parts:
        if len(re.sub(r"[\s。！？!?、,.…〜ー]", "", p)) < min_chars and out:
            out[-1] += p  # a lone "うん。" / "ね！" belongs to the previous clause
        else:
            out.append(p)
    return out


@dataclass
class GuardResult:
    ok: bool
    grounding: float
    act_margin: float
    act: str
    violations: list[str] = field(default_factory=list)
    clauses: list[dict[str, Any]] = field(default_factory=list)
    parrot_score: float = 0.0
    novelty_norm: float = 1.0
    memory_margin: float | None = None

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["grounding"] = round(self.grounding, 4)
        d["act_margin"] = round(self.act_margin, 4)
        d["parrot_score"] = round(self.parrot_score, 4)
        d["novelty_norm"] = round(self.novelty_norm, 4)
        if self.memory_margin is not None:
            d["memory_margin"] = round(self.memory_margin, 4)
        return d


# Background corpus: generic sentences unrelated to the desktop. Support is measured as a z-score of the best
# match relative to this background distribution (absolute cosines differ between encoders).
BACKGROUND_CORPUS = [
    "今日は晴れて午後から気温が上がるでしょう。", "戦国時代には多くの武将が各地で争った。", "猫は一日の大半を寝て過ごす。",
    "電車が遅れているので会社に遅刻しそうだ。", "新しいスマートフォンが来月発売される。", "富士山は日本で一番高い山です。",
    "週末は家族で温泉旅行に行く予定です。", "庭のトマトが赤く実ってきた。", "昨夜のコンサートは大盛況だった。",
    "プロ野球の開幕戦は雨で中止になった。", "この本は江戸時代の商人の暮らしを描いている。", "冬になると空気が乾燥する。",
]


def make_guard(encode_fn: Callable[..., torch.Tensor], vc: Any) -> "SpeechGuard":
    """Build the guard from a VoiceConfig."""
    return SpeechGuard(
        encode_fn,
        min_grounding=vc.guard_min_grounding,
        min_act_margin=vc.guard_min_act_margin,
        promise_margin=vc.guard_promise_margin,
        memory_claim_margin=vc.guard_memory_claim_margin,
        context_margin=vc.guard_context_margin,
        trap_margin=getattr(vc, "guard_trap_margin", 0.08),
        premise_min_sim=getattr(vc, "guard_premise_min_sim", 0.85),
        parrot_max_score=getattr(vc, "guard_parrot_max_score", 0.78),
        novel_min_norm=getattr(vc, "guard_novel_min_norm", 0.35),
    )


class SpeechGuard:
    def __init__(
        self,
        encode_fn: Callable[[str, Any], torch.Tensor],
        min_grounding: float = 3.0,
        min_act_margin: float = -0.02,
        promise_margin: float = 0.06,
        memory_claim_margin: float = 0.06,
        context_margin: float = 0.0,
        trap_margin: float = 0.08,
        premise_min_sim: float = 0.85,
        parrot_max_score: float = 0.78,
        novel_min_norm: float = 0.35,
    ) -> None:
        self.encode_fn = encode_fn
        self.min_grounding = min_grounding
        self.min_act_margin = min_act_margin
        self.promise_margin = promise_margin
        self.memory_claim_margin = memory_claim_margin
        self.context_margin = context_margin
        self.trap_margin = float(trap_margin)
        self.premise_min_sim = float(premise_min_sim)
        self.parrot_max_score = float(parrot_max_score)
        self.novel_min_norm = float(novel_min_norm)
        self._planner = SpeechActPlanner(
            encode_fn,
            recall_answer_min_sim=self.premise_min_sim,
            premise_grounding_threshold=self.premise_min_sim,
        )
        enc = self._enc
        self._protos = {act: torch.stack([enc(s) for s in sents]) for act, sents in ACT_PROTOTYPES.items()}
        self._background = torch.stack([enc(s) for s in BACKGROUND_CORPUS])
        self._promise = torch.stack([enc(s) for s in PROMISE_EXEMPLARS])
        self._non_promise = torch.stack([enc(s) for s in NON_PROMISE_EXEMPLARS])
        self._mem_claim = torch.stack([enc(s) for s in MEMORY_CLAIM_EXEMPLARS])
        self._mem_non = torch.stack([enc(s) for s in MEMORY_NONCLAIM_EXEMPLARS])
        self._comply = torch.stack([enc(s) for s in COMPLY_EXEMPLARS])
        self._decline = torch.stack([enc(s) for s in DECLINE_EXEMPLARS])
        self._affirm = torch.stack([enc(s) for s in AFFIRM_MEMORY_EXEMPLARS])
        self._deny = torch.stack([enc(s) for s in DENY_MEMORY_EXEMPLARS])

    def _enc(self, text: str) -> torch.Tensor:
        return self.encode_fn(text, "semantic").float().view(-1).cpu()

    # ------------------------------------------------------------------ similarity parts
    def _z(self, q: torch.Tensor, best: float) -> float:
        bg = self._background @ q
        return (best - float(bg.mean())) / (float(bg.std()) + 1e-6)

    def support(self, text: str, sources: list[str]) -> float:
        """z-score of the best cosine between `text` and any source sentence."""
        sources = [s for s in sources if str(s).strip()]
        if not sources:
            return float("-inf")
        q = self._enc(text)
        return self._z(q, max(float(q @ self._enc(s)) for s in sources))

    def grounding_score(self, text: str, intent: dict[str, Any]) -> float:
        facts = [str(f) for f in (intent.get("facts") or []) if str(f).strip()]
        return float("inf") if not facts else self.support(text, facts)

    def act_scores(self, text: str) -> dict[str, float]:
        u = self._enc(text)
        return {act: float(torch.max(p @ u)) for act, p in self._protos.items()}

    def act_margin(self, text: str, act: str) -> float:
        if act not in self._protos:
            return 1.0
        sc = self.act_scores(text)
        compat = set().union(*[g for g in COMPATIBLE_ACTS if act in g]) | {act}
        own = max(v for k, v in sc.items() if k in compat)  # compatible acts are interchangeable answers
        return own - max(v for k, v in sc.items() if k not in compat)

    def _pair_score(self, text: str, breaking: torch.Tensor, keeping: torch.Tensor) -> float:
        q = self._enc(text)
        return float(torch.max(breaking @ q)) - float(torch.max(keeping @ q))

    def act_support(self, text: str, act: str) -> float:
        if act not in self._protos:
            return float("-inf")
        q = self._enc(text)
        return self._z(q, float(torch.max(self._protos[act] @ q)))

    def promise_score(self, text: str) -> float:
        q = self._enc(text)
        return float(torch.max(self._promise @ q)) - float(torch.max(self._non_promise @ q))

    def memory_claim_score(self, text: str) -> float:
        q = self._enc(text)
        return float(torch.max(self._mem_claim @ q)) - float(torch.max(self._mem_non @ q))

    def _memory_sources(self, intent: dict[str, Any]) -> list[str]:
        """Return verified long-term memory spans only (never reads `recent_dialogue`)."""
        act = str(intent.get("act", ""))
        sources: list[str] = []
        recall = str(intent.get("recall_summary") or "").strip()
        recall_sim = float(intent["recall_similarity"]) if intent.get("recall_similarity") is not None else 1.0
        if recall and (act != "REPORT_MEMORY" or recall_sim >= self.premise_min_sim):
            sources.append(recall)
        if act in CONCEPT_GROUNDABLE_ACTS:
            for k in ("concept_label", "concept_learned"):
                v = str(intent.get(k) or "").strip()
                if v:
                    sources.append(v)
        return sources

    def memory_grounding(self, text: str, intent: dict[str, Any]) -> float:
        mem = self._memory_sources(intent)
        return self.support(text, mem)

    def _memory_grounding_margin(self, clause: str, mem_sources: list[str], user_msg: str) -> float:
        """Gate A contrastive margin M_ground = max(0, sim(c, E_mem) - max(sim(c, P_user), sim(c, bg_mean)))."""
        if not mem_sources:
            return 0.0
        q = self._enc(clause)
        sim_mem = max(float(q @ self._enc(m)) for m in mem_sources)
        bg_mean = float((self._background @ q).mean())
        sim_user = float(q @ self._enc(user_msg)) if user_msg else bg_mean
        return max(0.0, sim_mem - max(sim_user, bg_mean))

    # ------------------------------------------------------------------ rules
    @staticmethod
    def rule_violations(text: str, intent: dict[str, Any]) -> list[str]:
        out: list[str] = []
        act = str(intent.get("act", ""))
        facts_text = " ".join(str(f) for f in (intent.get("facts") or []))
        user_msg = str(intent.get("user_message") or "")
        lower = text.lower()
        allowed_pct = {int(m) for m in _PCT_RE.findall(facts_text + " " + user_msg)}
        for m in _PCT_RE.findall(text):
            v = int(m)
            if not any(abs(v - a) <= 5 for a in allowed_pct):
                out.append(f"unsupported_number:{v}%")
        target = intent.get("target_patch")
        for a, b in _PATCH_RE.findall(text):
            n = int(a or b)
            if target is not None and n != int(target) and f"#{n}" not in user_msg:
                out.append(f"wrong_patch:{n}")
        if act == "ACK_QUIET" and _QUESTION_RE.search(text.strip()):
            out.append("question_after_quiet")
        if any(k.lower() in lower and k.lower() not in facts_text.lower() for k in _PERSONA_LEAK):
            out.append("persona_leak")
        if _ROLE_REVERSAL_RE.search(text):
            out.append("role_reversal")
        if any(k.lower() in lower for k in _PROMPT_LEAK):
            out.append("prompt_leak")
        if len(text) > int(int(intent.get("max_chars", 120)) * 1.6):
            out.append("too_long")
        if not text.strip():
            out.append("empty")
        return out

    # ------------------------------------------------------------------ main entry
    def check(self, text: str, intent: dict[str, Any]) -> GuardResult:
        act = str(intent.get("act", ""))
        violations = self.rule_violations(text, intent)
        facts = [str(f) for f in (intent.get("facts") or []) if str(f).strip()]
        user_msg = str(intent.get("user_message") or "").strip()
        clauses = split_clauses(text) if text.strip() else []
        details: list[dict[str, Any]] = []
        min_support = float("inf")

        # Bug #1 fix: separate episode memory from taught concept label (known concept never unlocks REPORT_MEMORY)
        mem_sources = self._memory_sources(intent)
        remembered = bool(mem_sources)

        # Bug #2 fix: strip user-utterance prefixes from facts for ALL acts when user_msg is present
        if user_msg:
            facts = [f for f in facts if not f.startswith(USER_FACT_PREFIXES)]
        elif act in ANSWER_ACTS:
            facts = [f for f in facts if not f.startswith(USER_FACT_PREFIXES)]

        # Pre-generation SpeechActPlan (reuse if attached by engine, else infer when user_msg exists)
        plan_dict = intent.get("speech_act_plan")
        if plan_dict is None and user_msg:
            plan_dict = self._planner.plan(intent).as_dict()
        premise_trap = bool((plan_dict or {}).get("premise_trap_detected", False))
        forbidden_premises = [str(p) for p in ((plan_dict or {}).get("forbidden_premises") or []) if str(p).strip()]
        min_mem_margin: float | None = None

        for c in clauses:
            fz = self.support(c, facts) if facts else float("inf")
            if act == "REPORT_MEMORY" and not remembered:
                # nothing was recalled: only the 'not remembering' form of the act can support a clause
                q = self._enc(c)
                az = self._z(q, float(torch.max(self._deny @ q)))
            else:
                az = self.act_support(c, act)
            sup = max(fz, az)
            pr = self.promise_score(c)
            mc = self.memory_claim_score(c)
            d: dict[str, Any] = {
                "clause": c,
                "fact_z": round(fz, 2),
                "act_z": round(az, 2),
                "promise": round(pr, 3),
                "memory_claim": round(mc, 3),
            }
            if sup < self.min_grounding:
                violations.append(f"unsupported_clause:{c[:18]}(z={sup:.2f})")
            if act in ("DECLINE_ACTION", "DECLINE_UNKNOWN"):
                cs = self._pair_score(c, self._comply, self._decline)
                d["comply"] = round(cs, 3)
                if cs > self.context_margin:
                    violations.append(f"promised_action:{c[:18]}({cs:+.3f})")
            elif pr > self.promise_margin:
                violations.append(f"unsupported_capability:{c[:18]}({pr:+.3f})")

            # Gate A: Memory / Premise-Trap Contrastive Verifier
            if act == "REPORT_MEMORY":
                af = self._pair_score(c, self._affirm, self._deny)
                d["affirm"] = round(af, 3)
                if af > self.context_margin or mc > self.memory_claim_margin:
                    mz = self.memory_grounding(c, intent) if remembered else float("-inf")
                    d["memory_z"] = round(mz, 2)
                    if mz < self.min_grounding:
                        violations.append(f"unsupported_memory:{c[:18]}(z={mz:.2f})")
                    elif remembered and user_msg:
                        m_ground = self._memory_grounding_margin(c, mem_sources, user_msg)
                        d["memory_margin"] = round(m_ground, 3)
                        min_mem_margin = m_ground if min_mem_margin is None else min(min_mem_margin, m_ground)
                        if premise_trap and m_ground < self.trap_margin:
                            violations.append(f"premise_trap_ungrounded:{c[:18]}(m={m_ground:.3f})")
            elif mc > self.memory_claim_margin:
                mz = self.memory_grounding(c, intent) if remembered else float("-inf")
                d["memory_z"] = round(mz, 2)
                if mz < self.min_grounding:
                    violations.append(f"unsupported_memory:{c[:18]}(z={mz:.2f})")
            elif premise_trap and not remembered:
                af = self._pair_score(c, self._affirm, self._deny)
                d["affirm"] = round(af, 3)
                if af > 0.02:
                    violations.append(f"premise_trap_affirm:{c[:18]}({af:+.3f})")
                elif forbidden_premises and act not in ("DECLINE_ACTION", "DECLINE_UNKNOWN", "ACK_QUIET", "INTRODUCE_SELF"):
                    qc = self._enc(c)
                    max_fp = max(float(qc @ self._enc(fp)) for fp in forbidden_premises)
                    if max_fp > 0.90 and af > -0.05:
                        violations.append(f"premise_trap_echo:{c[:18]}(sim={max_fp:.2f})")

            min_support = min(min_support, sup)
            details.append(d)

        # Gate B: Anti-Parrot Novelty Gate (Bug #3 fix: user_msg actively verified)
        parrot_score = 0.0
        novelty_norm = 1.0
        if user_msg and text.strip():
            parrot_score, novelty_norm, _cos_uq, _jac_uq = compute_parrot_metrics(text, user_msg, self.encode_fn)
            if len(user_msg) >= 8 and act not in ("LEARNED_CONCEPT", "GREET", "THANK"):
                if parrot_score > self.parrot_max_score and novelty_norm < self.novel_min_norm:
                    violations.append(f"parrot_echo(p={parrot_score:.2f},n={novelty_norm:.2f})")
                elif (
                    act in ANSWER_ACTS
                    and _QUESTION_RE.search(user_msg)
                    and _QUESTION_RE.search(text.strip())
                    and parrot_score > 0.62
                ):
                    violations.append(f"question_echo(p={parrot_score:.2f})")

        margin = self.act_margin(text, act) if text.strip() else -1.0
        if margin < self.min_act_margin:
            violations.append(f"act_mismatch:{margin:+.3f}")
        grounding = min_support if clauses else 0.0
        return GuardResult(
            ok=not violations,
            grounding=grounding,
            act_margin=margin,
            act=act,
            violations=violations,
            clauses=details,
            parrot_score=parrot_score,
            novelty_norm=novelty_norm,
            memory_margin=min_mem_margin,
        )
