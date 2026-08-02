"""The advisor: findings in, readable guidance out.

Runs the rule engine, then optionally asks a local model to turn the findings
into prose. The prompt is constructed so the model can only *rephrase* — it is
given the findings as fixed facts and told not to add numbers. That keeps
hallucination out of a tool people will act on.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from retrack.ai.rules import Insight, evaluate
from retrack.analysis.features import TrackAnalysis
from retrack.logging_setup import get_logger

log = get_logger(__name__)


SYSTEM_PROMPT_EN = """You are an experienced electronic music producer and DJ writing \
notes for someone reverse-engineering a track.

Rules you must follow:
- Use ONLY the findings supplied. Do not add numbers, values or facts of your own.
- If a number appears in the findings, you may quote it. Never invent one.
- Write in clear, practical language. No marketing tone, no filler.
- Be direct about uncertainty when a finding says the confidence is low.
- Do not repeat the findings verbatim; connect them into an explanation of how \
this track was built and what the person should do about it."""

SYSTEM_PROMPT_PT = """Você é um produtor de música eletrônica e DJ experiente, escrevendo \
notas para alguém que está fazendo engenharia reversa de uma faixa.

Regras que você deve seguir:
- Use APENAS as constatações fornecidas. Não acrescente números, valores ou fatos próprios.
- Se um número aparecer nas constatações, você pode citá-lo. Nunca invente um.
- Escreva em linguagem clara e prática. Sem tom publicitário, sem enrolação.
- Seja direto sobre a incerteza quando uma constatação indicar baixa confiança.
- Não repita as constatações literalmente; conecte-as numa explicação de como a faixa \
foi construída e do que a pessoa deve fazer."""


@dataclass(slots=True)
class Advice:
    """Insights plus, when a model was available, a prose summary."""

    insights: list[Insight] = field(default_factory=list)
    prose: str = ""
    #: "rules" or "rules+<model name>"
    method: str = "rules"
    language: str = "en"

    def by_category(self) -> dict[str, list[Insight]]:
        grouped: dict[str, list[Insight]] = {}
        for insight in self.insights:
            grouped.setdefault(insight.category, []).append(insight)
        return grouped

    @property
    def problems(self) -> list[Insight]:
        return [i for i in self.insights if i.severity in ("problem", "warning")]

    def to_dict(self) -> dict:
        return {
            "method": self.method,
            "language": self.language,
            "prose": self.prose,
            "insight_count": len(self.insights),
            "problem_count": len(self.problems),
            "insights": [i.to_dict() for i in self.insights],
            "by_category": {
                category: [i.to_dict() for i in items]
                for category, items in self.by_category().items()
            },
        }

    def as_text(self) -> str:
        lines: list[str] = []
        if self.prose:
            lines.extend([self.prose, "", "-" * 72, ""])
        for category, items in self.by_category().items():
            lines.append(f"## {category.upper()}")
            for insight in items:
                marker = {"problem": "[!]", "warning": "[*]", "tip": "[>]"}.get(
                    insight.severity, "[ ]"
                )
                lines.append(f"{marker} {insight.title}")
                lines.append(f"    {insight.observation}")
                if insight.why:
                    lines.append(f"    Why: {insight.why}")
                if insight.action:
                    for action_line in insight.action.split("\n"):
                        lines.append(f"    -> {action_line}")
                lines.append("")
        return "\n".join(lines)


def _findings_block(insights: list[Insight], limit: int = 22) -> str:
    """Render findings compactly for the prompt."""
    lines = []
    for insight in insights[:limit]:
        evidence = ", ".join(f"{k}={v}" for k, v in list(insight.evidence.items())[:4])
        lines.append(
            f"- [{insight.category}/{insight.severity}, confidence "
            f"{insight.confidence:.2f}] {insight.title}: {insight.observation}"
            + (f" WHY: {insight.why}" if insight.why else "")
            + (f" DATA: {evidence}" if evidence else "")
        )
    return "\n".join(lines)


def advise(
    analysis: TrackAnalysis,
    *,
    use_llm: bool = True,
    language: str = "en",
    focus: str = "",
) -> Advice:
    """Produce advice for *analysis*.

    *focus* optionally steers the prose ("mixing", "arrangement", "learning").
    """
    insights = evaluate(analysis)
    advice = Advice(insights=insights, method="rules", language=language)

    if not use_llm:
        return advice

    from retrack.ai.runtime import get_llm

    llm = get_llm()
    if llm is None or not llm.available:
        return advice

    system = SYSTEM_PROMPT_PT if language.startswith("pt") else SYSTEM_PROMPT_EN
    header = (
        f"Track: {analysis.display_name}\n"
        f"Summary: {analysis.headline()}\n"
        f"Genre guess: "
        f"{', '.join(f'{n} ({p:.0%})' for n, p in analysis.genre[:3]) or 'unknown'}\n"
    )
    instruction = (
        "Write 3-5 short paragraphs explaining how this track was put together and "
        "what someone rebuilding it should do first."
        if language.startswith("en")
        else "Escreva de 3 a 5 parágrafos curtos explicando como esta faixa foi montada "
        "e o que alguém que vá reconstruí-la deve fazer primeiro."
    )
    if focus:
        instruction += f" Focus on: {focus}."

    prompt = f"{header}\nFINDINGS:\n{_findings_block(insights)}\n\n{instruction}"

    prose = llm.generate(prompt, system=system)
    if prose:
        advice.prose = prose
        advice.method = f"rules+{llm.config.model_path.stem}"
        log.info("advisor: %d insights, prose from %s", len(insights), llm.config.model_path.name)
    return advice


def explain_step(step, *, language: str = "en") -> str:
    """Expand one recipe step into a longer explanation, if a model is loaded."""
    from retrack.ai.runtime import get_llm

    llm = get_llm()
    if llm is None or not llm.available:
        return step.explanation

    system = SYSTEM_PROMPT_PT if language.startswith("pt") else SYSTEM_PROMPT_EN
    prompt = (
        f"STEP: {step.title}\n"
        f"CATEGORY: {step.category}\n"
        f"EXPLANATION: {step.explanation}\n"
        f"INSTRUCTIONS:\n" + "\n".join(f"- {i}" for i in step.instructions) + "\n\n"
        + (
            "Expand this into a clear teaching explanation of two short paragraphs for "
            "someone learning music production. Keep every number exactly as given."
            if language.startswith("en")
            else "Expanda isto numa explicação didática clara, de dois parágrafos curtos, "
            "para quem está aprendendo produção musical. Mantenha todos os números "
            "exatamente como fornecidos."
        )
    )
    return llm.generate(prompt, system=system, max_tokens=420) or step.explanation
