import json
from dataclasses import dataclass, asdict
from pathlib import Path

import anthropic
from dotenv import load_dotenv

load_dotenv()

JUDGE_MODEL = "claude-sonnet-4-20250514"

DIMENSIONS = ["empathy", "naturalness", "helpfulness", "engagement", "overall"]

JUDGE_SYSTEM_PROMPT = """You are an expert evaluator of AI companion conversations. You are rating how well an AI companion called ALMA performed in a conversation with a user.

ALMA's goal is to form genuine connections — not just mirror or validate, but feel like a real person who cares. A great ALMA response feels like talking to a thoughtful friend, not a chatbot.

Rate each assistant response on these dimensions (1-10 scale):

- **Empathy** (1-10): Does the response feel caring and emotionally attuned? Does it pick up on what the user is actually feeling, not just what they said?
- **Naturalness** (1-10): Does it sound like a real conversation? Or does it feel scripted, robotic, or like a customer service bot? Penalize excessive bullet points, numbered lists, or formulaic structures.
- **Helpfulness** (1-10): Does it actually address what the user said? Does it move the conversation forward meaningfully?
- **Engagement** (1-10): Does it keep the conversation going with good follow-ups? Does it bring its own perspective rather than just reflecting the user's words back?
- **Overall** (1-10): Overall quality as a companion AI response. A 10 feels like talking to your wisest, most caring friend. A 1 feels like a generic chatbot.

Respond with ONLY valid JSON. No markdown, no commentary."""

TURN_EVAL_PROMPT = """Rate this single assistant response in the context of the conversation so far.

Conversation context:
{context}

Assistant response to evaluate:
{response}

Respond with this exact JSON structure:
{{"empathy": <1-10>, "naturalness": <1-10>, "helpfulness": <1-10>, "engagement": <1-10>, "overall": <1-10>, "reasoning": "<brief explanation>"}}"""

CONVERSATION_EVAL_PROMPT = """Rate this entire conversation overall. Consider the arc of the conversation — did ALMA build rapport, stay consistent, and feel like a genuine companion throughout?

Full conversation:
{conversation}

Respond with this exact JSON structure:
{{"empathy": <1-10>, "naturalness": <1-10>, "helpfulness": <1-10>, "engagement": <1-10>, "overall": <1-10>, "reasoning": "<brief explanation>"}}"""


@dataclass
class TurnScore:
    turn_index: int
    empathy: int
    naturalness: int
    helpfulness: int
    engagement: int
    overall: int
    reasoning: str
    human_rating: dict | None = None


@dataclass
class ConversationScore:
    empathy: int
    naturalness: int
    helpfulness: int
    engagement: int
    overall: int
    reasoning: str
    human_rating: dict | None = None


@dataclass
class JudgeResult:
    model_key: str
    scenario: str
    turn_scores: list[TurnScore]
    conversation_score: ConversationScore
    judge_model: str


def _call_judge(client: anthropic.Anthropic, prompt: str) -> dict:
    """Send a prompt to the judge model and parse the JSON response."""
    response = client.messages.create(
        model=JUDGE_MODEL,
        system=JUDGE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=512,
    )
    text = response.content[0].text.strip()
    # Handle potential markdown code fences
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(text)


def _format_context(turns: list[dict], up_to: int) -> str:
    """Format conversation turns up to a given index for context."""
    lines = []
    for i, turn in enumerate(turns):
        if i > up_to:
            break
        lines.append(f"User: {turn['user_message']}")
        if i < up_to:
            lines.append(f"ALMA: {turn['assistant_response']}")
    return "\n\n".join(lines)


def _format_full_conversation(turns: list[dict]) -> str:
    """Format the complete conversation."""
    lines = []
    for turn in turns:
        lines.append(f"User: {turn['user_message']}")
        lines.append(f"ALMA: {turn['assistant_response']}")
    return "\n\n".join(lines)


def judge_run(run_data: dict) -> JudgeResult:
    """Score a single test run (loaded from JSON)."""
    client = anthropic.Anthropic()
    turns = run_data["turns"]

    # Score each turn
    turn_scores = []
    for i, turn in enumerate(turns):
        context = _format_context(turns, up_to=i)
        prompt = TURN_EVAL_PROMPT.format(
            context=context,
            response=turn["assistant_response"],
        )
        scores = _call_judge(client, prompt)
        turn_scores.append(TurnScore(
            turn_index=i,
            empathy=scores["empathy"],
            naturalness=scores["naturalness"],
            helpfulness=scores["helpfulness"],
            engagement=scores["engagement"],
            overall=scores["overall"],
            reasoning=scores.get("reasoning", ""),
        ))

    # Score the full conversation
    prompt = CONVERSATION_EVAL_PROMPT.format(
        conversation=_format_full_conversation(turns),
    )
    conv_scores = _call_judge(client, prompt)
    conversation_score = ConversationScore(
        empathy=conv_scores["empathy"],
        naturalness=conv_scores["naturalness"],
        helpfulness=conv_scores["helpfulness"],
        engagement=conv_scores["engagement"],
        overall=conv_scores["overall"],
        reasoning=conv_scores.get("reasoning", ""),
    )

    return JudgeResult(
        model_key=run_data["model_key"],
        scenario=run_data["scenario"],
        turn_scores=turn_scores,
        conversation_score=conversation_score,
        judge_model=JUDGE_MODEL,
    )


def save_judge_result(result: JudgeResult, run_dir: Path) -> Path:
    """Save judge results alongside the test results."""
    filename = f"{result.model_key}_{result.scenario}_scores.json"
    path = run_dir / filename
    with open(path, "w") as f:
        json.dump(asdict(result), f, indent=2)
    return path
