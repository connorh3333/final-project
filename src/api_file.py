from agent_config import AgentConfig
import openai
import os
import time
import re

TAMU_API_KEY = os.getenv("TAMU_API_KEY")
CF_COOKIE = os.getenv("CF_COOKIE")

client = openai.OpenAI(
    base_url="https://chat.tamu.ai/api",
    api_key=TAMU_API_KEY,
    default_headers={"Cookie": CF_COOKIE}
)

def call_api(question: str, agent: AgentConfig, previous_answer: str | None = None,other_agent_answer: str | None = None) -> str:

    if previous_answer == None:

        user_prompt = f"""
        You are participating in a multi-agent question-answering task.

        QUESTION:
        {question}

        INSTRUCTIONS:
        1. Answer the question independently using your knowledge.
        2. Provide a brief explanation supporting your answer.
        3. If uncertain, use your best reasoning to determine the answer.
        4. Clearly state your final answer on a separate line:

        FINAL ANSWER: <your answer>

        Do not include additional text after the final answer.
        """

    else:

        user_prompt = f"""
        You are participating in a debate with one other agent to determine
        the correct answer to a factual question.

        ORIGINAL QUESTION:
        {question}

        YOUR PREVIOUS ANSWER:
        {previous_answer}

        OTHER AGENT'S PREVIOUS ANSWER:
        {other_agent_answer}

        INSTRUCTIONS:
        1. Carefully consider the other agent's answer and reasoning.
        2. Compare their arguments with your previous reasoning.
        3. Identify any factual or logical errors.
        4. Revise your answer if the evidence supports a different conclusion.
        5. Do not change your answer merely because other agents disagree.
        6. Briefly explain your reasoning.
        7. Clearly state your final answer on a separate line:

        FINAL ANSWER: <your answer>

        Do not include additional text after the final answer.
        """

    response = client.chat.completions.create(
        model="protected.Claude Sonnet 4.5",
        messages=[
            {
                "role": "system",
                "content": agent.system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],
        temperature=agent.temperature,
        max_tokens=16384,
        stream=True
    )

    text = ""

    for chunk in response:

        if chunk.choices:
            chunk_text = chunk.choices[0].delta.content

            if chunk_text:
                text += chunk_text

    time.sleep(1)

    if not text.strip():
        raise RuntimeError(
            "TAMU API returned an empty response. "
            "Stopping to protect experimental data."
        )

    return text


def parser(text: str) -> str:
    clean_text = re.sub(
        r"<think>.*?</think>",
        "",
        text,
        flags=re.DOTALL | re.IGNORECASE
    )

    matches = re.findall(
        r"FINAL ANSWER\s*:\s*([^\n]+)",
        clean_text,
        flags=re.IGNORECASE
    )

    if matches:
        return matches[-1].strip()

    return "NONE"


def normalize_text(answer: str) -> str:

    answer = answer.lower()

    answer = re.sub(r"[^\w\s]", "", answer)

    answer = " ".join(answer.split())

    return answer