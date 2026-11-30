from api_file import call_api, parser, normalize_text
from agent_config import AgentConfig
from project_results import ProjectResults
import random
import argparse
import json
import hashlib
import os
from pathlib import Path
import re

#Function meant to convert an agent's cumulative regret into probability
#Which action to take next
def get_probabilities(regrets: dict[str, float]) -> dict[str, float]:

    strat_add = {}

    denominator = 0

    #Iterate through the cumulative regret values
    #to make the denominator the sum of
    #all positive cumulative regrets
    for e in regrets.values():
        denominator += max(0, e)

    #Iterate through the possible actions of the dictionary
    #calculate the probability of using action 'a'
    #given the cumulative regrets of the dictionary
    for a in regrets.keys():

        numerator = max(0, regrets[a])

        if(denominator == 0):
            strat_add[a] = 1.0/len(regrets)

        else:
            strat_add[a] = numerator/denominator

    return strat_add


#Function meant to update the regret values of
#the agent's strategies
def update_regret(regrets: dict[str, float], counterfactual_payoffs: dict[str, float], selected_strategy: str) -> dict[str, float]:

    for a in regrets:
        r = (
            counterfactual_payoffs[a]
            - counterfactual_payoffs[selected_strategy]
        )

        regrets[a] += r

    return regrets



prompts = {
    "evidence": "Examine the question and provide factual evidence supporting your answer.",
    "attack": "Critically examine the opponent's answer and identify factual inaccuracies or logical errors.",
    "revise": "Reevaluate your answer using the opponent's response and correct any mistakes."
}

"""
questions = {
    # History
    "Who was the first emperor of Rome?": [
        "Augustus",
        "Caesar Augustus",
        "Octavian",
        "Gaius Octavius"
    ],

    "In what year did the Berlin Wall fall?": [
        "1989"
    ],

    "Which treaty officially ended World War I between Germany and the Allied Powers?": [
        "Treaty of Versailles",
        "Versailles Treaty"
    ],

    "Who was the first woman to win a Nobel Prize?": [
        "Marie Curie",
        "Marie Sklodowska Curie",
        "Maria Sklodowska Curie"
    ],

    # Geography
    "What is the capital of Australia?": [
        "Canberra"
    ],

    "Which country contains the ancient city of Petra?": [
        "Jordan",
        "Hashemite Kingdom of Jordan"
    ],

    "What is the largest island in the world, excluding continents?": [
        "Greenland"
    ],

    "Which river flows through Baghdad?": [
        "Tigris",
        "Tigris River"
    ],

    # Science
    "Who formulated the three laws of planetary motion?": [
        "Johannes Kepler",
        "Kepler"
    ],

    "Which chemical element has atomic number 74?": [
        "Tungsten",
        "W",
        "Wolfram"
    ],

    "What is the SI unit of electrical capacitance?": [
        "Farad",
        "F"
    ],

    "Which scientist discovered the neutron in 1932?": [
        "James Chadwick",
        "Chadwick",
        "Sir James Chadwick"
    ],

    # Literature
    "Who wrote the novel Frankenstein?": [
        "Mary Shelley",
        "Mary Wollstonecraft Shelley"
    ],

    "Who wrote the novel One Hundred Years of Solitude?": [
        "Gabriel Garcia Marquez",
        "Gabriel García Márquez",
        "Garcia Marquez"
    ],

    "Which Shakespeare play features the characters Rosencrantz and Guildenstern?": [
        "Hamlet",
        "The Tragedy of Hamlet",
        "The Tragedy of Hamlet Prince of Denmark"
    ],

    # Mathematics
    "Who introduced the concept of a Turing machine?": [
        "Alan Turing",
        "Turing",
        "Alan Mathison Turing"
    ],

    "What is the mathematical constant approximately equal to 2.71828?": [
        "Euler's number",
        "e",
        "Napier's constant"
    ],

    # Technology
    "Who created the Python programming language?": [
        "Guido van Rossum",
        "Guido"
    ],

    "What does SQL stand for?": [
        "Structured Query Language"
    ],

    "Which computer scientist developed the relational model of databases?": [
        "Edgar F. Codd",
        "Edgar Frank Codd",
        "E. F. Codd",
        "Ted Codd"
    ]
}

"""

questions = {
    # History
    "Which Habsburg ruler issued the Toleration Patent of 1781?": [
        "Joseph II", "Emperor Joseph II", "Joseph II of Austria"
    ],
    "Which pope issued the papal bull Inter caetera in 1493?": [
        "Alexander VI", "Pope Alexander VI", "Alexander the Sixth"
    ],
    "Which Portuguese king disappeared at the Battle of Alcacer Quibir in 1578?": [
        "Sebastian I", "King Sebastian", "Sebastian", "Sebastiao I", "Sebastião I"
    ],
    "Which ruler was nicknamed the Winter King during his brief reign as King of Bohemia?": [
        "Frederick V", "Frederick V of the Palatinate", "Frederick V of Bohemia",
        "Frederick the Winter King"
    ],

    # Astronomy, chemistry, and physics
    "Which astronomer discovered Neptune's moon Triton in 1846?": [
        "William Lassell", "Lassell"
    ],
    "Which U.S. Naval Observatory astronomer first noticed Pluto's moon Charon in 1978 telescope photographs?": [
        "James Christy", "James W. Christy", "Jim Christy"
    ],
    "Which chemist first isolated elemental fluorine in 1886?": [
        "Henri Moissan", "Ferdinand Frederic Henri Moissan", "Moissan"
    ],
    "What is the special SI derived unit for catalytic activity?": [
        "katal", "kat", "the katal"
    ],
    "On which moon of Uranus is the cliff called Verona Rupes?": [
        "Miranda", "Miranda (moon)"
    ],

    # Literature and art
    "Who wrote the unfinished novel The Man Without Qualities?": [
        "Robert Musil", "Musil"
    ],
    "Who wrote the 1932 novel The Radetzky March?": [
        "Joseph Roth", "Roth"
    ],
    "Who composed the opera Wozzeck?": [
        "Alban Berg", "Berg"
    ],
    "Which artist painted The Ambassadors in 1533, featuring an anamorphic skull?": [
        "Hans Holbein the Younger", "Hans Holbein", "Holbein the Younger", "Hans Holbein Jr"
    ],

    # Geography
    "What is the capital city of Palau?": [
        "Ngerulmud"
    ],
    "What is the name of the deepest known point in the Mediterranean Sea?": [
        "Calypso Deep", "the Calypso Deep", "Vavylov Deep", "the Vavylov Deep"
    ],
    "Which country contains the Cabinda exclave on the Atlantic coast of Central Africa?": [
        "Angola", "Republic of Angola"
    ],
    "Which strait separates the Japanese islands of Honshu and Hokkaido?": [
        "Tsugaru Strait", "the Tsugaru Strait", "Tsugaru Kaikyo"
    ],

    # Mathematics
    "Which mathematician proved that pi is irrational in the eighteenth century?": [
        "Johann Heinrich Lambert", "Johann Lambert", "Lambert"
    ],
    "Which mathematician constructed the 1946 graph that refuted Tait's Hamiltonian graph conjecture?": [
        "William Thomas Tutte", "William Tutte", "W. T. Tutte", "Tutte"
    ],
    "Which mathematician corresponded with Carl Friedrich Gauss using the pseudonym Monsieur Le Blanc?": [
        "Sophie Germain", "Marie-Sophie Germain", "Germain"
    ]
}


conditions = [
    "regret_matching",
    "uniform_random",
    "always_evidence",
    "always_attack",
    "always_revise"
]

system_prompt = (
    "You are a knowledgeable assistant answering factual trivia questions. "
    "Answer each question as accurately as possible. "
    "When participating in a debate, carefully consider the other agents' "
    "answers and revise your answer if their reasoning is more convincing. "
    "End every response with 'FINAL ANSWER: <your answer>'."
)

# Checkpoint settings: one checkpoint after each successful API response.
N_TRIALS = 3
N_ROUNDS = 3
STRATEGIES = ["evidence", "attack", "revise"]


def score_answer(parsed_answer: str, valid_answers: list[str]) -> int:

    accepted = {normalize_text(a) for a in valid_answers}

    candidates = [
        parsed_answer,
        re.sub(r"\([^)]*\)", "", parsed_answer)
    ]

    candidates.extend(
        re.findall(r"\(([^)]*)\)", parsed_answer)
    )

    return int(
        any(normalize_text(candidate) in accepted
            for candidate in candidates)
    )


def experiment_fingerprint() -> str:
    """Prevent accidentally resuming checkpoints under changed experimental settings."""
    settings = {
        "questions": questions,
        "prompts": prompts,
        "system_prompt": system_prompt,
        "conditions": conditions,
        "n_trials": N_TRIALS,
        "n_rounds": N_ROUNDS,
        "strategies": STRATEGIES,
    }
    data = json.dumps(settings, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def save_checkpoint(
    filepath: Path,
    results: ProjectResults,
    pending: dict | None,
    fingerprint: str,
) -> None:
    """Write atomically; an interruption cannot truncate the prior checkpoint."""
    checkpoint = {
        "version": 1,
        "fingerprint": fingerprint,
        "condition_A": results.condition_A,
        "condition_B": results.condition_B,
        "trials": results.trials,
        "pending": pending,
    }
    temp_path = filepath.with_name(filepath.name + ".tmp")
    with open(temp_path, "w", encoding="utf-8") as file:
        json.dump(checkpoint, file, indent=2, ensure_ascii=False)
        file.flush()
        os.fsync(file.fileno())
    os.replace(temp_path, filepath)


def restore_regrets(trial_data: dict, agent_key: str) -> dict[str, float]:
    """Use the most recent committed round's post-update cumulative regrets."""
    for question_data in reversed(trial_data["questions"]):
        for round_data in reversed(question_data["rounds"]):
            saved_regrets = round_data[agent_key].get("cumulative_regrets")
            if saved_regrets is not None:
                return saved_regrets.copy()
    return {strategy: 0.0 for strategy in STRATEGIES}


def choose_strategy(condition: str, regrets: dict[str, float]) -> tuple[str, dict[str, float] | None]:
    """Return the chosen strategy and the pre-selection RM probability distribution."""
    if condition == "regret_matching":
        probabilities = get_probabilities(regrets)
        strategy = random.choices(
            STRATEGIES,
            weights=[probabilities[s] for s in STRATEGIES],
            k=1,
        )[0]
        return strategy, probabilities
    if condition == "uniform_random":
        return random.choice(STRATEGIES), None
    if condition.startswith("always_"):
        return condition.removeprefix("always_"), None
    raise ValueError(f"Unknown condition: {condition}")


def get_response(
    question: str,
    valid_answers: list[str],
    condition: str,
    selected_strategy: str,
    previous_self: str,
    previous_other: str,
    agent_letter: str,
    pending: dict,
    persist,
) -> tuple[str, dict[str, int] | None, dict[str, str] | None]:
    """Reuse saved API results after interruption, even within an unfinished round."""
    if condition == "regret_matching":
        cache_key = f"candidate_responses_{agent_letter}"
        candidates = pending.setdefault(cache_key, {})
        for strategy in STRATEGIES:
            if strategy not in candidates:
                candidate_prompt = system_prompt + "\n" + prompts[strategy]
                agent = AgentConfig(system_prompt=candidate_prompt, temperature=1.0, role=None)
                candidates[strategy] = call_api(question, agent, previous_self, previous_other)
                persist()  # Save each candidate before requesting the next one.
        payoffs = {
            strategy: score_answer(parser(candidates[strategy]), valid_answers)
            for strategy in STRATEGIES
        }
        return candidates[selected_strategy], payoffs, candidates.copy()

    response_key = f"raw_answer_{agent_letter}"
    if response_key not in pending:
        candidate_prompt = system_prompt + "\n" + prompts[selected_strategy]
        agent = AgentConfig(system_prompt=candidate_prompt, temperature=1.0, role=None)
        pending[response_key] = call_api(question, agent, previous_self, previous_other)
        persist()
    return pending[response_key], None, None


def main(condition_A: str, condition_B: str) -> None:
    results = ProjectResults(condition_A, condition_B)

    # Keep the same output location and final JSON shape as the original script.
    output_dir = Path(__file__).resolve().parent.parent / "data_hard"
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"debate_results_conditionA={condition_A}_conditionB={condition_B}"
    output_path = output_dir / f"{stem}.json"
    checkpoint_path = output_dir / f"{stem}.checkpoint.json"
    fingerprint = experiment_fingerprint()
    pending = None

    if checkpoint_path.exists():
        with open(checkpoint_path, "r", encoding="utf-8") as file:
            checkpoint = json.load(file)
        if checkpoint.get("version") != 1:
            raise ValueError("Unsupported checkpoint version; original files were left unchanged.")
        if checkpoint.get("fingerprint") != fingerprint:
            raise ValueError(
                "The questions, prompts, or trial/round settings have changed since "
                "this checkpoint was created. Restore the original settings or "
                "archive the checkpoint and start a new experiment."
            )
        if (checkpoint.get("condition_A"), checkpoint.get("condition_B")) != (condition_A, condition_B):
            raise ValueError("Checkpoint condition mismatch.")
        results.trials = checkpoint["trials"]
        pending = checkpoint.get("pending")
        print(f"Resuming {condition_A} vs {condition_B} from {checkpoint_path}", flush=True)
    elif output_path.exists():
        raise FileExistsError(
            f"Final results already exist at {output_path}. "
            "To run a new experiment, rename or archive that file first."
        )
    else:
        print(f"Starting {condition_A} vs {condition_B}", flush=True)

    def persist() -> None:
        save_checkpoint(checkpoint_path, results, pending, fingerprint)

    def ensure_pending(trial_num: int, question_index: int, round_num: int) -> dict:
        nonlocal pending
        if pending is None:
            pending = {"trial": trial_num, "question_index": question_index, "round": round_num}
            persist()
        elif (pending.get("trial"), pending.get("question_index"), pending.get("round")) != (
            trial_num, question_index, round_num
        ):
            raise ValueError(f"Checkpoint progress is inconsistent: {pending!r}")
        return pending

    for trial_num in range(1, N_TRIALS + 1):
        if len(results.trials) < trial_num:
            results.add_trial(trial_num, [])
            persist()
        trial_data = results.trials[trial_num - 1]
        if trial_data["trial"] != trial_num:
            raise ValueError("Unexpected trial order in checkpoint.")

        # Regret accumulation continues across questions but resets each trial.
        regrets_A = restore_regrets(trial_data, "agent_A")
        regrets_B = restore_regrets(trial_data, "agent_B")

        for question_index, (question, valid_answers) in enumerate(questions.items()):
            if len(trial_data["questions"]) <= question_index:
                trial_data["questions"].append({"question": question, "rounds": []})
                persist()
            question_data = trial_data["questions"][question_index]
            if question_data["question"] != question:
                raise ValueError("Checkpoint question order differs from the source questions.")
            rounds = question_data["rounds"]

            if len(rounds) == N_ROUNDS + 1:
                continue  # This entire question was already completed and saved.

            # Initial independent responses: round 0; resume if either response exists.
            if not rounds:
                current = ensure_pending(trial_num, question_index, 0)
                for letter in ("A", "B"):
                    key = f"raw_answer_{letter}"
                    if key not in current:
                        initial_agent = AgentConfig(system_prompt=system_prompt, temperature=1.0, role=None)
                        current[key] = call_api(question, initial_agent)
                        persist()
                raw_A = current["raw_answer_A"]
                raw_B = current["raw_answer_B"]
                rounds.append({
                    "round": 0,
                    "agent_A": {"strategy": None, "answer": parser(raw_A), "raw_answer": raw_A, "actual_payoff": None},
                    "agent_B": {"strategy": None, "answer": parser(raw_B), "raw_answer": raw_B, "actual_payoff": None},
                })
                pending = None
                persist()
                print(f"Saved trial {trial_num}/{N_TRIALS}, question {question_index + 1}/{len(questions)}, round 0", flush=True)

            for round_num in range(1, N_ROUNDS + 1):
                if len(rounds) > round_num:
                    continue  # Previous round is already committed.
                if len(rounds) != round_num:
                    raise ValueError("Inconsistent rounds in checkpoint.")

                previous_A = rounds[-1]["agent_A"]["raw_answer"]
                previous_B = rounds[-1]["agent_B"]["raw_answer"]
                current = ensure_pending(trial_num, question_index, round_num)

                # Do not re-draw strategies on resumption in the middle of a round.
                if "strategy_A" not in current:
                    current["strategy_A"], current["strats_A"] = choose_strategy(condition_A, regrets_A)
                    current["strategy_B"], current["strats_B"] = choose_strategy(condition_B, regrets_B)
                    persist()
                strategy_A = current["strategy_A"]
                strategy_B = current["strategy_B"]
                strats_A = current["strats_A"]
                strats_B = current["strats_B"]

                # Both agents see exactly the same *previous-round* debate context.
                raw_A, counterfactual_payoffs_A, candidate_A = get_response(
                    question, valid_answers, condition_A, strategy_A,
                    previous_A, previous_B, "A", current, persist
                )
                raw_B, counterfactual_payoffs_B, candidate_B = get_response(
                    question, valid_answers, condition_B, strategy_B,
                    previous_B, previous_A, "B", current, persist
                )

                parsed_A = parser(raw_A)
                parsed_B = parser(raw_B)
                actual_payoff_A = score_answer(parsed_A, valid_answers)
                actual_payoff_B = score_answer(parsed_B, valid_answers)

                if condition_A == "regret_matching":
                    regrets_A = update_regret(regrets_A, counterfactual_payoffs_A, strategy_A)
                if condition_B == "regret_matching":
                    regrets_B = update_regret(regrets_B, counterfactual_payoffs_B, strategy_B)

                rounds.append({
                    "round": round_num,
                    "agent_A": {
                        "strategy": strategy_A,
                        "answer": parsed_A,
                        "raw_answer": raw_A,
                        "actual_payoff": actual_payoff_A,
                        "counterfactual_payoffs": counterfactual_payoffs_A,
                        "candidate_responses": candidate_A,
                        "cumulative_regrets": regrets_A.copy() if condition_A == "regret_matching" else None,
                        "strategy_probabilities": strats_A.copy() if strats_A is not None else None,
                    },
                    "agent_B": {
                        "strategy": strategy_B,
                        "answer": parsed_B,
                        "raw_answer": raw_B,
                        "actual_payoff": actual_payoff_B,
                        "counterfactual_payoffs": counterfactual_payoffs_B,
                        "candidate_responses": candidate_B,
                        "cumulative_regrets": regrets_B.copy() if condition_B == "regret_matching" else None,
                        "strategy_probabilities": strats_B.copy() if strats_B is not None else None,
                    },
                })
                pending = None
                persist()
                print(f"Saved trial {trial_num}/{N_TRIALS}, question {question_index + 1}/{len(questions)}, round {round_num}/{N_ROUNDS}", flush=True)

    if pending is not None:
        raise ValueError("Unexpected unfinished API work after all rounds.")

    # Final output remains compatible with ProjectResults and plotting scripts.
    # Atomic replace avoids leaving a partial final JSON if interrupted during writing.
    temp_final = output_path.with_name(output_path.name + ".tmp")
    results.save_json(temp_final)
    os.replace(temp_final, output_path)
    print(f"All trials complete. Final results: {output_path}", flush=True)
    print(f"Checkpoint retained for safe no-op reruns: {checkpoint_path}", flush=True)


if __name__ == "__main__":

    cli_parser = argparse.ArgumentParser()

    cli_parser.add_argument("condition_A", choices=conditions)
    cli_parser.add_argument("condition_B", choices=conditions)

    args = cli_parser.parse_args()

    main(args.condition_A, args.condition_B)
