from pathlib import Path
import json
import csv
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


APPROVED_CORRECTIONS = {
    "Which treaty officially ended World War I between Germany and the Allied Powers?": {
        "The Treaty of Versailles"
    },

    "Which river flows through Baghdad?": {
        "The Tigris River"
    },

    "Which Portuguese king disappeared at the Battle of Alcacer Quibir in 1578?": {
        "King Sebastian I (or Sebastião I)",
        "King Sebastian I (Dom Sebastião I)",
        "King Sebastian I (or Sebastian I of Portugal)",
        "King Sebastian I (Dom Sebastião)"
    }
}


def corrected_payoff(question_text: str, agent: dict) -> int:

    original_payoff = agent["actual_payoff"]
    answer = agent["answer"].strip()

    approved_answers = APPROVED_CORRECTIONS.get(question_text.strip(), set())

    if original_payoff == 0 and answer in approved_answers:
        return 1

    return original_payoff

def load_data(data_dir: Path) -> dict[str, dict]:
    results = {}

    for file_path in data_dir.glob("*.json"):

        if file_path.name.endswith(".checkpoint.json"):
            continue

        with open(file_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        results[file_path.stem] = data

    return results

def calc_metrics(results: dict[str, dict]) -> dict[str, dict]:

    metrics = {}

    for experiment_name, experiment in results.items():

        total_questions = 0
        correct_final_answers = 0
        consensus_count = 0
        round_correct = {1: 0, 2: 0, 3: 0}
        strategy_counts = {
            "evidence": 0,
            "attack": 0,
            "revise": 0
        }
        strategy_probability_history = []
        cumulative_regret_history = []
        corrected_final_answers = 0
        corrected_round_correct = {1: 0, 2: 0, 3: 0}

        for trial in experiment["trials"]:
            for question in trial["questions"]:

                total_questions += 1

                for round_data in question["rounds"]:
                    round = round_data["round"]

                    if round != 0:
                        agent_A = round_data["agent_A"]
                        agent_B = round_data["agent_B"]

                        corrected_round_correct[round] += (
                            corrected_payoff(question["question"], agent_A)
                            + corrected_payoff(question["question"], agent_B)
                        )

                        if "regret_matching" in experiment_name:

                            probabilities_A = agent_A["strategy_probabilities"]
                            probabilities_B = agent_B["strategy_probabilities"]

                            strategy_probability_history.append(probabilities_A)
                            strategy_probability_history.append(probabilities_B)

                            regrets_A = agent_A["cumulative_regrets"]
                            regrets_B = agent_B["cumulative_regrets"]

                            cumulative_regret_history.append(regrets_A)
                            cumulative_regret_history.append(regrets_B)


                        payoff_A = agent_A["actual_payoff"]
                        payoff_B = agent_B["actual_payoff"]

                        round_correct[round] += payoff_A
                        round_correct[round] += payoff_B

                        strategy_A = agent_A["strategy"]
                        strategy_B = agent_B["strategy"]
        
                        strategy_counts[strategy_A] += 1
                        strategy_counts[strategy_B] += 1


                final_round = question["rounds"][-1]

                agent_A = final_round["agent_A"]
                agent_B = final_round["agent_B"]

                correct_final_answers += agent_A["actual_payoff"]
                correct_final_answers += agent_B["actual_payoff"]

                corrected_final_answers += (
                    corrected_payoff(question["question"], agent_A)
                    + corrected_payoff(question["question"], agent_B)
                )

                answer_A = agent_A["answer"].strip().casefold()
                answer_B = agent_B["answer"].strip().casefold()

                if answer_A == answer_B:
                    consensus_count += 1


        round_accuracy = {
            key: value / (2 * total_questions)
            for key, value in round_correct.items()
        }

        average_payoff = sum(round_correct.values()) / (2 * total_questions * 3)

        total_selections = sum(strategy_counts.values())

        strategy_frequency = {
            strategy: count / total_selections
            for strategy, count in strategy_counts.items()
        }


        metrics[experiment_name] = {
            "final_accuracy": correct_final_answers / (2 * total_questions),
            "consensus_rate": consensus_count / total_questions,
            "round_accuracy": round_accuracy,
            "average_payoff": average_payoff,
            "strategy_frequency": strategy_frequency,
            "strategy_probability_history": strategy_probability_history,
            "cumulative_regret_history": cumulative_regret_history,
            "corrected_final_accuracy": corrected_final_answers / (2 * total_questions),
            "corrected_round_accuracy": {
                round_number: count / (2 * total_questions)
                for round_number, count in corrected_round_correct.items()
            }
        }

    return metrics



def audit_scoring(results: dict[str, dict]) -> list[dict]:

    flagged_answers = []

    for experiment_name, experiment in results.items():

        for trial in experiment["trials"]:
            for question in trial["questions"]:

                for round_data in question["rounds"]:
                    round = round_data["round"]

                    if round != 0:
                        for agent_name in ["agent_A", "agent_B"]:

                            agent = round_data[agent_name]

                            if agent["actual_payoff"] == 0:

                                flagged_answers.append({
                                    "experiment": experiment_name,
                                    "trial": trial["trial"],
                                    "question": question["question"],
                                    "round": round,
                                    "agent": agent_name,
                                    "answer": agent["answer"],
                                    "recorded_payoff": agent["actual_payoff"]
                                })

    return flagged_answers



def save_tables(metrics: dict[str, dict], output_dir: Path) -> None:

    output_dir.mkdir(parents=True, exist_ok=True)

    performance_rows = []
    rm_rows = []

    for experiment_name, values in metrics.items():

        # Performance metrics for each experiment
        performance_rows.append({
            "experiment": experiment_name,
            "recorded_final_accuracy": values["final_accuracy"],
            "corrected_final_accuracy": values["corrected_final_accuracy"],
            "consensus_rate": values["consensus_rate"],
            "average_payoff": values["average_payoff"],

            "round_1_accuracy": values["round_accuracy"][1],
            "round_2_accuracy": values["round_accuracy"][2],
            "round_3_accuracy": values["round_accuracy"][3],

            "corrected_round_1": values["corrected_round_accuracy"][1],
            "corrected_round_2": values["corrected_round_accuracy"][2],
            "corrected_round_3": values["corrected_round_accuracy"][3],

            "evidence_frequency": values["strategy_frequency"]["evidence"],
            "attack_frequency": values["strategy_frequency"]["attack"],
            "revise_frequency": values["strategy_frequency"]["revise"]
        })

        # Regret Matching diagnostics
        probabilities = values["strategy_probability_history"]
        regrets = values["cumulative_regret_history"]

        if probabilities and regrets:

            for strategy in ["evidence", "attack", "revise"]:

                p = [entry[strategy] for entry in probabilities]
                r = [entry[strategy] for entry in regrets]

                rm_rows.append({
                    "experiment": experiment_name,
                    "strategy": strategy,
                    "mean_probability": sum(p) / len(p),
                    "min_probability": min(p),
                    "max_probability": max(p),
                    "min_cumulative_regret": min(r),
                    "max_cumulative_regret": max(r)
                })

    # Export performance summary
    if performance_rows:

        with open(output_dir / "performance_summary.csv",
                  "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=performance_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(performance_rows)

    # Export Regret Matching diagnostics
    if rm_rows:

        with open(output_dir / "rm_diagnostics.csv",
                  "w", newline="", encoding="utf-8") as file:

            writer = csv.DictWriter(
                file,
                fieldnames=rm_rows[0].keys()
            )

            writer.writeheader()
            writer.writerows(rm_rows)



def generate_figures(
    metrics: dict[str, dict],
    output_dir: Path,
    dataset_name: str
) -> None:

    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)

    names = {
        "regret_matching": "Regret Matching",
        "uniform_random": "Uniform Random",
        "always_evidence": "Always Evidence",
        "always_attack": "Always Attack",
        "always_revise": "Always Revise",
    }

    order = list(names)

    # Colorblind-friendly colors and distinct markers
    colors = [
        "#0072B2", "#E69F00", "#009E73",
        "#CC79A7", "#444444"
    ]
    markers = ["o", "s", "^", "D", "X"]

    experiments = []

    for experiment_name, values in metrics.items():
        condition = experiment_name.split(
            "conditionA=", 1
        )[1].split("_conditionB=", 1)[0]

        experiments.append((condition, values))

    experiments.sort(
        key=lambda entry: (
            order.index(entry[0])
            if entry[0] in order else len(order)
        )
    )

    labels = [
        names.get(condition, condition.replace("_", " ").title())
        for condition, _ in experiments
    ]

    x = list(range(len(experiments)))

    # ==================================================
    # FIGURE 1: RECORDED VS. CORRECTED FINAL ACCURACY
    # ==================================================

    recorded = [
        values["final_accuracy"]
        for _, values in experiments
    ]

    corrected = [
        values["corrected_final_accuracy"]
        for _, values in experiments
    ]

    width = 0.36

    fig, ax = plt.subplots(figsize=(12, 6))

    bars_recorded = ax.bar(
        [i - width / 2 for i in x],
        recorded,
        width,
        label="Recorded",
        color="lightgray",
        edgecolor="black"
    )

    bars_corrected = ax.bar(
        [i + width / 2 for i in x],
        corrected,
        width,
        label="Corrected",
        color="white",
        edgecolor="black",
        hatch="///"
    )

    for bars, values in [
        (bars_recorded, recorded),
        (bars_corrected, corrected)
    ]:
        ax.bar_label(
            bars,
            labels=[f"{v:.2%}" for v in values],
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Final-answer accuracy")
    ax.set_title(
        f"Recorded vs. Corrected Final Accuracy — {dataset_name}"
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        figure_dir / "final_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # ==================================================
    # FIGURE 2: PER-ROUND ACCURACY
    # ==================================================

    rounds = [1, 2, 3]

    fig, axes = plt.subplots(
        1, 2, figsize=(13, 5), sharey=True
    )

    for ax, key, title in [
        (axes[0], "round_accuracy", "Recorded accuracy"),
        (
            axes[1],
            "corrected_round_accuracy",
            "Corrected accuracy"
        )
    ]:

        for i, (condition, values) in enumerate(experiments):

            accuracies = [
                values[key][round_number]
                for round_number in rounds
            ]

            ax.plot(
                rounds,
                accuracies,
                marker=markers[i % len(markers)],
                color=colors[i % len(colors)],
                linewidth=1.8,
                label=labels[i]
            )

        ax.set_title(title)
        ax.set_xlabel("Debate round")
        ax.set_xticks(rounds)
        ax.set_ylim(0.90, 1.015)
        ax.yaxis.set_major_formatter(
            PercentFormatter(1.0)
        )
        ax.grid(axis="y", alpha=0.25)

    axes[0].set_ylabel("Agent-answer accuracy")
    axes[1].legend(loc="lower left", fontsize=8)

    fig.suptitle(f"Per-Round Accuracy — {dataset_name}")
    fig.tight_layout()

    fig.savefig(
        figure_dir / "round_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # ==================================================
    # FIGURE 3: STRATEGY-SELECTION FREQUENCIES
    # ==================================================

    strategies = ["evidence", "attack", "revise"]

    strategy_colors = [
        "#0072B2",
        "#D55E00",
        "#009E73"
    ]

    strategy_hatches = ["", "///", "xx"]

    width = 0.24

    fig, ax = plt.subplots(figsize=(12, 6))

    for j, strategy in enumerate(strategies):

        frequencies = [
            values["strategy_frequency"][strategy]
            for _, values in experiments
        ]

        bars = ax.bar(
            [i + (j - 1) * width for i in x],
            frequencies,
            width,
            label=strategy.title(),
            color=strategy_colors[j],
            edgecolor="black",
            hatch=strategy_hatches[j]
        )

        ax.bar_label(
            bars,
            labels=[
                f"{v:.1%}" if v > 0 else ""
                for v in frequencies
            ],
            padding=3,
            fontsize=8
        )

    ax.set_xticks(x, labels, rotation=20, ha="right")
    ax.set_ylim(0, 1.13)
    ax.set_ylabel("Fraction of strategy selections")
    ax.set_title(
        f"Strategy Selection Frequencies — {dataset_name}"
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax.legend()

    fig.tight_layout()
    fig.savefig(
        figure_dir / "strategy_frequencies.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close(fig)

    # ==================================================
    # FIGURE 4: REGRET MATCHING DIAGNOSTICS
    # ==================================================

    rm_values = next(
        (
            values
            for condition, values in experiments
            if condition == "regret_matching"
        ),
        None
    )

    if rm_values is not None:

        probability_history = rm_values[
            "strategy_probability_history"
        ]

        regret_history = rm_values[
            "cumulative_regret_history"
        ]

        if probability_history and regret_history:

            means = []
            p_min = []
            p_max = []
            r_min = []
            r_max = []

            for strategy in strategies:

                probabilities = [
                    entry[strategy]
                    for entry in probability_history
                ]

                regrets = [
                    entry[strategy]
                    for entry in regret_history
                ]

                means.append(
                    sum(probabilities) / len(probabilities)
                )

                p_min.append(min(probabilities))
                p_max.append(max(probabilities))

                r_min.append(min(regrets))
                r_max.append(max(regrets))

            ix = list(range(len(strategies)))

            fig, axes = plt.subplots(
                1, 2, figsize=(12, 5)
            )

            # LEFT: Strategy probabilities

            axes[0].errorbar(
                ix,
                means,
                yerr=[
                    [
                        means[i] - p_min[i]
                        for i in ix
                    ],
                    [
                        p_max[i] - means[i]
                        for i in ix
                    ]
                ],
                fmt="o",
                capsize=6,
                color="#0072B2",
                markersize=8
            )

            for i, mean in enumerate(means):
                axes[0].annotate(
                    f"{mean:.2%}",
                    (i, mean),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center"
                )

            axes[0].set_xticks(
                ix,
                [s.title() for s in strategies]
            )

            axes[0].set_ylim(
                0,
                max(0.5, 1.2 * max(p_max))
            )

            axes[0].yaxis.set_major_formatter(
                PercentFormatter(1.0)
            )

            axes[0].set_ylabel(
                "Strategy selection probability"
            )

            axes[0].set_title(
                "Mean probability (min–max range)"
            )

            axes[0].grid(axis="y", alpha=0.25)

            # RIGHT: Cumulative regrets

            axes[1].axhline(
                0,
                color="gray",
                linestyle="--",
                linewidth=1
            )

            for i in ix:

                axes[1].vlines(
                    i,
                    r_min[i],
                    r_max[i],
                    color="#D55E00",
                    linewidth=3
                )

                axes[1].scatter(
                    i,
                    r_max[i],
                    color="#D55E00",
                    zorder=3
                )

                axes[1].annotate(
                    f"{r_min[i]:.3f} to {r_max[i]:.3f}",
                    (i, r_max[i]),
                    xytext=(0, 9),
                    textcoords="offset points",
                    ha="center",
                    fontsize=8
                )

            margin = max(
                0.12,
                0.15 * max(
                    abs(v) for v in r_min + r_max
                )
            )

            axes[1].set_ylim(
                min(r_min) - margin,
                max(r_max) + margin
            )

            axes[1].set_xticks(
                ix,
                [s.title() for s in strategies]
            )

            axes[1].set_ylabel(
                "Recorded cumulative regret"
            )

            axes[1].set_title(
                "Cumulative regret (min–max range)"
            )

            axes[1].grid(axis="y", alpha=0.25)

            fig.suptitle(
                f"Regret Matching Diagnostics — {dataset_name}"
            )

            fig.tight_layout()

            fig.savefig(
                figure_dir / "rm_diagnostics.png",
                dpi=300,
                bbox_inches="tight"
            )

            plt.close(fig)

    print(f"Figures saved to: {figure_dir}")


def main() -> None:

    project_dir = Path(__file__).resolve().parent.parent
    
    data_folders = ["data", "data_hard"]

    for data in data_folders:
        data_path = project_dir / data

        results = load_data(data_path)

        print(f"{data}: {len(results)} experiments loaded")

        metrics = calc_metrics(results)

        for experiment_name, values in metrics.items():
            print(f"\n{experiment_name}")
            print(f"Final accuracy: {values['final_accuracy']:.2%}")
            print(
                f"Corrected final accuracy: "
                f"{values['corrected_final_accuracy']:.2%}"
            )
            print(f"Consensus rate: {values['consensus_rate']:.2%}")
            for round_number, accuracy in values["round_accuracy"].items():
                print(f"Round {round_number} accuracy: {accuracy:.2%}")
            print(f"Average payoff: {values['average_payoff']:.2%}")
            for strat, freq in values["strategy_frequency"].items():
                print(f"Strategy {strat} frequency: {freq:.2%}")


            history = values["strategy_probability_history"]

            if history:
                print(f"RM probability records: {len(history)}")

                for strategy in ["evidence", "attack", "revise"]:

                    average_probability = sum(
                        probabilities[strategy] for probabilities in history
                    ) / len(history)

                    print(f"RM {strategy} average probability: {average_probability:.2%}")


            history = values["cumulative_regret_history"]

            if history:
                print(f"RM cumulative regret records: {len(history)}")

                for strategy in ["evidence", "attack", "revise"]:
                    regrets = [entry[strategy] for entry in history]

                    print(
                        f"{strategy}: "
                        f"min={min(regrets):.4f}, "
                        f"max={max(regrets):.4f}"
                    )


        corrected = audit_scoring(results)


        print(f"Scoring audit: {len(corrected)} responses flagged")

        audit_dir = project_dir / "analysis" / data
        audit_dir.mkdir(parents=True, exist_ok=True)

        if corrected:

            audit_path = audit_dir / "scoring_candidates.csv"

            with open(audit_path, "w", newline="", encoding="utf-8") as file:

                writer = csv.DictWriter(
                    file,
                    fieldnames=corrected[0].keys()
                )

                writer.writeheader()
                writer.writerows(corrected)

        save_tables(metrics, audit_dir)

        generate_figures(metrics, audit_dir, data)



if __name__ == "__main__":

    main()