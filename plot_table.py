import json
import matplotlib.pyplot as plt
from run_experiment import KEY_TIME_OUR_TOOL_SECONDS


def get_results(folder_path, metadata, result_data, format_metadata=[]):
    import os
    import json

    results = []

    for filename in os.listdir(folder_path):
        file_path = os.path.join(folder_path, filename)

        if not filename.endswith(".json"):
            continue
        if not os.path.isfile(file_path):  # Only process files, skip directories
            continue
        # print(f"Found file: {filename}")
        with open(file_path) as f:
            row = json.load(f)

        # older results use a different key for the time of our tool
        if "our_time_s" in row:
            row.setdefault(KEY_TIME_OUR_TOOL_SECONDS, row["our_time_s"])

        row_data = [row.get(k, "?") for k in metadata]
        row_results = [row.get(k, "?") for k in result_data]

        for i, f in format_metadata:
            row_data[i] = f(row_data[i])

        trim_len = 5

        def format_entry(entry):
            if type(entry) is float:
                if entry < 1:
                    return str(int(entry * 1000)) + "ms"
                if entry >= 60:
                    res = str(int(entry // 60)) + "m"
                    entry = entry % 60
                    return res + str(int(entry)) + "s"
                return str(entry)[:trim_len] + "s"

            # style in red, because it is an error
            res = str(entry)[:trim_len]
            return f"\033[91m{res}\033[0m"

        NA_PLACEHOLDER = 1000000000

        min_idx = min(
            [x if (type(x) is float) else NA_PLACEHOLDER for x in row_results]
        )

        smallest_entry = row_results.index(min_idx) if min_idx != NA_PLACEHOLDER else -1
        for i in range(len(row_results)):
            formatted = format_entry(row_results[i])
            if i == smallest_entry:
                row_results[i] = (
                    f"\033[92m{formatted}\033[0m"  # emphasize smallest entry
                )
            else:
                row_results[i] = formatted

        results.append(row_data + row_results)
    return results


from tabulate import tabulate


def plot_full_CVO_QRAM():
    results = get_results(
        "results",
        ["control_bits_without_target_bit", "ckrz_gates"],
        [
            KEY_TIME_OUR_TOOL_SECONDS,
            "time_our_tool_transpiled_s",
            "time_matrix_product_state_s",
            "time_statevector_s",
            "time_density_matrix_s",
            "time_extended_stabilizer_s",
        ],
        [(1, lambda x: int(x) // 3)],
    )

    headers = [
        "n",
        "#CkU",
        "Our Simulator",
        "Transpiled",
        "MProdS",
        "SVec",
        "DMatr",
        "ExtStab",
    ]

    results = sorted(results, key=lambda row: (row[0], row[1]))

    table = tabulate(results, headers, tablefmt="latex")

    print(table)


def plot_full_comparator():
    results = get_results(
        "results_comparator",
        ["size", "qubits"],
        [
            "high_level_s",
            KEY_TIME_OUR_TOOL_SECONDS,
            "time_our_tool_transpiled_s",
            "time_matrix_product_state_s",
            "time_statevector_s",
            "time_density_matrix_s",
            "time_extended_stabilizer_s",
        ],
    )

    headers = [
        "|x|",
        "n",
        "Direct",
        "C^k X decomp.",
        "T decomp.",
        "MProdS",
        "SVec",
        "DMatr",
        "ExtStab",
    ]

    results = sorted(results, key=lambda row: row[0])

    table = tabulate(results, headers, tablefmt="latex")

    print()
    print(table)
    print()


def plot_full_oracle():
    results = get_results(
        "results_oracle",
        ["truth_table_hex"],
        [
            KEY_TIME_OUR_TOOL_SECONDS,
            "time_matrix_product_state_s",
            "time_statevector_s",
            "time_density_matrix_s",
            "time_extended_stabilizer_s",
        ],
    )

    headers = [
        "Truth table hex",
        "Direct",
        "MProdS",
        "SVec",
        "DMatr",
        "ExtStab",
    ]

    results = sorted(results, key=lambda row: row[0])

    table = tabulate(results, headers, tablefmt="latex")

    print()
    print(table)
    print()


# the "more involved" oracle benchmark
def plot_full_oracle_combined():
    results = get_results(
        "results_oracle_combined",
        ["num_oracles"],
        [
            KEY_TIME_OUR_TOOL_SECONDS,
            "time_matrix_product_state_s",
            "time_statevector_s",
            "time_density_matrix_s",
            "time_extended_stabilizer_s",
        ],
    )

    headers = [
        "Oracles",
        "Direct",
        "MProdS",
        "SVec",
        "DMatr",
        "ExtStab",
    ]

    results = sorted(results, key=lambda row: row[0])

    table = tabulate(results, headers, tablefmt="latex")

    print()
    print(table)
    print()


def plot_full_grover():
    results = get_results(
        "results_grover",
        ["size"],
        [
            KEY_TIME_OUR_TOOL_SECONDS,
            "time_matrix_product_state_s",
            "time_statevector_s",
            "time_density_matrix_s",
            "time_extended_stabilizer_s",
        ],
    )

    headers = [
        "Size",
        "Direct",
        "MProdS",
        "SVec",
        "DMatr",
        "ExtStab",
    ]

    results = sorted(results, key=lambda row: row[0])

    table = tabulate(results, headers, tablefmt="latex")

    print()
    print(table)
    print()


def plot_full_grover_CNF():
    results = get_results(
        "results_grover_cnf",
        ["size"],
        [
            KEY_TIME_OUR_TOOL_SECONDS,
            "time_matrix_product_state_s",
            "time_statevector_s",
            "time_density_matrix_s",
            "time_extended_stabilizer_s",
        ],
    )

    headers = [
        "Size",
        "Direct",
        "MProdS",
        "SVec",
        "DMatr",
        "ExtStab",
    ]

    results = sorted(results, key=lambda row: row[0])

    table = tabulate(results, headers, tablefmt="latex")

    print()
    print(table)
    print()


if __name__ == "__main__":
    # plot_full_CVO_QRAM()
    # plot_full_comparator()
    # plot_full_oracle()
    plot_full_oracle_combined()
    # plot_full_grover()
    # plot_full_grover_CNF()
