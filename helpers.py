import os
import time
import contextlib
import visualizer as V


def save_result(df, name):
    output_path = f"data/results/{name}"
    df.coalesce(1).write.csv(output_path, header=True, mode="overwrite")

def execute_and_log(name, desc, df, visualize=False):
    start_time = time.time()
    os.makedirs("data/results", exist_ok=True)
    with open(f"data/results/{name}_plan.txt", "w") as f:
        with contextlib.redirect_stdout(f):
            df.explain()

    save_result(df, name)
    if visualize:
        V.plot_query(df, name)

    return time.time() - start_time