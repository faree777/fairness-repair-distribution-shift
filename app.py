"""Gradio front end for this project's demo.

The experiment, the controls and the actions all live in demo_core.py; this
file only chooses a front end for them. The browser build (index.html) renders
exactly the same spec without a server.
"""

import demo_core
import demo_shell

demo = demo_shell.shell_from_core(
    demo_core,
    "What a marginal fairness repair leaves behind when the distribution moves.",
)

if __name__ == "__main__":
    demo.launch(**demo_shell.LAUNCH)
