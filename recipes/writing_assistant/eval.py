"""Register Writing Assistant and run Halo's environment eval."""

from recipes.writing_assistant.env import register_writing_assistant
from scripts.environments.inference.eval_env import main

if __name__ == "__main__":
    register_writing_assistant()
    main()
