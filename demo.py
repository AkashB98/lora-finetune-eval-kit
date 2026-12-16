"""Demo: the whole story in one run — before, after, and what it cost."""
from cli import cmd_run

if __name__ == "__main__":
    print("LoRA fine-tune, from scratch in numpy: a frozen base model that")
    print("fails on a shifted domain, low-rank adapters that fix it, and")
    print("the forgetting bill itemised on the source test split.\n")
    cmd_run()
