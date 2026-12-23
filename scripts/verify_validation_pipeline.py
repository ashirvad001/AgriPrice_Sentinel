"""Development verification uses the same causal feature contract as retrospective scoring."""
from scripts.run_final_evaluation_and_freeze import main

if __name__ == "__main__":
    main("validation")
