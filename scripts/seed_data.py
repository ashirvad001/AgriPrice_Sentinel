"""Legacy entry point. Only genuine annual observations may populate price history."""
if __name__ == "__main__":
    raise SystemExit("Use python -m scripts.import_market_history --pilot --dry-run, then review before importing.")
