"""Subprocess entry point for strategy import and construction validation."""
import json
import runpy
import sys


def main():
    from freqtrade.strategy import IStrategy
    from freqtrade.enums import RunMode

    path, class_name, config_path = sys.argv[1:]
    with open(config_path, encoding="utf-8") as stream:
        config = json.load(stream)
    config["runmode"] = RunMode.DRY_RUN
    namespace = runpy.run_path(path)
    strategy = namespace[class_name]
    if not issubclass(strategy, IStrategy):
        raise TypeError("Candidate does not inherit FreqTrade IStrategy")
    instance = strategy(config)
    print("AUTOEVOLVE_VALIDATED:" + json.dumps({"timeframe": config.get("timeframe", instance.timeframe)}))


if __name__ == "__main__":
    main()
