
import json
from datetime import datetime


def generate_report(fragment_features, matching_results, output_path):
    """Generate a JSON report of fragment analysis."""

    report = {
        "project": "FragmentFusion AI",
        "generated_on": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "fragment_analysis": fragment_features,
        "matching_results": matching_results
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    return output_path
