from flask import Blueprint, current_app

from app.services.dataset_service import load_public_dataset_report
from app.utils.errors import success_response

dataset_bp = Blueprint("dataset", __name__)


@dataset_bp.get("/classification/dataset-stats")
def get_dataset_stats():
    """Return prepared arXiv dataset statistics (no file-system paths exposed)."""
    report = load_public_dataset_report(
        current_app.config["CLASSIFICATION_REPORT_PATH"]
    )
    return success_response(report, status_code=200)
