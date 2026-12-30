from flask import jsonify


class AppError(Exception):
    """Structured API error with HTTP status code and machine-readable code."""

    def __init__(self, message, status_code=400, code="BAD_REQUEST"):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.code = code


def success_response(data, status_code=200):
    return jsonify({"success": True, "data": data}), status_code


def error_response(message, status_code=400, code="BAD_REQUEST"):
    return (
        jsonify(
            {
                "success": False,
                "error": {
                    "code": code,
                    "message": message,
                },
            }
        ),
        status_code,
    )
