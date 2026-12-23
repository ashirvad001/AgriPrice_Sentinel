class AssistantError(Exception):
    """Public, fixed error codes only. Never forward SDK or database exceptions."""

    def __init__(self, code: str, status: int = 503):
        super().__init__(code)
        self.code = code
        self.status = status
