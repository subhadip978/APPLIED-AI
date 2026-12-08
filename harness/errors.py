"""Shared exception types without heavy imports."""


class LLMError(Exception):
    """The model endpoint failed after retries."""
