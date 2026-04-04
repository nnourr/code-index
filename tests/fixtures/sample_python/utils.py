"""Utility functions for the sample project."""

__all__ = ["helper_function", "format_output"]

def helper_function(input_str: str) -> dict:
    """Process input string and return structured data."""
    return {"processed": input_str.upper(), "length": len(input_str)}

def format_output(data: dict) -> str:
    """Format data dictionary as string."""
    return ", ".join(f"{k}={v}" for k, v in data.items())

def _internal_helper(x):
    """Private helper, not exported."""
    return x * 2
