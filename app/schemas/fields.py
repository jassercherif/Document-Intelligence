"""Custom Pydantic field types shared across request/response schemas."""
from typing import Annotated

from email_validator import EmailNotValidError, validate_email
from pydantic import AfterValidator


def validate_email_address(email: str) -> str:
    """Validate and normalize an email address.

    Uses ``email-validator`` to enforce RFC-compliant format and normalize
    (lowercase, trimmed, etc.).  Does NOT check deliverability (MX records);
    that heavier check is performed separately in the auth service so it
    runs only on write paths, not on every schema parse.
    """
    try:
        valid = validate_email(email, check_deliverability=False)
        return valid.normalized
    except EmailNotValidError as exc:
        raise ValueError(str(exc)) from exc


# Annotated type that can be used directly as a Pydantic field:
#   class RegisterRequest(BaseModel):
#       email: EmailField
EmailField = Annotated[str, AfterValidator(validate_email_address)]
