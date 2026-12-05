"""AcuityError hierarchy."""


class AcuityError(Exception):
    """Base class for all ACUITY errors."""


class UsageError(AcuityError):
    """Bad arguments from the caller (CLI exit code 2)."""


class KnobError(UsageError):
    """Knob name or value out of range."""


class ValidationError(AcuityError):
    """A stored artifact failed validation (CLI exit code 1)."""


class SchemaError(ValidationError):
    """A task record does not match the schema."""


class ManifestError(ValidationError):
    """Files do not match the manifest."""


class RegistryError(AcuityError):
    """A family could not be loaded."""
