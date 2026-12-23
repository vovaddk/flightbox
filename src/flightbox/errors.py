"""Errors that are shown to the user as one clear sentence."""


class FlightboxError(Exception):
    """Base class: the CLI prints the message and exits with code 2."""


class LogError(FlightboxError):
    """The file cannot be read as a flight log."""


class DamagedLogError(LogError):
    """The file is truncated or corrupt, but part of it may still be readable."""


class ConfigError(FlightboxError):
    """The threshold file is invalid."""


class FleetError(FlightboxError):
    """The fleet database cannot be used as asked."""
