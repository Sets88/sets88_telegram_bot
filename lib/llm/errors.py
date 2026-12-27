"""What the user is told when a model has failed"""


def describe_error(exc: Exception) -> str:
    status = getattr(exc, 'status_code', None)
    if status in (429, 503, 529):
        return 'The model is overloaded or its limit is reached, try again later'
    if status in (401, 403, 404):
        return 'This model is not available, choose another one in the options'
    return 'Something went wrong, try again later'


def is_context_exceeded(exc: Exception) -> bool:
    return getattr(exc, 'code', None) == 'context_length_exceeded' or 'prompt is too long' in str(exc)
