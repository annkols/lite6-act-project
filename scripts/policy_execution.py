"""Choose an execution horizon that fits the saved policy prediction horizon."""

def resolve_action_steps(requested, saved_steps, chunk_size):
    value = saved_steps if requested is None else requested
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= chunk_size:
        raise ValueError(f"action-steps must be between 1 and this model's chunk_size={chunk_size}; got {value}")
    return value
