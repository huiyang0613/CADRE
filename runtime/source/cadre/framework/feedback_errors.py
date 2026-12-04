"""Typed feedback recovery routes and durable, run-local maintenance incidents."""


class FeedbackUnavailableError(RuntimeError):
    def __init__(self, message, *, kind='feedback_unavailable'):
        super().__init__(message)
        self.kind = kind


class FeedbackCapacityError(FeedbackUnavailableError, ValueError):
    def __init__(self, message):
        super().__init__(message, kind='request_capacity')



class FeedbackImplementationError(RuntimeError):
    def __init__(self, message, *, kind="implementation_defect", incident_id=None):
        super().__init__(message)
        self.kind = kind
        self.incident_id = incident_id


class FeedbackIntegrityError(ValueError):
    def __init__(self, message, *, kind="evidence_integrity"):
        super().__init__(message)
        self.kind = kind


class FeedbackPendingActionError(RuntimeError):
    def __init__(self, message, *, action=None):
        super().__init__(message)
        self.kind = "pending_profile_action"
        self.action = action


def classify_failure(error):
    """Route explicit contracts; unknown failures never authorize an Agent patch."""
    if isinstance(error, FeedbackUnavailableError):
        category, recovery = "availability", "defer"
    elif isinstance(error, FeedbackPendingActionError):
        category, recovery = "pending_action", "needs_action"
    elif isinstance(error, FeedbackImplementationError):
        category, recovery = "implementation", "repair"
    elif isinstance(error, (NameError, AttributeError, TypeError)):
        # These escaped the response-validation boundary into runtime code.
        category, recovery = "implementation", "repair"
    elif isinstance(error, (FeedbackIntegrityError, ValueError, KeyError, FileNotFoundError)):
        category, recovery = "integrity", "needs_attention"
    else:
        category, recovery = "unclassified", "needs_attention"
    return {"category": category, "recovery": recovery,
            "kind": getattr(error, "kind", type(error).__name__), "error": str(error)}


def _identity(value):
    import hashlib
    import json
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _sha(path):
    import hashlib
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def record_candidate_incident(cfg, output, update, candidate, error, *, kind=None):
    """Register a confirmed defect independently of the whole-round result.

    Registration does not let a watchdog interrupt training. The trainer must
    publish a failure route after saving its exact boundary checkpoint first.
    """
    from pathlib import Path
    from .agent_feedback import write
    if not isinstance(error, FeedbackImplementationError):
        raise TypeError("Candidate maintenance requires a confirmed implementation error")
    request = cfg["_agent_diagnosis"]
    value = {"schema": "cadre.feedback_candidate_incident.v1", "update": update,
        "request_id": request["request_id"], "candidate": str(candidate),
        "category": "implementation", "kind": kind or error.kind, "error": str(error),
        "diagnosis_attempt": cfg.get("_agent_diagnosis_attempt", request.get("attempts", 0)),
        "status": "awaiting_durable_boundary", "reward_changed": False}
    value["id"] = _identity(value)[:24]
    filename = Path(output)/"feedback"/f"update_{update:06d}"/"maintenance_incidents"/(value["id"]+".json")
    write(filename, value, immutable=True)
    error.incident_id = value["id"]
    return value


def publish_failure_route(cfg, output, coordinator, update, error):
    """Publish only after the trainer saved the failed boundary checkpoint.

    The ready receipt pins checkpoint bytes, request and method. The watchdog
    checks them again under the learner lock before invoking a repair Agent.
    """
    from pathlib import Path
    import json
    from .agent_feedback import write
    route = classify_failure(error)
    if route["recovery"] == "defer":
        raise ValueError("Availability failures use defer_feedback")
    output = Path(output).absolute()
    checkpoint = output/"latest.pt"
    state = coordinator.state
    canonical = output/"feedback"/f"update_{update:06d}"/"report.json"
    if route['recovery'] == 'repair' and (canonical.exists() or state.get('diagnosis_status') == 'completed'):
        # A new method attempt cannot overwrite an already committed decision.
        # Recovery of its bookkeeping needs an explicit lineage transaction.
        route.update(failure_category=route['category'], category='unclassified',
            recovery='needs_attention', kind='committed_decision_finalization',
            reason='Completed decision finalization needs explicit lineage recovery')
    active_file = output/"active_method.json"
    active = json.loads(active_file.read_text()) if active_file.exists() else {}
    configuration = Path(active.get("configuration", output/"config.json")).absolute()
    for file in (checkpoint, configuration):
        if not file.is_file() or file.resolve() != file or not file.is_relative_to(output):
            raise ValueError("Failure route requires regular run-local checkpoint and configuration")
    value = {"schema": "cadre.feedback_failure_route.v1", **route, "update": update,
        "request_id": state["diagnosis_request_id"],
        "diagnosis_attempt": state.get("diagnosis_request", {}).get("attempts", 0),
        "checkpoint": {"path": str(checkpoint), "sha256": _sha(checkpoint)},
        "configuration": str(configuration), "configuration_sha256": _sha(configuration),
        "checkpoint_ready": True, "candidate_incident_id": getattr(error, "incident_id", None),
        "action": getattr(error, "action", None)}
    value["id"] = _identity(value)[:24]
    folder = output/"feedback"/f"update_{update:06d}"
    write(folder/"failure_routes"/(value["id"]+".json"), value, immutable=True)
    write(folder/"failure_route.json", value)
    return value

def defer_feedback(cfg, output, coordinator, decision, update, error):
    """Keep the admitted reward and failed counters; retry at the next evaluation."""
    from pathlib import Path
    from .agent_feedback import write
    if not isinstance(error, FeedbackUnavailableError):
        raise error
    request = cfg['_agent_diagnosis']
    retry = update + cfg['eval_every']
    receipt = {'schema': 'cadre.feedback_deferred.v1', 'update': update,
        'request_id': request['request_id'], 'kind': error.kind, 'error': str(error),
        'diagnosis_completed': False, 'decision': None, 'reward_changed': False,
        'counter_reset': False, 'next_retry_update': retry if retry <= cfg['updates'] else None,
        'pending_trial': request.get('pending_trial'),
        'trial_deadline_extended': False,
        'continuation': 'Use the last admitted reward; discard unvalidated output. Retry with new evidence at the next evaluation.'}
    target = Path(output)/'feedback'/f'update_{update:06d}'/'deferred.json'
    write(target, receipt, immutable=True)
    coordinator.state['deferred_feedback'] = receipt
    decision['feedback_deferred'] = str(target)
    return receipt
