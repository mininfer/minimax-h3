"""Route events from actual H3 component calls, also consumed by verify_workflow."""
import logging

log = logging.getLogger("mininfer")


def record(component, route, reason=""):
    log.info("mininfer.route %s %s %s", component, route, reason)
