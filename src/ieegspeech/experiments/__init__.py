"""The stages of the study, in the order in which they run."""

from . import anatomy, case, cohort, mapping, settings

STAGES = {
    "settings": settings.run,
    "case": case.run,
    "cohort": cohort.run,
    "anatomy": anatomy.run,
    "mapping": mapping.run,
}
