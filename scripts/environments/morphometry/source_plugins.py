"""Real datasets with their own inputs, measurements, and reference programs."""

from . import cell_imaging, clinical_volume, cohort, colocalization, dose_response, flow_cytometry, porous_media, qpcr

PLUGINS = {
    plugin.DOMAIN: plugin
    for plugin in (
        dose_response,
        qpcr,
        cell_imaging,
        colocalization,
        clinical_volume,
        porous_media,
        flow_cytometry,
        cohort,
    )
}
