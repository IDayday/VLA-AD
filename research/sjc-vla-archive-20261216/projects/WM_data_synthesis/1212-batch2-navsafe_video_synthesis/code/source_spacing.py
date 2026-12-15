"""Audit decision spacing within the original recording sessions."""

from collections import defaultdict

SAME_CATEGORY_GAP_US = 7_000_000
CROSS_CATEGORY_GAP_US = 4_000_000
BACKFILL_GAP_US = 2_000_000


def audit_spacing(decisions):
    """Check spacing and return all pairs that required the cross-category exception."""
    sessions = defaultdict(list)
    for recording, category, timestamp, sample, allocation_spacing in decisions:
        sessions[recording].append((timestamp, category, sample, allocation_spacing))

    exceptions = []
    for recording, rows in sorted(sessions.items()):
        rows.sort()
        last_by_category = {}
        for i, (timestamp, category, sample, spacing) in enumerate(rows):
            previous = last_by_category.get(category)
            if previous is not None and timestamp - previous < SAME_CATEGORY_GAP_US:
                raise ValueError(f'Nearby {category} decisions in {recording}: {sample}')
            last_by_category[category] = timestamp
            for prior in range(i - 1, -1, -1):
                older, old_category, old_sample, old_spacing = rows[prior]
                gap = timestamp - older
                if gap >= CROSS_CATEGORY_GAP_US:
                    break
                if gap < BACKFILL_GAP_US or BACKFILL_GAP_US not in (spacing, old_spacing):
                    raise ValueError(f'Invalid cross-category spacing in {recording}: {old_sample}, {sample}')
                exceptions.append(dict(session=recording, sample_ids=[old_sample, sample],
                                       categories=[old_category, category], gap_us=gap))
    return exceptions


def case_spacing(cases):
    return audit_spacing((row['session'], row['event']['kind'], row['t0_us'], row['sample_id'],
                          row.get('allocation_spacing_us')) for row in cases)


def audit_training_exposures(exceptions, bounds):
    """Confirm that captured training images remain disjoint for every exception."""
    audited = []
    for pair in exceptions:
        older, newer = pair['sample_ids']
        gap = bounds[newer][0] - bounds[older][1]
        if gap <= 0:
            raise ValueError(f'Overlapping training exposures for {older} and {newer}')
        audited.append(dict(pair, training_exposure_gap_us=gap))
    return audited
