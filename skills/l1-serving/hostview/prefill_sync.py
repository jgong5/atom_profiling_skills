# SPDX-License-Identifier: MIT
# Copyright (C) 2026, Advanced Micro Devices, Inc. All rights reserved.
"""Attribute observed host synchronization to LOAD calls without inferring GPU idle time."""
from __future__ import annotations

from bisect import bisect_right
from collections import Counter, defaultdict

NS = 1_000_000_000
# The ATSPANF1 runtime reserves this slot for all overflow threads.
SHARED_SLOT = 255


def union(intervals):
    rows = []
    for lo, hi in sorted(intervals):
        if hi <= lo:
            continue
        if rows and lo <= rows[-1][1]:
            rows[-1][1] = max(rows[-1][1], hi)
        else:
            rows.append([lo, hi])
    return rows


def duration(rows):
    return sum(hi-lo for lo, hi in rows)


def intersection_duration(left, right):
    """Intersect sorted, disjoint unions in one shared process clock."""
    i = j = total = 0
    while i < len(left) and j < len(right):
        total += max(0, min(left[i][1], right[j][1])-max(left[i][0], right[j][0]))
        if left[i][1] <= right[j][1]:
            i += 1
        else:
            j += 1
    return total


def synchronization(processes, window):
    if window is None:
        return dict(status='not measured', reason='explicit analysis window required', processes=[])
    output = []
    for process in processes:
        spans = process['spans']
        loads = [s for s in spans if s['label'] == 'store.load']
        if not loads:
            continue
        by_slot = defaultdict(list)
        excluded = Counter()
        for index, row in enumerate(loads):
            if row['end_ns'] <= window[0] or row['start_ns'] >= window[1]:
                continue
            if row['slot'] == SHARED_SLOT:
                excluded['shared_slot_load'] += 1
                continue
            if row.get('flag') or type(row.get('depth')) is not int:
                excluded['load_flag_or_missing_depth'] += 1
                continue
            by_slot[row['slot']].append((row['start_ns'], index))
        indexes = {}
        ambiguous = {}
        for slot, rows in by_slot.items():
            rows.sort()
            groups = []
            for lo, index in rows:
                hi = loads[index]['end_ns']
                if hi <= lo:
                    excluded['invalid_load_interval'] += 1
                    continue
                if groups and lo < groups[-1][1]:
                    groups[-1][1] = max(groups[-1][1], hi)
                    groups[-1][2].append(index)
                else:
                    groups.append([lo, hi, [index]])
            usable = [(lo, indices[0]) for lo, _, indices in groups if len(indices) == 1]
            uncertain = [(lo, hi) for lo, hi, indices in groups if len(indices) > 1]
            excluded['load_overlaps_same_thread_load'] += sum(len(ids) for _, _, ids in groups if len(ids) > 1)
            indexes[slot] = ([r[0] for r in usable], [r[1] for r in usable])
            ambiguous[slot] = ([r[0] for r in uncertain], uncertain)
        children = defaultdict(list)
        selected = []
        for span in spans:
            if span['label'] != 'cuda.event_sync':
                continue
            if span['end_ns'] <= window[0] or span['start_ns'] >= window[1]:
                continue
            if span['slot'] == SHARED_SLOT:
                excluded['shared_slot_sync'] += 1
                continue
            if span.get('flag') or type(span.get('depth')) is not int:
                excluded['sync_flag_or_missing_depth'] += 1
                continue
            starts, intervals = ambiguous.get(span['slot'], ([], []))
            position = bisect_right(starts, span['start_ns'])-1
            if position >= 0 and intervals[position][1] >= span['end_ns']:
                excluded['ambiguous_parent'] += 1
                continue
            starts, indices = indexes.get(span['slot'], ([], []))
            position = bisect_right(starts, span['start_ns'])-1
            index = indices[position] if position >= 0 else None
            if index is None or loads[index]['end_ns'] < span['end_ns'] or loads[index]['depth'] >= span['depth']:
                excluded['no_complete_parent'] += 1
                continue
            children[index].append(span)
            selected.append(span)
        clipped = [(max(s['start_ns'], window[0]), min(s['end_ns'], window[1])) for s in selected]
        sync_union = union(clipped)
        forward_spans = [s for s in spans if s['label'] == 'runner.forward'
                         and s['start_ns'] < window[1] and s['end_ns'] > window[0]]
        forward_flags = Counter(s.get('flag') for s in forward_spans if s.get('flag'))
        usable_forward = [s for s in forward_spans if not s.get('flag') and s['slot'] != SHARED_SLOT]
        forward = union((max(s['start_ns'], window[0]), min(s['end_ns'], window[1])) for s in usable_forward)
        anchors = process.get('observed_anchor_interval_ns')
        decode = process.get('decode_stats', {})
        decode_uncertain = any(decode.get(k) for k in ('error', 'lost_total', 'unwritten', 'truncated', 'corrupt', 'repaired'))
        capture_covers_window = bool(anchors and anchors[0] <= window[0] and anchors[1] >= window[1] and not decode_uncertain)
        forward_shared = sum(s['slot'] == SHARED_SLOT for s in forward_spans)
        forward_known = bool(usable_forward) or (capture_covers_window and not forward_flags and not forward_shared
                                                and 'runner.forward' in process.get('recorded_labels', []))
        sync_known = bool(selected) or (capture_covers_window and not any(excluded.values())
                                       and 'cuda.event_sync' in process.get('recorded_labels', []))
        bounds = []
        for index, events in children.items():
            load = loads[index]
            if load['start_ns'] < window[0] or load['end_ns'] > window[1]:
                excluded['cpu_parent_crosses_window'] += 1
                continue
            wall = load['end_ns']-load['start_ns']
            cpu = load.get('cpu_ns')
            if type(cpu) is not int or not 0 <= cpu <= wall:
                excluded['cpu_missing_or_invalid'] += 1
                continue
            event_ns = duration(union((s['start_ns'], s['end_ns']) for s in events))
            bounds.append((max(0, cpu-(wall-event_ns)), min(cpu, event_ns)))
        total = duration(sync_union)
        overlap = intersection_duration(sync_union, forward) if forward_known else None
        output.append(dict(
            **{k: process.get(k) for k in ('node', 'instance', 'pid', 'dp_rank', 'process_instance')},
            status='observed' if sync_known else 'not measured', window_ns=window,
            observed_nested_sync_calls=len(selected), observed_parent_load_calls=len(children),
            sync_sum_seconds=duration(clipped)/NS if sync_known else None,
            sync_union_seconds=total/NS if sync_known else None,
            sync_with_host_forward_seconds=overlap/NS if sync_known and overlap is not None else None,
            sync_with_host_forward_fraction=overlap/total if sync_known and overlap is not None and total else None,
            cpu_bounded_complete_loads=len(bounds),
            cpu_inside_observed_sync_lower_seconds=sum(b[0] for b in bounds)/NS if bounds else None,
            cpu_inside_observed_sync_upper_seconds=sum(b[1] for b in bounds)/NS if bounds else None,
            excluded={k: v for k, v in excluded.items() if v}, population_sampling='not measured',
            decode_loss_or_error=decode_uncertain, capture_covers_window=capture_covers_window,
            observed_anchor_interval_ns=anchors,
            forward_flag_counts=dict(forward_flags), forward_shared_slot_excluded=forward_shared,
            forward_overlap_observation_incomplete=bool(forward_flags or forward_shared or not capture_covers_window),
            semantics='observed same-process host synchronization and forward-call overlap',
        ))
    return dict(status='observed' if any(p['status'] == 'observed' for p in output) else 'not measured',
                processes=output,
                limitations=[
                    'Association requires one complete same-thread LOAD parent with a shallower call depth.',
                    'Flagged and shared-thread-slot spans are excluded. Same-thread overlapping LOAD groups are excluded conservatively.',
                    'Incomplete recording coverage keeps an absent synchronization observation unavailable. Nonzero values describe observed intervals only.',
                    'Synchronization durations overlap across threads. Their sum is not removable wall time or GPU idle time.',
                    'Host forward overlap does not prove GPU compute occupancy or that future batches have enough ready work.',
                    'CPU bounds use whole-thread CPU time only for complete LOADs inside the window and refer to their observed sync subintervals.',
                    'Event synchronization may include device waiting, runtime work, profiler overhead and GIL reacquisition.',
                    'No stream identity or per-request critical-path dependency is inferred.',
                ])
