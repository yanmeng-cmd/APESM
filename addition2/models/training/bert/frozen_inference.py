"""Restore the effective arithmetic of archived STS-B inference sessions.

This compatibility profile is inference-only. It does not change SFT training,
the multiplier LUT, or the original NPZ artifact.
"""
from training.bert.progressive_lut import apply_saved_params


def restore_historical_stsb(graph, parameters):
    effective = {name: value.copy() for name, value in parameters.items()}
    tail_start = graph.layers - (4 if graph.sentence_encoder else 8)
    ignored = []
    for node, (scale_name, _original, _width) in graph.initial_scales.items():
        tail = any(f'/layer.{i}/' in node for i in range(tail_start, graph.layers))
        if not graph.sentence_encoder and graph.routes[node] in {'pooler', 'classifier'}:
            tail = True
        if not tail and scale_name in effective:
            ignored.append(scale_name)
            effective.pop(scale_name)
    unknown = sorted(set(effective) - set(graph.tensors))
    if unknown:
        raise ValueError(f'Unknown frozen adapter parameters: {unknown}')
    apply_saved_params(graph, effective)
    return {'profile': 'historical_stsb_effective_scales_v1',
            'tail_start_zero_based': tail_start,
            'saved_scales_not_active_in_historical_session': sorted(ignored),
            'applied_parameter_count': len(effective)}
