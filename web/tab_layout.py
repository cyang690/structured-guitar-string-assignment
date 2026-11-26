"""Lossless display cells for predicted TAB, including same-string conflicts."""
from collections import OrderedDict


def tab_cells(events: list[dict], predictions: list[dict]) -> list[dict]:
    """Keep every note; combine conflicting frets instead of overwriting them."""
    if len(events) != len(predictions):
        raise ValueError("events and predictions length mismatch")
    cells = OrderedDict()
    for i, (event, pred) in enumerate(zip(events, predictions)):
        string = int(pred["pred_string"])
        if string not in range(6):
            continue
        group = int(event.get("chord_group", i))
        cell = cells.setdefault((group, string), {
            "group": group, "string": string, "onset": float(event["onset"]),
            "frets": [], "indices": [], "intervals": [],
        })
        onset = float(event["onset"])
        cell["onset"] = min(cell["onset"], onset)
        cell["frets"].append(int(pred["pred_fret"]))
        cell["indices"].append(i)
        cell["intervals"].append([onset, onset + float(event["duration"])])
    for cell in cells.values():
        cell["conflict"] = len(cell["frets"]) > 1
        cell["label"] = "/".join(str(fret) for fret in cell["frets"])
    return list(cells.values())
