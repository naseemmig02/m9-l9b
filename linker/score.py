"""Linker P/R/F1 scoring."""
from linker.types import LinkResult, GoldSpan


def score(predictions: list[LinkResult], gold: list[GoldSpan]) -> dict:
    """Compute precision, recall, F1 over (node_id, type_label) tuples.

    Triple-stated methodology (verbatim in lab-spec.md, lab guide page, and
    this docstring):

    - Predictions are filtered to the gold span set (same doc_id, start, end)
      before scoring; predictions on spans absent from gold are dropped.
    - A span is a true positive iff the predicted (node_id, type_label)
      EXACTLY matches gold AND gold is non-NIL.
    - A prediction of a wrong (node_id, type_label) on a non-NIL gold is a
      false positive AND a false negative on that span.
    - A NIL prediction on a non-NIL gold is a false negative only.
    - A non-NIL prediction on a NIL gold is a false positive only.
    - A NIL prediction on a NIL gold is a true negative (not counted in
      precision or recall).
    - Aggregation is macro-average across documents (per-doc P/R/F1 averaged
      with equal weight per doc; docs with no gold spans are skipped).

    Returns {'precision': float, 'recall': float, 'f1': float}.
    """
    # Build gold index: (doc_id, start, end) → GoldSpan
    gold_index = {}
    for g in gold:
        key = (g.doc_id, g.start, g.end)
        gold_index[key] = g
    
    # Filter predictions to only gold spans
    filtered_preds = []
    for p in predictions:
        key = (p.doc_id, p.start, p.end)
        if key in gold_index:
            filtered_preds.append((p, gold_index[key]))
    
    # Group by doc_id
    from collections import defaultdict
    per_doc = defaultdict(list)
    for p, g in filtered_preds:
        per_doc[p.doc_id].append((p, g))
    
    # Compute per-doc metrics
    doc_metrics = []
    for doc_id, spans in per_doc.items():
        tp = 0
        fp = 0
        fn = 0
        for p, g in spans:
            gold_pair = (g.gold_node_id, g.gold_type_label)
            pred_pair = (p.predicted_node_id, p.predicted_type_label)
            gold_is_nil = (g.gold_node_id is None and g.gold_type_label is None)
            pred_is_nil = (p.predicted_node_id is None and p.predicted_type_label is None)
            
            if not gold_is_nil:
                if pred_pair == gold_pair:
                    tp += 1
                else:
                    if not pred_is_nil:
                        fp +=1
                    fn +=1
            else:
                if not pred_is_nil:
                    fp +=1
        
        # Compute precision, recall, f1 for this doc
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
        doc_metrics.append((precision, recall, f1))
    
    # Macro average
    if not doc_metrics:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    avg_precision = sum(p for p, r, f in doc_metrics) / len(doc_metrics)
    avg_recall = sum(r for p, r, f in doc_metrics) / len(doc_metrics)
    avg_f1 = sum(f for p, r, f in doc_metrics) / len(doc_metrics)
    
    return {"precision": avg_precision, "recall": avg_recall, "f1": avg_f1}
