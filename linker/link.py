"""Linker orchestrator.

Wires candidates() -> disambiguate() into one pass over the NER spans of
a document, producing one LinkResult per span.
"""
from linker.candidates import candidates
from linker.disambiguate import disambiguate
from linker.types import LinkResult


def link(
    driver,
    doc_id: str,
    text: str,
    ner_spans: list[tuple[int, int, str, str]],
) -> list[LinkResult]:
    """Orchestrate the linker pipeline for one document.

    Args:
      driver: an open neo4j.GraphDatabase driver.
      doc_id: identifier of this document (propagated into every LinkResult).
      text: the document text (currently unused inside the function; reserved
        for future context features — keep the parameter in the signature
        because the Integration repo calls link() with it).
      ner_spans: a list of (start, end, surface, ner_label) tuples in
        document order.

    Returns: list[LinkResult], one per input span, in the same order.

    Iterate in document order so that doc_resolved grows monotonically and
    the co-occurrence signal builds up as the document is walked.
    """
    results = []
    doc_resolved = []
    for start, end, surface, ner_label in ner_spans:
        candidates_list = candidates(driver, surface)
        chosen_candidate, reason = disambiguate(driver, candidates_list, ner_label, doc_resolved)
        predicted_node_id = chosen_candidate["id"] if chosen_candidate else None
        predicted_type_label = chosen_candidate["labels"][0] if chosen_candidate else None
        link_result = LinkResult(
            doc_id=doc_id,
            start=start,
            end=end,
            surface=surface,
            predicted_node_id=predicted_node_id,
            predicted_type_label=predicted_type_label,
            reason=reason
        )
        results.append(link_result)
        doc_resolved.append(link_result)
    return results
