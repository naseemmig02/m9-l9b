"""Disambiguation: pick a single candidate, or abstain (NIL).

Inputs to disambiguate():
  - candidates_ : the list returned by linker.candidates.candidates()
  - ner_label   : the spaCy NER label of the span (e.g., "ORG", "GPE", "FOOD")
  - doc_resolved: the list of LinkResult records already resolved in this
                  document (in document order). Used for co-occurrence
                  signal — a candidate that connects (1 hop in Cypher) to
                  an already-resolved entity is more likely correct.

Required signals (any subset whose combination cleanly resolves the
candidate set, in priority order):
  (a) Length-1 candidate list -> resolved-unique.
  (b) Type compatibility via NER_LABEL_TO_KG_TYPE -> resolved-by-type
      when exactly one candidate matches the allowed labels.
  (c) Hierarchical type compatibility via [:SUBCLASS_OF*0..] -> e.g.,
      a candidate of label :Cuisine resolves when ner_label is "FOOD"
      because :Cuisine is reachable under the type-compatible umbrella.
      reason token = "resolved-by-hierarchy".
  (d) Co-occurrence with doc_resolved entities via 1-hop Cypher MATCH:
      among the surviving candidates, prefer the one with the highest
      neighbour overlap. reason token = "resolved-by-context".
  (e) None of the above resolve -> (None, "nil-no-candidates") when
      candidates_ is empty, else (None, "nil-ambiguous").

Returns: (chosen_candidate_dict_or_None, reason_token).
"""


# NER label -> set of KG labels that are directly type-compatible.
# Learner extends this table for the full evaluation set; two seed entries
# are provided as exemplars.
NER_LABEL_TO_KG_TYPE: dict[str, set[str]] = {
    "PERSON": {"Author"},
    "ORG": {"Author"},
    "GPE": {"Cuisine"},
    "FOOD": {"Ingredient", "Cuisine"},
    "INGREDIENT": {"Ingredient"},
    "TECHNIQUE": {"Technique"}
}


def disambiguate(
    driver,
    candidates_: list[dict],
    ner_label: str,
    doc_resolved: list,
) -> tuple[dict | None, str]:
    """Return (chosen_candidate_or_None, reason_token).

    See the module docstring for the required signals and reason tokens.

    Implementation guidance:
      - Handle the trivial cases first (empty list, length-1 list).
      - Apply the NER_LABEL_TO_KG_TYPE filter. If exactly one candidate
        survives, return it with reason "resolved-by-type".
      - For the hierarchical case, the load-bearing Cypher shape is:
            MATCH (c:Entity {id: $cand_id})
            MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
            RETURN collect(labels(ancestor)) AS ancestor_labels
        Then check whether ancestor labels intersect the type-compatible
        set. The "*0.." length means the candidate itself counts as a
        depth-0 ancestor, so a direct match resolves here too.
      - For co-occurrence, MATCH a 1-hop neighbourhood from each candidate
        and count how many doc_resolved node ids appear in it. Highest
        count wins; ties fall through to "nil-ambiguous".
    """
    # 1. Empty candidates -> return (None, "nil-no-candidates").
    if not candidates_:
        return None, "nil-no-candidates"
    
    # 2. Length-1 candidates -> return (candidates_[0], "resolved-unique").
    if len(candidates_) == 1:
        return candidates_[0], "resolved-unique"
    
    # Get allowed types from NER_LABEL_TO_KG_TYPE
    allowed_types = NER_LABEL_TO_KG_TYPE.get(ner_label, set())
    
    # 3. Apply NER_LABEL_TO_KG_TYPE filter; on exactly one survivor return (survivor, "resolved-by-type").
    filtered_by_type = []
    for cand in candidates_:
        if any(label in allowed_types for label in cand["labels"]):
            filtered_by_type.append(cand)
    if len(filtered_by_type) == 1:
        return filtered_by_type[0], "resolved-by-type"
    
    # 4. Apply hierarchical traversal via [:SUBCLASS_OF*0..] over driver;
    filtered_by_hierarchy = []
    for cand in filtered_by_type if filtered_by_type else candidates_:
        with driver.session() as session:
            result = session.run("""
                MATCH (c:Entity {id: $cand_id})
                MATCH (c)-[:SUBCLASS_OF*0..]->(ancestor:Entity)
                RETURN collect(labels(ancestor)) AS ancestor_labels
            """, cand_id=cand["id"])
            record = result.single()
            if record:
                ancestor_label_sets = record["ancestor_labels"]
                for labels in ancestor_label_sets:
                    if any(label in allowed_types for label in labels):
                        filtered_by_hierarchy.append(cand)
                        break
    if len(filtered_by_hierarchy) == 1:
        return filtered_by_hierarchy[0], "resolved-by-hierarchy"
    
    # 5. Apply co-occurrence ranking against doc_resolved;
    # Collect resolved node ids from doc_resolved
    resolved_node_ids = [r.predicted_node_id for r in doc_resolved if r.predicted_node_id is not None]
    if not resolved_node_ids:
        return None, "nil-ambiguous"
    # For each candidate, count how many resolved nodes are in 1-hop neighbourhood
    candidate_scores = {}
    current_candidates = filtered_by_hierarchy if filtered_by_hierarchy else filtered_by_type if filtered_by_type else candidates_
    for cand in current_candidates:
        with driver.session() as session:
            result = session.run("""
                MATCH (c:Entity {id: $cand_id})
                MATCH (c)--(neighbor:Entity)
                RETURN collect(neighbor.id) AS neighbor_ids
            """, cand_id=cand["id"])
            record = result.single()
            neighbor_ids = record["neighbor_ids"] if record else []
            score = sum(1 for nid in resolved_node_ids if nid in neighbor_ids)
            candidate_scores[cand["id"]] = (score, cand)
    # Find max score
    if not candidate_scores:
        return None, "nil-ambiguous"
    max_score = max(score for score, cand in candidate_scores.values())
    # Collect all candidates with max score
    top_candidates = [cand for score, cand in candidate_scores.values() if score == max_score]
    if len(top_candidates) == 1:
        return top_candidates[0], "resolved-by-context"
    
    # 6. Otherwise return (None, "nil-ambiguous").
    return None, "nil-ambiguous"
