"""
ui/batch_proposer.py — Batch proposal algorithm for B3 Step 3.

Pure logic, no Streamlit imports. Takes extracted papers and proposes
synthesis batches using extraction-data-driven grouping.

Strategy hierarchy:
  Level 1: Review vs. Primary (always automatic)
  Level 2A: Year-based splitting (for reviews, and fallback)
  Level 2B: Gene-variant splitting (for genetics corpora with >50% coverage)
  Level 2C: Extraction-field analysis (for non-genetics corpora)
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Optional


# ======================================================================
# Constants
# ======================================================================

_MESH_STOPWORDS = {
    'Parkinson Disease', 'Humans', 'Animals',
    'Male', 'Female', 'Adult', 'Aged', 'Middle Aged',
    'Mice', 'Rats',
}

MAJOR_GENES = [
    'LRRK2', 'GBA', 'GBA1', 'SNCA', 'PINK1', 'Parkin',
    'PRKN', 'VPS35', 'DJ-1', 'PARK7', 'MAPT', 'ATP13A2',
]
GENE_PRIORITY = {g: i for i, g in enumerate(MAJOR_GENES)}

GENE_NORMALIZE = {
    'GBA1': 'GBA', 'PRKN': 'Parkin', 'PARK7': 'DJ-1',
    'DJ-1/PARK7': 'DJ-1', 'DJ1': 'DJ-1',
}

RECESSIVE_GENES = {
    'PINK1', 'Parkin', 'PRKN', 'DJ-1', 'PARK7', 'DJ1',
    'VPS35', 'ATP13A2',
}

# Extraction fields to consider for Strategy C (field-based grouping)
CANDIDATE_FIELDS = [
    'methodology_types',
    'observational_design',
    'pathological_process',
    'compound_class',
    'proteins_involved',
    'species',
    'mechanism_of_action',
]


# ======================================================================
# Level 1 — Review vs Primary (always automatic)
# ======================================================================

def _level1_split(papers: list[dict]) -> dict[str, list]:
    """Split by extraction template type. Non-negotiable."""
    reviews = [p for p in papers if p['methodology'] == 'review']
    primary = [p for p in papers if p['methodology'] != 'review']
    return {'review': reviews, 'primary': primary}


# ======================================================================
# Strategy A — Year-based splitting (for reviews, and fallback)
# ======================================================================

def split_by_year(papers: list[dict], max_batch: int = 50) -> list[dict]:
    """
    Split papers into year-sorted batches under max_batch.
    Merges small remainders (<10) into the last batch.
    """
    sorted_papers = sorted(papers, key=lambda p: p.get('year') or 0)

    if len(sorted_papers) <= max_batch:
        yr = _year_range(sorted_papers)
        return [{'name': yr, 'papers': sorted_papers}]

    batches = []
    current = []
    for paper in sorted_papers:
        current.append(paper)
        if len(current) >= max_batch:
            batches.append({
                'name': _year_range(current),
                'papers': list(current),
            })
            current = []

    if current:
        if len(current) < 10 and batches:
            batches[-1]['papers'].extend(current)
            batches[-1]['name'] = _year_range(batches[-1]['papers'])
        else:
            batches.append({
                'name': _year_range(current),
                'papers': list(current),
            })
    return batches


# ======================================================================
# Strategy B — Gene-variant splitting (for genetics corpora)
# ======================================================================

def split_by_gene_variant(papers: list[dict], max_batch: int = 50) -> list[dict]:
    """
    Group papers by their dominant gene variant from extraction data.

    1. Parse gene_variant field (array or string)
    2. Strip 'other'
    3. 1 real gene → that gene's batch
    4. 2 real genes → highest-priority gene
    5. 3+ or 0 real genes → 'Multi-gene / Architecture'
    6. Recessive genes (PINK1/Parkin/DJ-1/VPS35/ATP13A2) merge into one group
    7. Size balancing: split large groups by year, merge small into Multi-gene
    """
    gene_groups = defaultdict(list)

    for paper in papers:
        ext = paper.get('extraction') or {}
        genes_raw = ext.get('gene_variant', [])
        if isinstance(genes_raw, str):
            genes_raw = [genes_raw] if genes_raw not in ('null', 'None', '') else []
        if not isinstance(genes_raw, list):
            genes_raw = []

        real_genes = []
        for g in genes_raw:
            if not g or g.lower() in ('other', 'null', 'none', 'n/a'):
                continue
            normalized = GENE_NORMALIZE.get(g, g)
            real_genes.append(normalized)

        if len(real_genes) == 0 or len(real_genes) >= 3:
            gene_groups['Multi-gene / Architecture'].append(paper)
        elif len(real_genes) == 1:
            gene = real_genes[0]
            if gene in RECESSIVE_GENES:
                gene_groups['Recessive (PINK1/Parkin/DJ-1)'].append(paper)
            else:
                gene_groups[gene].append(paper)
        elif len(real_genes) == 2:
            sorted_genes = sorted(
                real_genes, key=lambda g: GENE_PRIORITY.get(g, 99))
            primary_gene = sorted_genes[0]
            if primary_gene in RECESSIVE_GENES:
                gene_groups['Recessive (PINK1/Parkin/DJ-1)'].append(paper)
            else:
                gene_groups[primary_gene].append(paper)

    # Size balancing
    batches = []
    for gene_name, group in gene_groups.items():
        if len(group) > max_batch:
            sub_batches = split_by_year(group, max_batch)
            for sb in sub_batches:
                sb['name'] = f"{gene_name} ({sb['name']})"
            batches.extend(sub_batches)
        elif len(group) < 10:
            batches.append({
                'name': gene_name, 'papers': group, '_merge': True,
            })
        else:
            batches.append({'name': gene_name, 'papers': group})

    # Merge small batches into Multi-gene / Architecture
    merged = []
    multi = None
    for b in batches:
        if b['name'] == 'Multi-gene / Architecture' and not b.get('_merge'):
            multi = b
        elif b.get('_merge'):
            if multi is None:
                multi = {'name': 'Multi-gene / Architecture', 'papers': []}
            multi['papers'].extend(b['papers'])
        else:
            merged.append(b)
    if multi:
        if len(multi['papers']) > max_batch:
            sub = split_by_year(multi['papers'], max_batch)
            for sb in sub:
                sb['name'] = f"Multi-gene / Architecture ({sb['name']})"
            merged.extend(sub)
        else:
            merged.append(multi)

    return merged


# ======================================================================
# Strategy C — Extraction-field analysis (non-genetics corpora)
# ======================================================================

def analyze_grouping_fields(papers: list[dict]) -> list[dict]:
    """
    Analyze extraction fields to find the best grouping dimension.

    Returns top scoring fields with their distributions, sorted by score.
    Each entry: {field, coverage, balance, score, distribution}.
    """
    results = []
    n = len(papers)
    if n == 0:
        return results

    for field in CANDIDATE_FIELDS:
        values = []
        for p in papers:
            ext = p.get('extraction') or {}
            val = ext.get(field)
            if val is None:
                continue
            if isinstance(val, list):
                for v in val:
                    if v and str(v).lower() not in ('other', 'null', 'none', 'n/a'):
                        values.append(str(v))
            elif str(val).lower() not in ('other', 'null', 'none', 'n/a', ''):
                values.append(str(val))

        if not values:
            continue

        # Papers with at least one value
        papers_with_val = set()
        for p in papers:
            ext = p.get('extraction') or {}
            val = ext.get(field)
            if val and val not in (None, [], '', 'null', 'None'):
                papers_with_val.add(p['pmid'])

        coverage = len(papers_with_val) / n
        if coverage < 0.3:
            continue

        # Count distinct values and compute entropy
        counter = Counter(values)
        distinct = len(counter)
        if distinct < 2:
            continue

        total = sum(counter.values())
        entropy = -sum(
            (c / total) * math.log2(c / total) for c in counter.values()
        )
        max_entropy = math.log2(distinct) if distinct > 1 else 1
        balance = entropy / max_entropy if max_entropy > 0 else 0

        score = coverage * balance

        results.append({
            'field': field,
            'coverage': round(coverage, 2),
            'balance': round(balance, 2),
            'score': round(score, 3),
            'distribution': dict(counter.most_common(10)),
            'distinct_values': distinct,
        })

    results.sort(key=lambda r: r['score'], reverse=True)
    return results[:3]


def split_by_field(
    papers: list[dict], field: str, max_batch: int = 50,
) -> list[dict]:
    """Group papers by a specific extraction field value."""
    groups = defaultdict(list)
    for p in papers:
        ext = p.get('extraction') or {}
        val = ext.get(field)
        if isinstance(val, list):
            # Use first non-trivial value
            assigned = False
            for v in val:
                if v and str(v).lower() not in ('other', 'null', 'none', 'n/a'):
                    groups[str(v)].append(p)
                    assigned = True
                    break
            if not assigned:
                groups['Other'].append(p)
        elif val and str(val).lower() not in ('other', 'null', 'none', 'n/a', ''):
            groups[str(val)].append(p)
        else:
            groups['Other'].append(p)

    batches = []
    for name, group in groups.items():
        if len(group) > max_batch:
            sub = split_by_year(group, max_batch)
            for sb in sub:
                sb['name'] = f"{name} ({sb['name']})"
            batches.extend(sub)
        elif len(group) < 10:
            batches.append({'name': name, 'papers': group, '_merge': True})
        else:
            batches.append({'name': name, 'papers': group})

    # Merge small batches into 'Other'
    merged = []
    other = None
    for b in batches:
        if b['name'] == 'Other' and not b.get('_merge'):
            other = b
        elif b.get('_merge'):
            if other is None:
                other = {'name': 'Other', 'papers': []}
            other['papers'].extend(b['papers'])
        else:
            merged.append(b)
    if other:
        if len(other['papers']) > max_batch:
            sub = split_by_year(other['papers'], max_batch)
            for sb in sub:
                sb['name'] = f"Other ({sb['name']})"
            merged.extend(sub)
        elif other['papers']:
            merged.append(other)

    return merged


# ======================================================================
# Strategy selection + main entry point
# ======================================================================

def _detect_gene_coverage(papers: list[dict]) -> float:
    """Fraction of primary papers with useful gene_variant data."""
    if not papers:
        return 0.0
    has_genes = 0
    for p in papers:
        ext = p.get('extraction') or {}
        gv = ext.get('gene_variant')
        if gv and gv not in (None, 'null', 'None', [], ['other'], ''):
            if isinstance(gv, list):
                real = [g for g in gv if g and g.lower() not in ('other', 'null', 'none')]
                if real:
                    has_genes += 1
            else:
                has_genes += 1
    return has_genes / len(papers)


def propose_batches(
    conn,
    corpus_id: int,
    max_batch: int = 50,
) -> list[dict]:
    """
    Propose synthesis batches for a corpus using extraction-data-driven
    grouping.

    Returns list of batch dicts ready for user review/editing:
      - label: str
      - method: 'review' | 'primary'
      - pmids: list[int]
      - split_basis: str
      - year_range: str
      - top_mesh: list[str]
      - finding_counts: dict
      - paper_count: int
    """
    # ------------------------------------------------------------------
    # Fetch extracted papers
    # ------------------------------------------------------------------
    with conn.cursor() as cur:
        cur.execute("""
            SELECT e.pmid, e.extraction, cp.methodology, p.year, p.title
            FROM reviews.extractions e
            JOIN reviews.corpus_papers cp
                ON cp.pmid = e.pmid AND cp.corpus_id = e.corpus_id
            JOIN pubmed.papers p ON p.pmid = e.pmid::text
            WHERE e.corpus_id = %s
              AND NOT COALESCE(e.extraction_failed, FALSE)
              AND NOT COALESCE(cp.manually_excluded, FALSE)
        """, (corpus_id,))
        rows = cur.fetchall()

    papers = []
    for row in rows:
        papers.append({
            'pmid': int(row[0]),
            'extraction': row[1] if isinstance(row[1], dict) else {},
            'methodology': row[2] or 'primary',
            'year': row[3],
            'title': row[4],
        })

    # ------------------------------------------------------------------
    # Level 1: Review / Primary split (always)
    # ------------------------------------------------------------------
    groups = _level1_split(papers)
    batches = []

    # ------------------------------------------------------------------
    # Review batches — always split by year if > max_batch
    # ------------------------------------------------------------------
    if groups['review']:
        review_batches = split_by_year(groups['review'], max_batch)
        for rb in review_batches:
            batches.append(_make_batch(
                conn,
                f"Reviews {rb['name']}" if len(review_batches) > 1 else 'Reviews',
                'review', rb['papers'],
                split_basis='year' if len(review_batches) > 1 else 'all reviews',
            ))

    # ------------------------------------------------------------------
    # Primary batches — strategy selection
    # ------------------------------------------------------------------
    if groups['primary']:
        primary = groups['primary']
        gene_coverage = _detect_gene_coverage(primary)

        if gene_coverage > 0.5:
            # Strategy B: gene-variant grouping
            primary_batches = split_by_gene_variant(primary, max_batch)
            criterion = 'gene_variant'
        else:
            # Strategy C: check extraction field analysis
            field_analysis = analyze_grouping_fields(primary)
            if field_analysis and field_analysis[0]['score'] > 0.3:
                best_field = field_analysis[0]['field']
                primary_batches = split_by_field(primary, best_field, max_batch)
                criterion = best_field
            else:
                # Fallback: year-based splitting
                primary_batches = split_by_year(primary, max_batch)
                criterion = 'year'

        for pb in primary_batches:
            batches.append(_make_batch(
                conn, pb['name'], 'primary', pb['papers'],
                split_basis=criterion,
            ))

    # ------------------------------------------------------------------
    # Enforce hard cap (60 papers per batch)
    # ------------------------------------------------------------------
    final = []
    for batch in batches:
        if len(batch['pmids']) > 60:
            papers_in_batch = [
                p for p in papers if p['pmid'] in set(batch['pmids'])
            ]
            for sub in split_by_year(papers_in_batch, 60):
                yr = _year_range(sub['papers'])
                final.append(_make_batch(
                    conn, f"{batch['label']} ({yr})",
                    batch['method'], sub['papers'],
                    split_basis=batch['split_basis'],
                ))
        else:
            final.append(batch)

    # ------------------------------------------------------------------
    # Sort: reviews first, then primary by label
    # ------------------------------------------------------------------
    reviews_out = [b for b in final if b['method'] == 'review']
    primary_out = sorted(
        [b for b in final if b['method'] == 'primary'],
        key=lambda b: b['label'],
    )
    return reviews_out + primary_out


# ======================================================================
# Helpers
# ======================================================================

def _make_batch(
    conn, label: str, method: str, papers: list[dict],
    split_basis: str,
) -> dict:
    """Build a batch dict from a list of paper dicts."""
    pmids = [p['pmid'] for p in papers]
    return {
        'label': label,
        'method': method,
        'pmids': pmids,
        'year_range': _year_range(papers),
        'top_mesh': _get_top_mesh(conn, pmids),
        'finding_counts': _count_findings(papers),
        'split_basis': split_basis,
        'paper_count': len(pmids),
    }


def _year_range(papers: list[dict]) -> str:
    """Return 'YYYY–YYYY' string for a list of papers."""
    years = [p['year'] for p in papers if p.get('year')]
    if not years:
        return '?–?'
    mn, mx = min(years), max(years)
    return f"{mn}–{mx}" if mn != mx else str(mn)


def _get_top_mesh(conn, pmids: list[int], n: int = 5) -> list[str]:
    """Get top N MeSH descriptors for a set of PMIDs."""
    if not pmids:
        return []
    with conn.cursor() as cur:
        cur.execute("""
            SELECT descriptor, COUNT(*) AS n
            FROM pubmed.mesh
            WHERE pmid = ANY(%s::text[])
              AND descriptor != ALL(%s::text[])
            GROUP BY descriptor
            ORDER BY n DESC
            LIMIT %s
        """, ([str(p) for p in pmids], list(_MESH_STOPWORDS), n))
        return [row[0] for row in cur.fetchall()]


def _count_findings(papers: list[dict]) -> dict:
    """Count finding directions from extraction data."""
    counts = {'positive': 0, 'negative': 0, 'mixed': 0, 'unclassified': 0}
    for p in papers:
        ext = p.get('extraction') or {}
        ft = ext.get('finding_type') or ext.get('relevance', '')
        if ft in ('positive', 'neuroprotective', 'high', 'medium'):
            counts['positive'] += 1
        elif ft in ('negative', 'null', 'not_relevant'):
            counts['negative'] += 1
        elif ft in ('mixed',):
            counts['mixed'] += 1
        else:
            counts['unclassified'] += 1
    return counts


def get_cluster_label(
    conn, cluster_id: Optional[int], pmids: list[int] | None = None,
) -> str:
    """Get a human-readable label for a cluster from its top terms."""
    if cluster_id is None:
        if pmids:
            top_mesh = _get_top_mesh(conn, pmids, n=3)
            if top_mesh:
                return ' + '.join(top_mesh)
        return 'Miscellaneous'
    with conn.cursor() as cur:
        cur.execute(
            "SELECT terms FROM ops.mesh_clusters WHERE cluster_id = %s",
            (cluster_id,))
        row = cur.fetchone()
        if row and row[0]:
            return ' + '.join(row[0][:3])
    return f'Cluster {cluster_id}'


def merge_small_batches(batches: list[dict], min_size: int = 10) -> list[dict]:
    """Merge batches with fewer than min_size papers into nearest neighbor."""
    if len(batches) <= 1:
        return batches

    changed = True
    while changed:
        changed = False
        small_idx = None
        for i, b in enumerate(batches):
            if len(b['pmids']) < min_size:
                small_idx = i
                break
        if small_idx is None:
            break

        small = batches[small_idx]
        small_mesh = set(small.get('top_mesh', []))
        best_idx = None
        best_overlap = -1

        for j, other in enumerate(batches):
            if j == small_idx:
                continue
            overlap = len(small_mesh & set(other.get('top_mesh', [])))
            if overlap > best_overlap or (
                overlap == best_overlap and best_idx is not None
                and len(batches[j]['pmids']) < len(batches[best_idx]['pmids'])
            ):
                best_overlap = overlap
                best_idx = j

        if best_idx is None:
            break

        target = batches[best_idx]
        target['pmids'] = target['pmids'] + small['pmids']
        target['paper_count'] = len(target['pmids'])
        target['year_range'] = _merge_year_ranges(
            target['year_range'], small['year_range'])
        target['label'] = _merge_labels(target['label'], small['label'])
        for k in small.get('finding_counts', {}):
            target.setdefault('finding_counts', {})[k] = (
                target.get('finding_counts', {}).get(k, 0)
                + small.get('finding_counts', {}).get(k, 0))
        merged_mesh = list(dict.fromkeys(
            target.get('top_mesh', []) + small.get('top_mesh', [])))
        target['top_mesh'] = merged_mesh[:5]
        target['split_basis'] = 'merged'

        batches.pop(small_idx)
        changed = True

    return batches


def _merge_year_ranges(yr1: str, yr2: str) -> str:
    """Combine two year range strings."""
    all_years = []
    for yr in (yr1, yr2):
        for part in yr.replace('?', '').split('–'):
            part = part.strip()
            if part.isdigit():
                all_years.append(int(part))
    if all_years:
        return f"{min(all_years)}–{max(all_years)}"
    return '?–?'


def _merge_labels(label1: str, label2: str) -> str:
    """Combine two batch labels."""
    base = label1.replace(' (merged)', '')
    combined = f"{base} + {label2}"
    if len(combined) > 80:
        short1 = base.split(' + ')[0].split(':')[-1].strip()
        short2 = label2.split(' + ')[0].split(':')[-1].strip()
        return f"{short1} + {short2} (merged)"
    return combined


# ======================================================================
# Batch persistence (save confirmed batches to DB)
# ======================================================================

def save_batches_to_db(
    conn, corpus_id: int, batches: list[dict],
) -> list[int]:
    """
    Save confirmed batches to synthesis_batches + batch_papers.
    Returns list of batch_ids.
    """
    batch_ids = []
    with conn.cursor() as cur:
        # Clear any existing proposed batches for this corpus
        cur.execute("""
            DELETE FROM reviews.synthesis_batches WHERE corpus_id = %s
        """, (corpus_id,))

        for i, batch in enumerate(batches):
            cur.execute("""
                INSERT INTO reviews.synthesis_batches
                    (corpus_id, name, batch_type, split_criterion,
                     paper_count, status, sort_order)
                VALUES (%s, %s, %s, %s, %s, 'confirmed', %s)
                RETURNING batch_id
            """, (
                corpus_id, batch['label'], batch['method'],
                batch.get('split_basis'), len(batch['pmids']), i,
            ))
            batch_id = cur.fetchone()[0]
            batch_ids.append(batch_id)

            # Insert paper assignments
            if batch['pmids']:
                values = [(batch_id, pmid) for pmid in batch['pmids']]
                cur.executemany("""
                    INSERT INTO reviews.batch_papers (batch_id, pmid)
                    VALUES (%s, %s)
                    ON CONFLICT DO NOTHING
                """, values)

        conn.commit()
    return batch_ids
