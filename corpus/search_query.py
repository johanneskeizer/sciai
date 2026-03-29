"""
Advanced Search Query Builder for SciAI Corpus

Supports:
- Field-specific search (title, abstract, fulltext, mesh)
- Boolean operators (AND, OR) between fields
- Configurable weight factors for ranking
- PostgreSQL full-text search with tsvector/tsquery
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Dict, Any, Optional, Tuple, Set


class SearchField(Enum):
    """Available search fields."""
    TITLE = "title"
    ABSTRACT = "abstract"
    FULLTEXT = "fulltext"
    MESH = "mesh"
    ANY = "any"  # Search all text fields


class BooleanOp(Enum):
    """Boolean operators for combining field conditions."""
    AND = "AND"
    OR = "OR"


@dataclass
class FieldQuery:
    """A query term targeting a specific field."""
    field: SearchField
    terms: List[str]  # Keywords or phrases
    operator: BooleanOp = BooleanOp.AND  # How to combine terms within this field
    negate: bool = False  # NOT operator

    def __post_init__(self):
        # Clean and normalize terms
        self.terms = [t.strip() for t in self.terms if t.strip()]


@dataclass
class SearchQuery:
    """
    A complete search query with multiple field conditions.

    Example usage:
        query = SearchQuery()
        query.add_field(SearchField.TITLE, ["parkinson", "disease"], BooleanOp.AND)
        query.add_field(SearchField.ABSTRACT, ["neuroprotection"], BooleanOp.AND)
        query.set_field_operator(BooleanOp.AND)  # Title AND Abstract conditions

        sql, params = query.build_sql()

    Year filter:
        query.set_year(2026)  # Filter by exact year
        query.set_year_range(2020, 2026)  # Filter by year range
    """
    field_queries: List[FieldQuery] = field(default_factory=list)
    field_operator: BooleanOp = BooleanOp.AND  # How to combine different field conditions

    # Year filter (metadata, not text search)
    year_exact: Optional[int] = None  # Filter by exact year
    year_from: Optional[int] = None   # Filter by year range start
    year_to: Optional[int] = None     # Filter by year range end

    # Weight factors for ranking (higher = more important)
    weights: Dict[SearchField, float] = field(default_factory=lambda: {
        SearchField.TITLE: 4.0,
        SearchField.ABSTRACT: 2.0,
        SearchField.FULLTEXT: 1.0,
        SearchField.MESH: 3.0,
        SearchField.ANY: 1.0,
    })

    def set_year(self, year: int) -> 'SearchQuery':
        """Set exact year filter."""
        self.year_exact = year
        return self

    def set_year_range(self, year_from: int = None, year_to: int = None) -> 'SearchQuery':
        """Set year range filter."""
        self.year_from = year_from
        self.year_to = year_to
        return self

    def add_field(
        self,
        search_field: SearchField,
        terms: List[str],
        operator: BooleanOp = BooleanOp.AND,
        negate: bool = False
    ) -> 'SearchQuery':
        """Add a field query condition."""
        if terms:
            self.field_queries.append(FieldQuery(
                field=search_field,
                terms=terms,
                operator=operator,
                negate=negate
            ))
        return self

    def set_field_operator(self, operator: BooleanOp) -> 'SearchQuery':
        """Set how field conditions are combined (AND/OR)."""
        self.field_operator = operator
        return self

    def set_weight(self, search_field: SearchField, weight: float) -> 'SearchQuery':
        """Set weight factor for a field."""
        self.weights[search_field] = weight
        return self

    def build_sql(self, use_fts: bool = True) -> Tuple[str, List[Any]]:
        """
        Build SQL query with ranking.

        Args:
            use_fts: Use PostgreSQL full-text search (tsvector/tsquery).
                     If False, falls back to LIKE-based search.

        Returns:
            Tuple of (sql_query, params)
        """
        # Allow year-only queries (no field_queries but has year filter)
        has_year_filter = self.year_exact is not None or self.year_from is not None or self.year_to is not None
        if not self.field_queries and not has_year_filter:
            return "", []

        if use_fts:
            return self._build_fts_sql()
        else:
            return self._build_like_sql()

    def _build_fts_sql(self) -> Tuple[str, List[Any]]:
        """Build PostgreSQL full-text search query with ts_rank."""
        conditions = []
        rank_expressions = []
        params = []
        param_idx = 1

        for fq in self.field_queries:
            field_cond, field_rank, field_params, param_idx = self._build_field_fts(
                fq, param_idx
            )
            if field_cond:
                if fq.negate:
                    conditions.append(f"NOT ({field_cond})")
                else:
                    conditions.append(f"({field_cond})")
                if field_rank and not fq.negate:
                    rank_expressions.append(field_rank)
                params.extend(field_params)

        if not conditions:
            # If only year filter, still need valid query
            if self.year_exact is not None or self.year_from is not None or self.year_to is not None:
                where_clause = "1=1"
            else:
                return "", []
        else:
            # Combine conditions
            joiner = f" {self.field_operator.value} "
            where_clause = joiner.join(conditions)

        # Add year filter conditions
        year_conditions = []
        if self.year_exact is not None:
            year_conditions.append("year = %s")
            params.append(self.year_exact)
        else:
            if self.year_from is not None:
                year_conditions.append("year >= %s")
                params.append(self.year_from)
            if self.year_to is not None:
                year_conditions.append("year <= %s")
                params.append(self.year_to)

        if year_conditions:
            where_clause = f"({where_clause}) AND " + " AND ".join(year_conditions)

        # Build rank expression
        if rank_expressions:
            rank_expr = " + ".join(rank_expressions)
        else:
            rank_expr = "0"

        # Full query with ranking
        sql = f"""
            SELECT pmid, ({rank_expr}) as rank_score
            FROM pubmed.papers p
            WHERE {where_clause}
            ORDER BY rank_score DESC
        """

        return sql, params

    def _build_field_fts(
        self,
        fq: FieldQuery,
        param_idx: int
    ) -> Tuple[str, str, List[Any], int]:
        """Build FTS condition and rank expression for a single field."""
        conditions = []
        rank_parts = []
        params = []

        weight = self.weights.get(fq.field, 1.0)

        for term in fq.terms:
            # Convert term to tsquery format
            tsquery = self._term_to_tsquery(term)

            # Use %s for psycopg parameter placeholders
            # Note: each %s needs its own parameter value
            if fq.field == SearchField.TITLE:
                cond = "to_tsvector('english', COALESCE(title, '')) @@ to_tsquery('english', %s)"
                rank = f"{weight} * ts_rank(to_tsvector('english', COALESCE(title, '')), to_tsquery('english', %s))"
                param_count = 2  # One for cond, one for rank
            elif fq.field == SearchField.ABSTRACT:
                cond = "to_tsvector('english', COALESCE(abstract, '')) @@ to_tsquery('english', %s)"
                rank = f"{weight} * ts_rank(to_tsvector('english', COALESCE(abstract, '')), to_tsquery('english', %s))"
                param_count = 2
            elif fq.field == SearchField.MESH:
                # MeSH terms are in a separate table
                cond = """EXISTS (
                    SELECT 1 FROM pubmed.mesh m
                    WHERE m.pmid = p.pmid
                    AND to_tsvector('english', COALESCE(m.descriptor, '')) @@ to_tsquery('english', %s)
                )"""
                rank = f"{weight}"  # Binary match for MeSH (no %s in rank)
                param_count = 1
            elif fq.field == SearchField.FULLTEXT:
                # Fulltext is in chunks table or combined
                cond = """(
                    to_tsvector('english', COALESCE(title, '') || ' ' || COALESCE(abstract, ''))
                    @@ to_tsquery('english', %s)
                )"""
                rank = f"{weight} * ts_rank(to_tsvector('english', COALESCE(title, '') || ' ' || COALESCE(abstract, '')), to_tsquery('english', %s))"
                param_count = 2
            else:  # ANY - search title and abstract
                cond = """(
                    to_tsvector('english', COALESCE(title, '')) @@ to_tsquery('english', %s)
                    OR to_tsvector('english', COALESCE(abstract, '')) @@ to_tsquery('english', %s)
                )"""
                rank = f"""(
                    {self.weights[SearchField.TITLE]} * ts_rank(to_tsvector('english', COALESCE(title, '')), to_tsquery('english', %s)) +
                    {self.weights[SearchField.ABSTRACT]} * ts_rank(to_tsvector('english', COALESCE(abstract, '')), to_tsquery('english', %s))
                )"""
                param_count = 4  # 2 in cond + 2 in rank

            conditions.append(cond)
            rank_parts.append(rank)

            # Add parameter for each %s placeholder
            for _ in range(param_count):
                params.append(tsquery)
            param_idx += 1

        # Combine conditions within field
        joiner = f" {fq.operator.value} "
        field_cond = joiner.join(conditions) if conditions else ""

        # Sum ranks for this field
        field_rank = " + ".join(rank_parts) if rank_parts else ""

        return field_cond, field_rank, params, param_idx

    def _build_like_sql(self) -> Tuple[str, List[Any]]:
        """Build LIKE-based SQL query (fallback, no ranking)."""
        conditions = []
        params = []

        for fq in self.field_queries:
            field_conds = []

            for term in fq.terms:
                # Strip surrounding quotes from phrases
                clean_term = term.strip('"').strip("'")
                pattern = f"%{clean_term.lower()}%"

                if fq.field == SearchField.TITLE:
                    field_conds.append("LOWER(title) LIKE %s")
                    params.append(pattern)
                elif fq.field == SearchField.ABSTRACT:
                    field_conds.append("LOWER(abstract) LIKE %s")
                    params.append(pattern)
                elif fq.field == SearchField.MESH:
                    field_conds.append("""EXISTS (
                        SELECT 1 FROM pubmed.mesh m
                        WHERE m.pmid = p.pmid
                        AND LOWER(m.descriptor) LIKE %s
                    )""")
                    params.append(pattern)
                elif fq.field == SearchField.FULLTEXT:
                    field_conds.append("(LOWER(title) LIKE %s OR LOWER(abstract) LIKE %s)")
                    params.extend([pattern, pattern])
                else:  # ANY
                    field_conds.append("(LOWER(title) LIKE %s OR LOWER(abstract) LIKE %s)")
                    params.extend([pattern, pattern])

            if field_conds:
                joiner = f" {fq.operator.value} "
                combined = joiner.join(field_conds)
                if fq.negate:
                    conditions.append(f"NOT ({combined})")
                else:
                    conditions.append(f"({combined})")

        if not conditions:
            # If only year filter, still need to return valid query
            if self.year_exact is not None or self.year_from is not None or self.year_to is not None:
                where_clause = "1=1"  # Base condition for year-only queries
            else:
                return "", []
        else:
            joiner = f" {self.field_operator.value} "
            where_clause = joiner.join(conditions)

        # Add year filter conditions
        year_conditions = []
        if self.year_exact is not None:
            year_conditions.append("year = %s")
            params.append(self.year_exact)
        else:
            if self.year_from is not None:
                year_conditions.append("year >= %s")
                params.append(self.year_from)
            if self.year_to is not None:
                year_conditions.append("year <= %s")
                params.append(self.year_to)

        if year_conditions:
            where_clause = f"({where_clause}) AND " + " AND ".join(year_conditions)

        sql = f"""
            SELECT pmid, 1.0 as rank_score
            FROM pubmed.papers p
            WHERE {where_clause}
        """

        return sql, params

    def _term_to_tsquery(self, term: str) -> str:
        """
        Convert a search term to PostgreSQL tsquery format.

        Handles:
        - Single words: word -> word:*
        - Phrases: "multiple words" -> multiple <-> words
        - Wildcards: word* -> word:*
        """
        term = term.strip()

        # Handle quoted phrase
        if term.startswith('"') and term.endswith('"'):
            phrase = term[1:-1].strip()
            words = phrase.split()
            if len(words) > 1:
                # Phrase search with proximity operator
                return " <-> ".join(words)
            elif words:
                return words[0]
            return ""

        # Handle wildcard
        if term.endswith('*'):
            return f"{term[:-1]}:*"

        # Single word - add prefix matching for flexibility
        # Remove special characters that break tsquery
        clean_term = re.sub(r'[^\w\s-]', '', term)
        if clean_term:
            return f"{clean_term}:*"
        return term


def parse_query_string(query_str: str) -> SearchQuery:
    """
    Parse a query string into a SearchQuery object.

    Syntax:
        field:term           - Search specific field (colon separator)
        field=term           - Search specific field (equals separator)
        field:"phrase"       - Search phrase in field
        term1 AND term2      - Both terms required
        term1 OR term2       - Either term
        NOT term             - Exclude term
        (term1 OR term2)     - Grouping (note: parentheses currently ignored)

    Fields: title, abstract, fulltext, mesh, any (default)

    Year filter (metadata, not text search):
        year:2026            - Papers from exact year 2026
        year:2020-2026       - Papers from 2020 to 2026
        year:>=2020          - Papers from 2020 onwards
        year:<=2025          - Papers up to 2025

    Examples:
        "parkinson AND neuroprotection"
        "title:parkinson AND abstract:dopamine"
        "title:(parkinson OR alzheimer) AND mesh:neuroprotection"
        "(nicotine OR smoking) AND NOT cancer"
        "year:2026"                              - All papers from 2026
        "parkinson AND year:2020-2026"           - Parkinson papers from 2020-2026

    Args:
        query_str: The query string to parse

    Returns:
        SearchQuery object ready to build SQL
    """
    query = SearchQuery()

    if not query_str or not query_str.strip():
        return query

    # Tokenize
    tokens = _tokenize(query_str)
    if not tokens:
        return query

    # Parse into field queries
    current_field = SearchField.ANY
    current_terms = []
    current_op = BooleanOp.AND
    current_negate = False
    field_op = BooleanOp.AND  # Default operator between fields

    i = 0
    while i < len(tokens):
        token = tokens[i]
        token_upper = token.upper()

        # Check for field prefix (supports both : and = as separators)
        # Examples: mesh:"term", mesh="term", title:parkinson, abstract=dopamine
        field_sep = None
        if ':' in token and not token.startswith('"'):
            field_sep = ':'
        elif '=' in token and not token.startswith('"'):
            field_sep = '='

        if field_sep:
            parts = token.split(field_sep, 1)
            field_name = parts[0].lower()
            remainder = parts[1] if len(parts) > 1 else ""

            # Save current field query if we have terms
            if current_terms:
                query.add_field(current_field, current_terms, current_op, current_negate)
                current_terms = []
                current_negate = False

            # Set new field or handle special fields like year
            if field_name == 'year':
                # Year is a special filter, not a text search field
                if remainder:
                    # Parse year value - support formats like year:2026, year:=2026, year:>=2020
                    year_str = remainder.strip().lstrip('=')
                    try:
                        if year_str.startswith('>='):
                            query.set_year_range(year_from=int(year_str[2:]))
                        elif year_str.startswith('<='):
                            query.set_year_range(year_to=int(year_str[2:]))
                        elif year_str.startswith('>'):
                            query.set_year_range(year_from=int(year_str[1:]) + 1)
                        elif year_str.startswith('<'):
                            query.set_year_range(year_to=int(year_str[1:]) - 1)
                        elif '-' in year_str:
                            # Range format: year:2020-2026
                            parts = year_str.split('-')
                            query.set_year_range(int(parts[0]), int(parts[1]))
                        else:
                            query.set_year(int(year_str))
                    except ValueError:
                        pass  # Invalid year format, ignore
                # Don't change current_field, stay on previous field
            elif field_name == 'title':
                current_field = SearchField.TITLE
            elif field_name == 'abstract':
                current_field = SearchField.ABSTRACT
            elif field_name == 'fulltext':
                current_field = SearchField.FULLTEXT
            elif field_name == 'mesh':
                current_field = SearchField.MESH
            else:
                current_field = SearchField.ANY

            # Add remainder as term if present (but not for year: which is handled above)
            if remainder and field_name != 'year':
                current_terms.append(remainder)

        elif token_upper == 'AND':
            current_op = BooleanOp.AND
            field_op = BooleanOp.AND

        elif token_upper == 'OR':
            current_op = BooleanOp.OR
            field_op = BooleanOp.OR

        elif token_upper == 'NOT':
            current_negate = True

        elif token in '()':
            # Handle grouping - for now, just ignore parens
            # A more complete implementation would handle nested groups
            pass

        else:
            # Regular term or quoted phrase
            current_terms.append(token)

        i += 1

    # Add final field query
    if current_terms:
        query.add_field(current_field, current_terms, current_op, current_negate)

    query.set_field_operator(field_op)

    return query


def _tokenize(query_str: str) -> List[str]:
    """Tokenize query string preserving quoted phrases."""
    tokens = []
    i = 0
    query_str = query_str.strip()

    while i < len(query_str):
        # Skip whitespace
        if query_str[i].isspace():
            i += 1
            continue

        # Parentheses
        if query_str[i] in '()':
            tokens.append(query_str[i])
            i += 1
            continue

        # Quoted string
        if query_str[i] == '"':
            end = query_str.find('"', i + 1)
            if end == -1:
                end = len(query_str)
            tokens.append(query_str[i:end + 1])
            i = end + 1
            continue

        # Field=value or field:value pattern (including quoted values)
        # Examples: mesh="term", title:parkinson, abstract="multi word"
        field_match = re.match(r'(\w+)[:=]', query_str[i:], re.UNICODE)
        if field_match:
            field_part = field_match.group()  # e.g., "mesh=" or "title:"
            rest = query_str[i + len(field_part):]

            # Check if followed by quoted string
            if rest.startswith('"'):
                quote_end = rest.find('"', 1)
                if quote_end == -1:
                    quote_end = len(rest)
                value_part = rest[:quote_end + 1]
                tokens.append(field_part + value_part)  # e.g., mesh="Ginkgo Biloba"
                i += len(field_part) + len(value_part)
                continue
            else:
                # Unquoted value - take until whitespace or paren
                # Include >=, <=, >, < for year comparisons and - for ranges
                value_match = re.match(r'[>=<]?[>=<]?[\w\'_*-]+', rest, re.UNICODE)
                if value_match:
                    tokens.append(field_part + value_match.group())
                    i += len(field_part) + len(value_match.group())
                    continue
                else:
                    tokens.append(field_part.rstrip(':='))  # Just the field name
                    i += len(field_match.group()) - 1
                    continue

        # Regular word (not a field pattern)
        match = re.match(r'[\w\'_*-]+', query_str[i:], re.UNICODE)
        if match:
            tokens.append(match.group())
            i += len(match.group())
            continue

        i += 1

    return tokens


# =============================================================================
# AST-Based Boolean Expression Parser (with parenthetical grouping)
# =============================================================================

@dataclass
class ExprNode:
    """Base class for expression tree nodes."""
    pass


@dataclass
class TermNode(ExprNode):
    """A single search term: field="value" or just "term"."""
    field: SearchField
    value: str  # The search term (without quotes)
    negate: bool = False


@dataclass
class BinaryOpNode(ExprNode):
    """Binary operation: left OP right."""
    op: BooleanOp
    left: ExprNode
    right: ExprNode


@dataclass
class YearFilterNode(ExprNode):
    """Year filter node."""
    year_exact: Optional[int] = None
    year_from: Optional[int] = None
    year_to: Optional[int] = None


class BooleanExpressionParser:
    """
    Recursive descent parser for boolean search expressions.

    Grammar:
        expr     -> or_expr
        or_expr  -> and_expr (OR and_expr)*
        and_expr -> unary (AND unary)*
        unary    -> NOT? primary
        primary  -> '(' expr ')' | term
        term     -> field=value | field:value | value

    Operator precedence: NOT > AND > OR
    """

    def __init__(self, tokens: List[str]):
        self.tokens = tokens
        self.pos = 0
        self.year_filter = YearFilterNode()

    def parse(self) -> Optional[ExprNode]:
        """Parse the token stream into an AST."""
        if not self.tokens:
            return None
        result = self._parse_or_expr()
        return result

    def get_year_filter(self) -> YearFilterNode:
        """Get any year filter extracted during parsing."""
        return self.year_filter

    def _current(self) -> Optional[str]:
        if self.pos < len(self.tokens):
            return self.tokens[self.pos]
        return None

    def _advance(self):
        self.pos += 1

    def _parse_or_expr(self) -> Optional[ExprNode]:
        """Parse: and_expr (OR and_expr)*"""
        left = self._parse_and_expr()
        if left is None:
            return None

        while self._current() and self._current().upper() == 'OR':
            self._advance()  # consume OR
            right = self._parse_and_expr()
            if right is None:
                break
            left = BinaryOpNode(BooleanOp.OR, left, right)

        return left

    def _parse_and_expr(self) -> Optional[ExprNode]:
        """Parse: unary (AND unary)*"""
        left = self._parse_unary()
        if left is None:
            return None

        while self._current() and self._current().upper() == 'AND':
            self._advance()  # consume AND
            right = self._parse_unary()
            if right is None:
                break
            left = BinaryOpNode(BooleanOp.AND, left, right)

        return left

    def _parse_unary(self) -> Optional[ExprNode]:
        """Parse: NOT? primary"""
        negate = False
        if self._current() and self._current().upper() == 'NOT':
            negate = True
            self._advance()

        node = self._parse_primary()
        if node and negate and isinstance(node, TermNode):
            node.negate = True
        return node

    def _parse_primary(self) -> Optional[ExprNode]:
        """Parse: '(' expr ')' | term"""
        token = self._current()
        if token is None:
            return None

        # Parenthesized expression
        if token == '(':
            self._advance()  # consume '('
            expr = self._parse_or_expr()
            if self._current() == ')':
                self._advance()  # consume ')'
            return expr

        # Skip closing paren (shouldn't happen in valid input)
        if token == ')':
            return None

        # Skip operators (handled above)
        if token.upper() in ('AND', 'OR', 'NOT'):
            return None

        # Term: field=value or field:value or plain value
        self._advance()
        return self._parse_term(token)

    def _parse_term(self, token: str) -> Optional[ExprNode]:
        """Parse a single term token into a TermNode or YearFilterNode."""
        # Check for field:value or field=value pattern
        field_match = re.match(r'^(\w+)[:=](.*)$', token)
        if field_match:
            field_name = field_match.group(1).lower()
            value = field_match.group(2).strip('"').strip("'")

            # Handle year: as special filter
            if field_name == 'year':
                self._parse_year_value(value)
                return None  # Year filter is stored separately

            # Map field name to SearchField
            field = self._map_field(field_name)
            return TermNode(field, value)

        # Plain term (no field prefix) - searches ANY field
        value = token.strip('"').strip("'")
        return TermNode(SearchField.ANY, value)

    def _map_field(self, name: str) -> SearchField:
        """Map field name string to SearchField enum."""
        mapping = {
            'title': SearchField.TITLE,
            'abstract': SearchField.ABSTRACT,
            'fulltext': SearchField.FULLTEXT,
            'mesh': SearchField.MESH,
            'any': SearchField.ANY,
        }
        return mapping.get(name, SearchField.ANY)

    def _parse_year_value(self, value: str):
        """Parse year filter value."""
        value = value.strip().lstrip('=')
        try:
            if value.startswith('>='):
                self.year_filter.year_from = int(value[2:])
            elif value.startswith('<='):
                self.year_filter.year_to = int(value[2:])
            elif value.startswith('>'):
                self.year_filter.year_from = int(value[1:]) + 1
            elif value.startswith('<'):
                self.year_filter.year_to = int(value[1:]) - 1
            elif '-' in value and not value.startswith('-'):
                parts = value.split('-')
                self.year_filter.year_from = int(parts[0])
                self.year_filter.year_to = int(parts[1])
            else:
                self.year_filter.year_exact = int(value)
        except ValueError:
            pass


def ast_to_sql(node: ExprNode, params: List[Any]) -> str:
    """
    Convert an AST node to SQL WHERE clause.

    Args:
        node: The AST node to convert
        params: List to append parameter values to

    Returns:
        SQL condition string
    """
    if node is None:
        return "1=1"

    if isinstance(node, TermNode):
        return _term_to_sql(node, params)

    if isinstance(node, BinaryOpNode):
        left_sql = ast_to_sql(node.left, params)
        right_sql = ast_to_sql(node.right, params)
        return f"({left_sql} {node.op.value} {right_sql})"

    return "1=1"


def _term_to_sql(term: TermNode, params: List[Any]) -> str:
    """Convert a TermNode to SQL condition."""
    pattern = f"%{term.value.lower()}%"

    if term.field == SearchField.TITLE:
        cond = "LOWER(title) LIKE %s"
        params.append(pattern)
    elif term.field == SearchField.ABSTRACT:
        cond = "LOWER(abstract) LIKE %s"
        params.append(pattern)
    elif term.field == SearchField.MESH:
        cond = """EXISTS (
            SELECT 1 FROM pubmed.mesh m
            WHERE m.pmid = p.pmid
            AND LOWER(m.descriptor) LIKE %s
        )"""
        params.append(pattern)
    elif term.field == SearchField.FULLTEXT:
        cond = "(LOWER(title) LIKE %s OR LOWER(abstract) LIKE %s)"
        params.extend([pattern, pattern])
    else:  # ANY
        cond = "(LOWER(title) LIKE %s OR LOWER(abstract) LIKE %s)"
        params.extend([pattern, pattern])

    if term.negate:
        cond = f"NOT ({cond})"

    return cond


def parse_boolean_query(query_str: str) -> Tuple[str, List[Any], YearFilterNode]:
    """
    Parse a boolean query string and return SQL.

    Supports:
        - Field prefixes: title=, abstract=, mesh=, fulltext= (or with :)
        - Boolean operators: AND, OR, NOT
        - Parenthetical grouping: (expr1 OR expr2) AND expr3
        - Year filter: year:2026, year:2020-2026

    Examples:
        mesh="Ginkgo Biloba" OR (title="Ginkgo Biloba" AND abstract="Ginkgo Biloba")
        (nicotine OR smoking) AND neuroprotection AND year:2020-2026
        NOT cancer AND (parkinson OR alzheimer)

    Args:
        query_str: The query string to parse

    Returns:
        Tuple of (sql_where_clause, params, year_filter)
    """
    tokens = _tokenize(query_str)
    if not tokens:
        return "1=1", [], YearFilterNode()

    parser = BooleanExpressionParser(tokens)
    ast = parser.parse()
    year_filter = parser.get_year_filter()

    params = []
    if ast is None:
        sql = "1=1"
    else:
        sql = ast_to_sql(ast, params)

    # Add year filter conditions
    year_conditions = []
    if year_filter.year_exact is not None:
        year_conditions.append("year = %s")
        params.append(year_filter.year_exact)
    else:
        if year_filter.year_from is not None:
            year_conditions.append("year >= %s")
            params.append(year_filter.year_from)
        if year_filter.year_to is not None:
            year_conditions.append("year <= %s")
            params.append(year_filter.year_to)

    if year_conditions:
        sql = f"({sql}) AND " + " AND ".join(year_conditions)

    return sql, params, year_filter


def build_search_sql(query_str: str) -> Tuple[str, List[Any]]:
    """
    Build a complete SQL query from a boolean search string.

    Args:
        query_str: Boolean search query

    Returns:
        Tuple of (full_sql_query, params)
    """
    where_clause, params, _ = parse_boolean_query(query_str)

    sql = f"""
        SELECT pmid, 1.0 as rank_score
        FROM pubmed.papers p
        WHERE {where_clause}
    """

    return sql, params


# =============================================================================
# Convenience Functions
# =============================================================================

def search_corpus(
    query_str: str,
    weights: Optional[Dict[str, float]] = None,
    use_fts: bool = True
) -> Tuple[str, List[Any]]:
    """
    Build a search query from a string.

    Args:
        query_str: Search query string
        weights: Optional weight overrides {field_name: weight}
        use_fts: Use full-text search (True) or LIKE fallback (False)

    Returns:
        Tuple of (sql, params)

    Example:
        sql, params = search_corpus(
            "title:parkinson AND abstract:neuroprotection",
            weights={"title": 5.0, "abstract": 2.0}
        )
    """
    query = parse_query_string(query_str)

    if weights:
        for field_name, weight in weights.items():
            try:
                search_field = SearchField(field_name)
                query.set_weight(search_field, weight)
            except ValueError:
                pass  # Ignore invalid field names

    return query.build_sql(use_fts=use_fts)


def build_simple_query(
    terms: List[str],
    field: str = "any",
    operator: str = "AND"
) -> Tuple[str, List[Any]]:
    """
    Build a simple query searching one field.

    Args:
        terms: List of search terms
        field: Field to search (title, abstract, fulltext, mesh, any)
        operator: How to combine terms (AND, OR)

    Returns:
        Tuple of (sql, params)

    Example:
        sql, params = build_simple_query(
            ["parkinson", "neuroprotection"],
            field="abstract",
            operator="AND"
        )
    """
    try:
        search_field = SearchField(field.lower())
    except ValueError:
        search_field = SearchField.ANY

    bool_op = BooleanOp.AND if operator.upper() == "AND" else BooleanOp.OR

    query = SearchQuery()
    query.add_field(search_field, terms, bool_op)

    return query.build_sql(use_fts=True)


def build_multi_field_query(
    title_terms: Optional[List[str]] = None,
    abstract_terms: Optional[List[str]] = None,
    mesh_terms: Optional[List[str]] = None,
    any_terms: Optional[List[str]] = None,
    exclude_terms: Optional[List[str]] = None,
    term_operator: str = "AND",
    field_operator: str = "AND",
    weights: Optional[Dict[str, float]] = None
) -> Tuple[str, List[Any]]:
    """
    Build a multi-field query with explicit field terms.

    Args:
        title_terms: Terms to search in title
        abstract_terms: Terms to search in abstract
        mesh_terms: Terms to search in MeSH descriptors
        any_terms: Terms to search in any field
        exclude_terms: Terms to exclude
        term_operator: How to combine terms within a field (AND, OR)
        field_operator: How to combine field conditions (AND, OR)
        weights: Optional weight overrides

    Returns:
        Tuple of (sql, params)

    Example:
        sql, params = build_multi_field_query(
            title_terms=["parkinson"],
            abstract_terms=["dopamine", "neuroprotection"],
            term_operator="OR",
            field_operator="AND",
            weights={"title": 5.0}
        )
    """
    query = SearchQuery()

    term_op = BooleanOp.AND if term_operator.upper() == "AND" else BooleanOp.OR
    field_op = BooleanOp.AND if field_operator.upper() == "AND" else BooleanOp.OR

    if title_terms:
        query.add_field(SearchField.TITLE, title_terms, term_op)

    if abstract_terms:
        query.add_field(SearchField.ABSTRACT, abstract_terms, term_op)

    if mesh_terms:
        query.add_field(SearchField.MESH, mesh_terms, term_op)

    if any_terms:
        query.add_field(SearchField.ANY, any_terms, term_op)

    if exclude_terms:
        query.add_field(SearchField.ANY, exclude_terms, term_op, negate=True)

    query.set_field_operator(field_op)

    if weights:
        for field_name, weight in weights.items():
            try:
                search_field = SearchField(field_name)
                query.set_weight(search_field, weight)
            except ValueError:
                pass

    return query.build_sql(use_fts=True)
