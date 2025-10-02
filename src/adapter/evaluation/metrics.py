"""Evaluation metrics for assessing the quality of responses."""

from textwrap import dedent

from src.adapter.evaluation.base import BaseEvaluationMetric

__all__ = [
    "CitationCoverageMetric",
    "CitationPrecisionMetric",
    "FaithfulnessMetric",
    "LogicalCoherenceMetric",
]


class CitationCoverageMetric(BaseEvaluationMetric):
    """Citation Coverage Metric.

    This metric evaluates the extent to which the citations provided in a response
    cover the relevant information from the context chunks. It measures how well
    the citations represent the source material used to generate the response.
    """

    key = "citation_coverage"
    name = "Citation Coverage"
    description = (
        "Evaluates how comprehensively the citations cover the relevant information "
        "from the retrieved context chunks."
    )
    rubric = dedent(
        """
        Assess the completeness of citations relative to the context used:
        
        Score 0.0-0.25 (poor): Few or no citations despite relevant context being available.
        Most key facts lack supporting citations. Large gaps in citation coverage.
        
        Score 0.26-0.50 (fair): Some citations present but significant portions of 
        context-derived information remain uncited. Important claims lack references.
        
        Score 0.51-0.75 (good): Most context-derived statements are cited. Minor gaps
        may exist for less critical information. Core claims are properly referenced.
        
        Score 0.76-1.0 (excellent): Comprehensive citation coverage. All or nearly all
        information drawn from context is properly cited. No significant gaps.
        
        Consider:
        - Are key facts and claims from context cited?
        - Do citations cover all relevant context chunks utilized?
        - Are there unjustified statements that should be cited?
        """  # noqa: E501
    ).strip()


class CitationPrecisionMetric(BaseEvaluationMetric):
    """Citation Precision Metric.

    This metric assesses the accuracy and relevance of citations included in a response.
    It evaluates whether the citations correctly reference the information presented in
    the response and if they are pertinent to the context.
    """

    key = "citation_precision"
    name = "Citation Precision"
    description = (
        "Assesses the accuracy and relevance of citations, ensuring they correctly "
        "reference the information presented and are pertinent to the context."
    )
    rubric = dedent(
        """
        Evaluate the quality and accuracy of citations provided:
        
        Score 0.0-0.25 (poor): Citations are largely incorrect, misattributed, or 
        irrelevant. Quoted text does not match source material. Sources are inappropriate.
        
        Score 0.26-0.50 (fair): Many citations contain inaccuracies or weak relevance.
        Some quotes are imprecise or sources are only tangentially related to claims.
        
        Score 0.51-0.75 (good): Most citations are accurate and relevant. Minor issues
        with precision may exist. Sources generally support the claims made.
        
        Score 0.76-1.0 (excellent): Citations are highly accurate and precisely relevant.
        Quoted text faithfully represents source material. Sources strongly support claims.
        
        Consider:
        - Do citations accurately reflect source content?
        - Are quoted texts precise and correctly attributed?
        - Do sources appropriately support the claims they're attached to?
        - Are citations relevant rather than tangential?
        """  # noqa: E501
    ).strip()


class FaithfulnessMetric(BaseEvaluationMetric):
    """Faithfulness Metric.

    This metric evaluates how accurately the response reflects the information provided
    in the context chunks. It measures the degree to which the response is truthful and
    consistent with the source material.
    """

    key = "faithfulness"
    name = "Faithfulness"
    description = (
        "Evaluates how accurately the response reflects the provided context, "
        "measuring truthfulness and consistency with source material."
    )
    rubric = dedent(
        """
        Assess the fidelity of the answer to the provided context:
        
        Score 0.0-0.25 (poor): Response contains significant hallucinations or 
        contradictions to context. Information is fabricated or severely misrepresented.
        
        Score 0.26-0.50 (fair): Multiple inaccuracies or unsupported claims present.
        Response deviates notably from context or includes speculative information
        presented as fact.
        
        Score 0.51-0.75 (good): Response is mostly faithful with minor inaccuracies
        or slight extrapolations. Core information aligns with context. Small
        embellishments may be present.
        
        Score 0.76-1.0 (excellent): Response is highly faithful to context. Information
        is accurate, well-grounded, and does not introduce unsupported claims. 
        No hallucinations detected.
        
        Consider:
        - Does the answer accurately represent context information?
        - Are there claims not supported by the provided context?
        - Does the response contradict any context information?
        - Is speculation clearly distinguished from factual information?
        """
    ).strip()


class LogicalCoherenceMetric(BaseEvaluationMetric):
    """Logical Coherence Metric.

    This metric assesses the logical flow and coherence of the response. It evaluates
    whether the response is well-structured and has sound reasoning.
    """

    key = "logical_coherence"
    name = "Logical Coherence"
    description = (
        "Assesses the logical flow, structure, and reasoning quality of the response."
    )
    rubric = dedent(
        """
        Evaluate the logical structure and reasoning of the response:
        
        Score 0.0-0.25 (poor): Response is disorganized, contradictory, or illogical.
        Arguments do not follow. Ideas are disconnected or circular. Reasoning is flawed.
        
        Score 0.26-0.50 (fair): Response has some logical issues. Flow is unclear in
        places. Some contradictions or non-sequiturs present. Reasoning is weak or
        incomplete in areas.
        
        Score 0.51-0.75 (good): Response is generally logical and coherent. Minor gaps
        in reasoning or flow may exist. Overall structure is sound with clear progression.
        
        Score 0.76-1.0 (excellent): Response demonstrates strong logical coherence.
        Ideas flow naturally. Reasoning is sound and well-structured. Arguments are
        clear and compelling. No contradictions.
        
        Consider:
        - Does the response have a clear, logical structure?
        - Do ideas and arguments flow naturally from one to another?
        - Are there internal contradictions or logical fallacies?
        - Is the reasoning sound and well-supported?
        - Does the response address the query in a coherent manner?
        """  # noqa: E501
    ).strip()
