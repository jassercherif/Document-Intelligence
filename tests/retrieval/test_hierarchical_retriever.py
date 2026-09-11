"""Tests for hierarchical retrieval's whole-document section diversity.

The contract: at the document root, the evidence handed to the
generator must cover EVERY section of the document, even when the
hybrid top-k lands on a single similar section. This is the exact
mechanism that used to make "summarize the document" answer from one
section only.
"""
from app.services.retrieval.hierarchical_retriever import (
    HierarchicalRetriever,
)
from app.services.retrieval.schemas import (
    IndexedChunk,
    RetrievalScope,
)


def make_chunk(id: str, path: tuple[str, ...], text: str, embedding):
    return IndexedChunk(
        id=id,
        text=text,
        section_path=path,
        heading_title=path[-1],
        page_start=1,
        page_end=1,
        embedding=embedding,
    )


CHUNKS = [
    make_chunk(
        "1", ("Technical Skills",), "Skills: Python and FastAPI.",
        (1.0, 0.0),
    ),
    make_chunk(
        "2", ("Education",), "Education: Master in CS.",
        (0.0, 1.0),
    ),
    make_chunk(
        "3", ("Experience",), "Experience: AI engineer.",
        (0.0, 0.5),
    ),
    make_chunk(
        "4", ("Talos",), "Talos: multi-agent AI system.",
        (0.5, 0.0),
    ),
]

QUERY_EMBEDDING = (1.0, 0.0)


def sections_of(results):
    return {
        r.chunk.section_path[:2]
        if r.chunk.section_path
        else ("(no section)",)
        for r in results
    }


def test_root_scope_covers_every_top_level_section():
    retriever = HierarchicalRetriever()

    results = retriever.retrieve(
        CHUNKS,
        query="x",
        query_embedding=QUERY_EMBEDDING,
        scope=RetrievalScope(top_k=2),
    )

    assert len(results) == 4
    assert sections_of(results) == {
        ("Technical Skills",),
        ("Education",),
        ("Experience",),
        ("Talos",),
    }


def test_narrowed_scope_stays_inside_the_section():
    retriever = HierarchicalRetriever()

    paths = [
        ("Jasser Cherif", "Education"),
        ("Jasser Cherif", "Experience"),
        ("Jasser Cherif", "Technical Skills"),
    ]
    chunks = [
        make_chunk("e", paths[0], "EDU: degree.", (1.0,)),
        make_chunk("x", paths[1], "EXP: role.", (1.0,)),
        make_chunk("s", paths[2], "SKL: python.", (1.0,)),
    ]

    results = retriever.retrieve(
        chunks,
        query="x",
        query_embedding=(1.0,),
        scope=RetrievalScope(
            section_path_prefix=("Jasser Cherif", "Education"),
            top_k=6,
        ),
    )

    assert sections_of(results) == {
        ("Jasser Cherif", "Education")
    }