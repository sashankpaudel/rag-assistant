import unittest
from pathlib import Path

from rag import Index, answer, chunk


class TestRAG(unittest.TestCase):
    def setUp(self):
        self.index = Index()
        self.index.add_folder(Path(__file__).parent / "docs")

    def test_chunks_overlap_and_cover_everything(self):
        text = " ".join(str(i) for i in range(300))
        parts = [c.split() for c in chunk(text, 100, 20)]
        self.assertEqual(parts[0][-20:], parts[1][:20])
        self.assertEqual({w for p in parts for w in p}, set(text.split()))

    def test_retrieves_the_right_document(self):
        for q, doc in (("How many books can I borrow?", "library.md"), ("When are exam forms due?", "exams.md")):
            self.assertEqual(self.index.search(q)[0]["source"], doc)

    def test_prompt_holds_the_evidence(self):
        seen = []
        out = answer(self.index, "What does a late book cost?", lambda p: seen.append(p) or "Five rupees a day [1]")
        self.assertIn("five rupees a day", seen[0])
        self.assertIn("library.md", out["sources"])

    def test_no_match_never_calls_the_model(self):
        out = answer(self.index, "zebra xylophone", lambda p: self.fail("model was called"))
        self.assertEqual(out["sources"], [])


if __name__ == "__main__":
    unittest.main()
